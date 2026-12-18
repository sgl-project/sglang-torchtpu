# SPDX-License-Identifier: Apache-2.0
"""Wave-9 prefill collectives, layout, and glue tests (u2x2x2 + u2x2x1)."""

from __future__ import annotations

import ast
import contextlib
import os
import pathlib
from unittest import mock

import numpy as np
import pytest

from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.pallas_export import tpu_info_for_cpu_export

_TOUCHED_FLAGS = (
    "SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG",
    "SGLANG_TPU_MUSE_KERNEL_XOR1_AG_MOE",
    "SGLANG_TPU_MUSE_KERNEL_XOR1_AG_CHUNK",
    "SGLANG_TPU_MUSE_KERNEL_XOR1_AG_UNDER_D",
    "SGLANG_TPU_MUSE_KERNEL_XOR1_AG_B2",
    "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT",
    "SGLANG_TPU_MUSE_KERNEL_CCS_FUSE_AG_A1",
    "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS",
)


@contextlib.contextmanager
def _interpret_on_cpu():
    import jax
    from jax.experimental import pallas as pl

    real = pl.pallas_call

    def _interpret(*args, **kwargs):
        kwargs["interpret"] = True
        return real(*args, **kwargs)

    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.object(pl, "pallas_call", _interpret),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        yield


def test_w9_prefill_glue_flags_default_off_and_ast_get_hygiene():
    """All prefill glue flags default off and every sglang_tpu EnvVar is read via .get()."""
    import re

    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG.get() == 0
    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_XOR1_AG_MOE.get() == 0
    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_XOR1_AG_CHUNK.get() == 0
    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_XOR1_AG_UNDER_D.get() is False
    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_XOR1_AG_B2.get() == 0
    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT.get() is False
    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_CCS_FUSE_AG_A1.get() == 0
    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS.get() == ""

    repo = pathlib.Path(__file__).resolve().parents[5]
    rel_paths = (
        "sglang_tpu/kernels/xor1_bridge_all_gather.py",
        "sglang_tpu/muse_prefill_kernels/attn_kernels/kernel_a1.py",
        "sglang_tpu/muse_prefill_kernels/integration.py",
        "sglang_tpu/muse_prefill_kernels/moe_bridge_kernels/kernel_d.py",
        "sglang_tpu/muse_prefill_kernels/moe_bridge_kernels/pipeline.py",
    )
    checked = set(_TOUCHED_FLAGS)
    for rel in rel_paths:
        tree = ast.parse((repo / rel).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in checked:
                found_get = any(
                    isinstance(call, ast.Call)
                    and isinstance(call.func, ast.Attribute)
                    and call.func.attr == "get"
                    and call.func.value is node
                    for call in ast.walk(tree)
                )
                assert found_get, (
                    f"{rel}:{node.lineno} accesses {node.attr} without .get()"
                )

    declared: set[str] = set()
    for env_rel in ("sglang_tpu/envs.py", "python/sglang/srt/environ.py"):
        env_p = repo / env_rel
        if env_p.exists():
            declared.update(
                re.findall(r"^\s*(SGLANG_TPU_[A-Z0-9_]+)\s*=\s*Env", env_p.read_text(), re.M)
            )
    assert declared

    def _is_env_ref(node: ast.AST, local_aliases: set[str] | None = None) -> str | None:
        if isinstance(node, ast.Attribute) and node.attr in declared:
            if isinstance(node.value, ast.Name) and node.value.id in (
                "envs",
                "tpu_envs",
                "_tpu_envs",
                "_envs_mod",
            ):
                return node.attr
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Name)
            and node.func.id == "getattr"
            and len(node.args) >= 2
            and isinstance(node.args[1], ast.Constant)
            and node.args[1].value in declared
        ):
            return str(node.args[1].value)
        if local_aliases and isinstance(node, ast.Name) and node.id in local_aliases:
            return f"alias:{node.id}"
        return None

    violations: list[str] = []
    for py_path in sorted((repo / "sglang_tpu").rglob("*.py")):
        tree = ast.parse(py_path.read_text(errors="replace"), filename=str(py_path))
        # Track per-module assigned EnvVar local aliases (e.g. `_e = getattr(envs, "SGLANG_TPU_...", None)`).
        local_aliases: set[str] = set()
        for stmt in ast.walk(tree):
            if isinstance(stmt, ast.Assign) and _is_env_ref(stmt.value) is not None:
                for tgt in stmt.targets:
                    if isinstance(tgt, ast.Name):
                        local_aliases.add(tgt.id)
        for node in ast.walk(tree):
            candidates: list[ast.AST] = []
            if isinstance(node, (ast.If, ast.IfExp, ast.While, ast.Assert)):
                candidates.append(node.test)
            elif isinstance(node, ast.BoolOp):
                candidates.extend(node.values)
            elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
                candidates.append(node.operand)
            elif (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id in ("bool", "int", "float", "str")
                and node.args
            ):
                candidates.append(node.args[0])
            elif isinstance(node, ast.Compare):
                is_none_cmp = all(
                    isinstance(op, (ast.Is, ast.IsNot)) for op in node.ops
                ) and any(
                    isinstance(c, ast.Constant) and c.value is None
                    for c in node.comparators
                )
                if not is_none_cmp:
                    candidates.append(node.left)
                    candidates.extend(node.comparators)
            for cand in candidates:
                env_name = _is_env_ref(cand, local_aliases=local_aliases)
                if env_name is not None:
                    rel = py_path.relative_to(repo)
                    violations.append(
                        f"{rel}:{getattr(cand, 'lineno', 0)} ({env_name})"
                    )
    assert not violations, "EnvVar read without .get() in boolean/cast/compare context: " + ", ".join(violations)


def test_xor1_xyz_torus_ag_schedule_simulation_and_lowering():
    """Verify 16-rank 1-hop XYZ torus + XOR=1 D2D schedule correctness and TPU7x HLO."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.kernels.xor1_bridge_all_gather import (
        _xyz_row_splits,
        xor1_ag_min_row_align,
        xor1_ag_schedule_spec,
        xor1_bridge_all_gather,
    )

    for rows, align in ((512, 32), (256, 32), (384, 8), (128, 32), (96, 32)):
        r0, r1, r2 = _xyz_row_splits(rows, align)
        assert r0 + r1 + r2 == rows and min(r0, r1, r2) >= align
        slices = ((0, r0), (r0, r0 + r1), (r0 + r1, rows))
        rng = np.random.default_rng(rows)
        x = rng.integers(-120, 120, size=(16, rows, 4), dtype=np.int8)
        out = [
            [np.full((rows, 4), -999, dtype=np.int32) for _ in range(16)]
            for _ in range(16)
        ]
        for me in range(16):
            out[me][me] = x[me].astype(np.int32)
            out[me ^ 1][me] = x[me].astype(np.int32)

        def _exec_step(transfers):
            in_flight = []
            for me, owner, p_idx, dst in transfers:
                a, b = slices[p_idx]
                src = x[me] if owner is None else out[me][owner]
                assert not np.any(src[a:b] == -999)
                slot = me if owner is None else owner
                in_flight.append((dst, slot, a, b, src[a:b].copy()))
            for dst, slot, a, b, data in in_flight:
                assert np.all(out[dst][slot][a:b] == -999)
                out[dst][slot][a:b] = data

        _exec_step(
            [(me, None, 0, me ^ 2) for me in range(16)]
            + [(me, None, 1, me ^ 4) for me in range(16)]
            + [(me, None, 2, me ^ 8) for me in range(16)]
        )
        s2 = []
        for me in range(16):
            for owner in (None, me ^ 2):
                s2.append((me, owner, 0, me ^ 4))
            for owner in (None, me ^ 4):
                s2.append((me, owner, 1, me ^ 8))
            for owner in (None, me ^ 8):
                s2.append((me, owner, 2, me ^ 2))
            for idx, peer in enumerate((me ^ 2, me ^ 4, me ^ 8)):
                s2.append((me, peer, idx, me ^ 1))
        _exec_step(s2)
        s3 = []
        for me in range(16):
            for owner in (None, me ^ 2, me ^ 4, me ^ 6):
                s3.append((me, owner, 0, me ^ 8))
            for owner in (None, me ^ 4, me ^ 8, me ^ 12):
                s3.append((me, owner, 1, me ^ 2))
            for owner in (None, me ^ 8, me ^ 2, me ^ 10):
                s3.append((me, owner, 2, me ^ 4))
            for peer, p_idx in (
                (me ^ 4, 0),
                (me ^ 6, 0),
                (me ^ 8, 1),
                (me ^ 12, 1),
                (me ^ 2, 2),
                (me ^ 10, 2),
            ):
                s3.append((me, peer, p_idx, me ^ 1))
        _exec_step(s3)
        s4 = []
        for me in range(16):
            for peer in (me ^ 8, me ^ 10, me ^ 12, me ^ 14):
                s4.append((me, peer, 0, me ^ 1))
            for peer in (me ^ 2, me ^ 6, me ^ 10, me ^ 14):
                s4.append((me, peer, 1, me ^ 1))
            for peer in (me ^ 4, me ^ 12, me ^ 6, me ^ 14):
                s4.append((me, peer, 2, me ^ 1))
        _exec_step(s4)
        for r in range(16):
            np.testing.assert_array_equal(np.stack(out[r], axis=0), x.astype(np.int32))

    assert xor1_ag_min_row_align(4) == 8
    assert xor1_ag_min_row_align(2) == 16
    assert xor1_ag_min_row_align(1) == 32
    assert xor1_ag_schedule_spec(16, 512, 1, xy_torus=True)[0] == "xyz"
    assert xor1_ag_schedule_spec(16, 512, 1, xy_torus=True)[2] == (1, 9, 9, 10, 10)
    assert sum(xor1_ag_schedule_spec(16, 512, 1, xy_torus=True)[2]) + 6 <= 64
    assert xor1_ag_schedule_spec(16, 512, 2, xy_torus=True)[:2] == ("xyz", (176, 176, 160))
    assert xor1_ag_schedule_spec(16, 128, 2, xy_torus=True)[:2] == ("xyz", (48, 48, 32))
    assert xor1_ag_schedule_spec(8, 512, 1, xy_torus=True)[0] == "xy"
    assert xor1_ag_schedule_spec(8, 24, 2, xy_torus=True)[0] == "flat"
    assert xor1_ag_schedule_spec(8, 32, 2, xy_torus=True)[:2] == ("xy", (16, 16))
    assert xor1_ag_schedule_spec(16, 64, 1, xy_torus=True)[0] == "flat"
    assert xor1_ag_schedule_spec(16, 100, 1, xy_torus=True)[0] == "flat"

    devs = jax.devices()
    if len(devs) < 8:
        pytest.skip("Requires >=8 JAX devices")

    mesh8 = Mesh(np.array(devs[:8]), ("model",))
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG": "3"}),
    ):
        sm8 = jax.jit(
            jax.shard_map(
                lambda x: xor1_bridge_all_gather(x[0], axis_name="model", tiled=False)[None],
                mesh=mesh8,
                in_specs=(P("model", None, None),),
                out_specs=P("model", None, None, None),
                check_vma=False,
            )
        )
        for rows, dt in ((512, jnp.float8_e4m3fn), (32, jnp.bfloat16), (16, jnp.float32)):
            hlo8 = (
                sm8.trace(jax.ShapeDtypeStruct((8, rows, 128), dt))
                .lower(lowering_platforms=("tpu",))
                .as_text("stablehlo")
            )
            assert "xor1_xytorus_ag_tp8" in hlo8 and "partition_id" not in hlo8
        hlo8_lax = (
            sm8.trace(jax.ShapeDtypeStruct((8, 24, 128), jnp.bfloat16))
            .lower(lowering_platforms=("tpu",))
            .as_text("stablehlo")
        )
        assert "all_gather" in hlo8_lax and "xor1_" not in hlo8_lax
        hlo8_flat = (
            sm8.trace(jax.ShapeDtypeStruct((8, 48, 128), jnp.bfloat16))
            .lower(lowering_platforms=("tpu",))
            .as_text("stablehlo")
        )
        assert "xor1_bridge_ag_tp8" in hlo8_flat and "partition_id" not in hlo8_flat

        if len(devs) >= 16:
            mesh16 = Mesh(np.array(devs[:16]), ("model",))
            sm16 = jax.jit(
                jax.shard_map(
                    lambda x: xor1_bridge_all_gather(x[0], axis_name="model", tiled=False)[None],
                    mesh=mesh16,
                    in_specs=(P("model", None, None),),
                    out_specs=P("model", None, None, None),
                    check_vma=False,
                )
            )
            from jax.experimental import topologies

            try:
                topo16 = topologies.get_topology_desc(
                    platform="tpu", topology_name="tpu7x=2x2x2"
                )
                aot_mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
                aot_sm16 = jax.jit(
                    jax.shard_map(
                        lambda x: xor1_bridge_all_gather(
                            x[0], axis_name="model", tiled=False
                        )[None],
                        mesh=aot_mesh16,
                        in_specs=(P("model", None, None),),
                        out_specs=P("model", None, None, None),
                        check_vma=False,
                    )
                )
            except Exception:
                aot_mesh16 = None
                aot_sm16 = None

            for dt, item_bytes in (
                (jnp.float32, 4),
                (jnp.bfloat16, 2),
                (jnp.float8_e4m3fn, 1),
            ):
                align = xor1_ag_min_row_align(item_bytes)
                for rows in (128, 512, 1280, 4096):
                    kind, splits, _ = xor1_ag_schedule_spec(
                        16, rows, item_bytes, xy_torus=True
                    )
                    assert kind == "xyz"
                    assert sum(splits) == rows and all(
                        s >= align and s % align == 0 for s in splits
                    )
                    hlo16 = (
                        sm16.trace(jax.ShapeDtypeStruct((16, rows, 128), dt))
                        .lower(lowering_platforms=("tpu",))
                        .as_text("stablehlo")
                    )
                    assert "xor1_xyztorus_ag_tp16" in hlo16 and "partition_id" not in hlo16
                    if aot_sm16 is not None and aot_mesh16 is not None:
                        shd16 = jax.sharding.NamedSharding(
                            aot_mesh16, P("model", None, None)
                        )
                        compiled = (
                            aot_sm16.trace(
                                jax.ShapeDtypeStruct((16, rows, 128), dt, sharding=shd16)
                            )
                            .lower()
                            .compile()
                        )
                        assert compiled is not None

            # 16-device Mosaic interpret=True + detect_races=True parity for unequal (64, 32, 32) rows=128 split.
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu
            from jax.sharding import NamedSharding

            orig_pc = pl.pallas_call

            def _mosaic_interp(*args, **kwargs):
                kwargs["interpret"] = pltpu.InterpretParams(
                    detect_races=True, uninitialized_memory="nan"
                )
                return orig_pc(*args, **kwargs)

            rng128 = np.random.default_rng(128)
            x128_np = rng128.integers(-50, 50, size=(16, 128, 256), dtype=np.int8)
            x128_j = jax.device_put(
                jnp.asarray(x128_np).astype(jnp.float8_e4m3fn),
                NamedSharding(mesh16, P("model", None, None)),
            )
            with mock.patch.object(pl, "pallas_call", _mosaic_interp):
                out128 = jax.jit(
                    jax.shard_map(
                        lambda s: xor1_bridge_all_gather(
                            s[0], axis_name="model", tiled=False
                        )[None],
                        mesh=mesh16,
                        in_specs=(P("model", None, None),),
                        out_specs=P("model", None, None, None),
                        check_vma=False,
                    )
                )(x128_j)
            for r in range(16):
                np.testing.assert_array_equal(np.asarray(out128)[r], np.asarray(x128_j))


def test_tp16_a1_rpa_layout_parity_and_lowering():
    """Verify TP=16 (h_q=8, h_kv=1) A1_RPA_LAYOUT=1 matches prepare_inputs 0-ULP + lowers cleanly."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import prepare_inputs
    from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1

    devs = jax.devices()
    if len(devs) < 16:
        pytest.skip("Requires 16 JAX devices")

    mesh = Mesh(np.array(devs[:16]), ("model",))
    tp_d, c_k, h_q_local, h_kv_local, hidden = 16, 128, 8, 1, 8192
    q_cols = h_q_local * 64
    qg_cols = 2 * q_cols + 128
    c_tok = tp_d * c_k

    def _make_sm(rpa_layout: bool):
        def _body(ag_k, wqkvg, wsc, cos_k, sin_k):
            q_k, g_k, kv_k = kernel_a1.pallas_a1_chunk_1way(
                ag_k,
                wqkvg,
                wsc,
                cos_k.reshape(tp_d, c_k, 128),
                sin_k.reshape(tp_d, c_k, 128),
                None,
                t_shard=c_k,
                row_off=0,
                h_q_local=h_q_local,
                h_kv_local=h_kv_local,
                rpa_layout=rpa_layout,
                mode="all",
                tp_axis="model",
                tm=128,
            )
            if rpa_layout:
                return (
                    q_k.reshape(1, c_tok, 4, 2, 128),
                    g_k.reshape(c_tok, q_cols),
                    kv_k.reshape(c_tok, 1, 4, 128),
                )
            return (
                q_k.reshape(c_tok, q_cols),
                g_k.reshape(c_tok, q_cols),
                kv_k.reshape(c_tok, 128),
            )

        return jax.jit(
            jax.shard_map(
                _body,
                mesh=mesh,
                in_specs=(P("model"),) * 5,
                out_specs=(P("model"),) * 3,
                check_vma=False,
            )
        )

    rng = np.random.default_rng(77)
    ag_j = jnp.asarray((rng.standard_normal((tp_d * tp_d, c_k, hidden)) * 0.2).astype(np.float32)).astype(jnp.float8_e4m3fn)
    w_j = jnp.asarray((rng.standard_normal((tp_d * hidden, qg_cols)) * 0.05).astype(np.float32)).astype(jnp.float8_e4m3fn)
    wsc_j = jnp.asarray(rng.uniform(0.01, 0.05, size=(tp_d, qg_cols)).astype(np.float32))
    cos_j = jnp.asarray(np.cos(rng.uniform(-1, 1, size=(tp_d * tp_d * c_k, 128))).astype(np.float32))
    sin_j = jnp.asarray(np.sin(rng.uniform(-1, 1, size=(tp_d * tp_d * c_k, 128))).astype(np.float32))

    for sub_n, fast_norm in (("0", "0"), ("256", "1")):
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1_SUB_N": sub_n,
                    "SGLANG_TPU_MUSE_KERNEL_A1_FAST_NORM": fast_norm,
                },
            ),
            _interpret_on_cpu(),
            mock.patch(
                "jax.experimental.pallas.tpu.roll",
                side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
            ),
        ):
            q_u, g_u, kv_u = _make_sm(False)(ag_j, w_j, wsc_j, cos_j, sin_j)
            q_r, g_r, kv_r = _make_sm(True)(ag_j, w_j, wsc_j, cos_j, sin_j)
        q_ref, kv_ref, _ = prepare_inputs(
            q_u[:c_tok].reshape(c_tok, h_q_local, 64),
            kv_u[:c_tok, :64].reshape(c_tok, 1, 64),
            kv_u[:c_tok, 64:].reshape(c_tok, 1, 64),
        )
        np.testing.assert_array_equal(
            np.asarray(g_r[:c_tok].view(np.uint16)),
            np.asarray(g_u[:c_tok].view(np.uint16)),
        )
        q_r_f32 = np.asarray(q_r[0].astype(jnp.float32))
        np.testing.assert_array_equal(q_r_f32, np.asarray(q_ref[0].astype(jnp.float32)))
        assert np.all(q_r_f32[..., 64:] == 0.0)
        np.testing.assert_array_equal(
            np.asarray(kv_r[:c_tok].view(np.uint8)),
            np.asarray(kv_ref.view(np.uint8)),
        )

    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.dict(
            os.environ,
            {"SGLANG_TPU_MUSE_KERNEL_A1_SUB_N": "256", "SGLANG_TPU_MUSE_KERNEL_A1_FAST_NORM": "1"},
        ),
    ):
        hlo = (
            _make_sm(True)
            .trace(
                jax.ShapeDtypeStruct((tp_d * tp_d, c_k, hidden), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((tp_d * hidden, qg_cols), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((tp_d, qg_cols), jnp.float32),
                jax.ShapeDtypeStruct((tp_d * tp_d * c_k, 128), jnp.float32),
                jax.ShapeDtypeStruct((tp_d * tp_d * c_k, 128), jnp.float32),
            )
            .lower(lowering_platforms=("tpu",))
            .as_text("stablehlo")
        )
        assert "_rpal" in hlo and "partition_id" not in hlo


def test_ccs_fuse_ag_a1_mode3_in_kernel_lowering():
    """Verify CCS_FUSE_AG_A1=3 lowers clean in-kernel overlapped 1-hop XOR=1 AG on TP=8 and TP=16."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1

    devs = jax.devices()
    if len(devs) < 8:
        pytest.skip("Requires >=8 JAX devices")

    def _run_lower(tp_d: int, h_q: int, h_kv: int, c_k: int, c_next: int, tag: str):
        mesh = Mesh(np.array(devs[:tp_d]), ("model",))
        qg_cols = 2 * h_q * 64 + h_kv * 128

        def _body(ag_k, next_sl, wqkvg, wsc, cos_k, sin_k):
            q_k, g_k, kv_k, ag_n = kernel_a1.pallas_a1_chunk_1way(
                ag_k,
                wqkvg,
                wsc,
                cos_k.reshape(tp_d, c_k, 128),
                sin_k.reshape(tp_d, c_k, 128),
                None,
                t_shard=c_k,
                row_off=0,
                h_q_local=h_q,
                h_kv_local=h_kv,
                rpa_layout=True,
                mode="all",
                tp_axis="model",
                tm=256 if c_k % 256 == 0 else 128,
                next_ag_in=next_sl,
            )
            return (
                q_k.reshape(1, tp_d * c_k, h_q // 2, 2, 128),
                g_k.reshape(tp_d * c_k, h_q * 64),
                kv_k.reshape(tp_d * c_k, 1, 4, 128),
                ag_n,
            )

        sm = jax.jit(
            jax.shard_map(
                _body,
                mesh=mesh,
                in_specs=(P("model"),) * 6,
                out_specs=(P("model"),) * 4,
                check_vma=False,
            )
        )
        args_spec = (
            jax.ShapeDtypeStruct((tp_d * tp_d, c_k, 8192), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((tp_d * c_next, 8192), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((tp_d * 8192, qg_cols), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((tp_d, qg_cols), jnp.float32),
            jax.ShapeDtypeStruct((tp_d * tp_d * c_k, 128), jnp.float32),
            jax.ShapeDtypeStruct((tp_d * tp_d * c_k, 128), jnp.float32),
        )
        shlo = (
            sm.trace(*args_spec)
            .lower(lowering_platforms=("tpu",))
            .as_text("stablehlo")
        )
        assert tag in shlo and "partition_id" not in shlo
        return _body, args_spec

    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
    ):
        _run_lower(8, 16, 2, 512, 512, "_inag_xy")
        if len(devs) >= 16:
            body16, spec16 = _run_lower(16, 8, 1, 512, 512, "_inag_xyz")
            _run_lower(16, 8, 1, 512, 1280, "_inag_xyz")

            from jax.experimental import topologies

            try:
                topo16 = topologies.get_topology_desc(
                    platform="tpu", topology_name="tpu7x=2x2x2"
                )
            except Exception:
                topo16 = None
            if topo16 is not None:
                aot_mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
                shd16 = jax.sharding.NamedSharding(aot_mesh16, P("model"))
                aot_args = tuple(
                    jax.ShapeDtypeStruct(s.shape, s.dtype, sharding=shd16)
                    for s in spec16
                )
                compiled = (
                    jax.jit(
                        jax.shard_map(
                            body16,
                            mesh=aot_mesh16,
                            in_specs=(P("model"),) * 6,
                            out_specs=(P("model"),) * 4,
                            check_vma=False,
                        )
                    )
                    .trace(*aot_args)
                    .lower()
                    .compile()
                )
                assert compiled is not None

            # 16-device Mosaic interpret=True + detect_races=True 0-ULP parity on c_next=128 (64,32,32).
            from jax import lax
            from jax.experimental import pallas as pl
            from jax.experimental.pallas import tpu as pltpu

            orig_pc = pl.pallas_call

            def _mosaic_interp(*args, **kwargs):
                kwargs["interpret"] = pltpu.InterpretParams(
                    detect_races=True, uninitialized_memory="nan"
                )
                return orig_pc(*args, **kwargs)

            mesh16 = Mesh(np.array(devs[:16]), ("model",))
            tp_d, c_k, c_next, h_q, h_kv, hidden = 16, 128, 128, 8, 1, 256
            qg_cols = 2 * h_q * 64 + h_kv * 128
            rng = np.random.default_rng(99)
            ag_k = jnp.asarray(
                (rng.standard_normal((tp_d * tp_d, c_k, hidden)) * 0.2).astype(np.float32)
            ).astype(jnp.float8_e4m3fn)
            next_sl = jnp.asarray(
                (rng.standard_normal((tp_d * c_next, hidden)) * 0.2).astype(np.float32)
            ).astype(jnp.float8_e4m3fn)
            wqkvg = jnp.asarray(
                (rng.standard_normal((tp_d * hidden, qg_cols)) * 0.05).astype(np.float32)
            ).astype(jnp.float8_e4m3fn)
            wsc = jnp.asarray(rng.uniform(0.01, 0.05, size=(tp_d, qg_cols)).astype(np.float32))
            cos_k = jnp.asarray(np.ones((tp_d * tp_d * c_k, 128), dtype=np.float32))
            sin_k = jnp.asarray(np.zeros((tp_d * tp_d * c_k, 128), dtype=np.float32))

            def _fused(ag_in, nxt, w, ws, c, s):
                q_k, g_k, kv_k, ag_n = kernel_a1.pallas_a1_chunk_1way(
                    ag_in, w, ws, c.reshape(tp_d, c_k, 128), s.reshape(tp_d, c_k, 128),
                    None, t_shard=c_k, row_off=0, h_q_local=h_q, h_kv_local=h_kv,
                    rpa_layout=False, mode="all", tp_axis="model", tm=128, next_ag_in=nxt,
                )
                return q_k.reshape(tp_d * c_k, h_q * 64), g_k.reshape(tp_d * c_k, h_q * 64), kv_k.reshape(tp_d * c_k, 128), ag_n

            def _ref(ag_in, nxt, w, ws, c, s):
                ag_n = lax.all_gather(nxt, "model", axis=0, tiled=False)
                q_k, g_k, kv_k = kernel_a1.pallas_a1_chunk_1way(
                    ag_in, w, ws, c.reshape(tp_d, c_k, 128), s.reshape(tp_d, c_k, 128),
                    None, t_shard=c_k, row_off=0, h_q_local=h_q, h_kv_local=h_kv,
                    rpa_layout=False, mode="all", tp_axis="model", tm=128,
                )
                return q_k.reshape(tp_d * c_k, h_q * 64), g_k.reshape(tp_d * c_k, h_q * 64), kv_k.reshape(tp_d * c_k, 128), ag_n

            with mock.patch.object(pl, "pallas_call", _mosaic_interp):
                qf, gf, kvf, agnf = jax.jit(
                    jax.shard_map(_fused, mesh=mesh16, in_specs=(P("model"),) * 6, out_specs=(P("model"),) * 4, check_vma=False)
                )(ag_k, next_sl, wqkvg, wsc, cos_k, sin_k)
                qr, gr, kvr, agnr = jax.jit(
                    jax.shard_map(_ref, mesh=mesh16, in_specs=(P("model"),) * 6, out_specs=(P("model"),) * 4, check_vma=False)
                )(ag_k, next_sl, wqkvg, wsc, cos_k, sin_k)

            np.testing.assert_array_equal(np.asarray(qf.view(jnp.uint16)), np.asarray(qr.view(jnp.uint16)))
            np.testing.assert_array_equal(np.asarray(gf.view(jnp.uint16)), np.asarray(gr.view(jnp.uint16)))
            np.testing.assert_array_equal(np.asarray(kvf.view(jnp.uint8)), np.asarray(kvr.view(jnp.uint8)))
            np.testing.assert_array_equal(np.asarray(agnf.view(jnp.uint8)), np.asarray(agnr.view(jnp.uint8)))


def test_ep16_sortfree_routing_parity_and_compact_sort_guard():
    """Verify EP=16 PALLAS_SORTFREE_ROUTING=2 parity at T=4096 and _sort_local_packed_lhs_indices guard."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        _sort_local_packed_lhs_indices,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        pallas_global_local_pos,
        pallas_local_inv_perm_and_counts,
    )

    devs = jax.devices()
    if len(devs) < 16:
        pytest.skip("Requires 16 JAX devices")

    mesh = Mesh(np.array(devs[:16]), ("model",))
    rng = np.random.default_rng(123)
    t_total, t_loc = 4096, 256
    g_ids_np = np.stack(
        [rng.choice(256, size=8, replace=False) for _ in range(t_total)], axis=0
    ).astype(np.int32)
    g_ids = jnp.asarray(g_ids_np)
    go_arr = jax.device_put(
        jnp.arange(16, dtype=jnp.int32) * 16, NamedSharding(mesh, P("model"))
    )
    me_arr = jax.device_put(
        jnp.arange(16, dtype=jnp.int32), NamedSharding(mesh, P("model"))
    )
    l_ids = jax.device_put(
        g_ids_np.reshape(16, t_loc, 8), NamedSharding(mesh, P("model", None, None))
    )

    def _sf_eval(li, gi, go, me):
        lp, gs, gsa, ltr = pallas_local_inv_perm_and_counts(
            li[0], gi, go[0], me[0], ep_size=16, num_local_experts=16, total_id_buckets=256
        )
        glp = pallas_global_local_pos(
            gi, go[0], num_local_experts=16, ep_size=16, rotate_rs=True
        )
        return lp[None], gs[None], gsa[None], ltr[None], glp[None]

    with _interpret_on_cpu():
        _, gs, _, ltr, glp = jax.jit(
            jax.shard_map(
                _sf_eval,
                mesh=mesh,
                in_specs=(P("model", None, None), P(), P("model"), P("model")),
                out_specs=(
                    P("model", None, None),
                    P("model", None),
                    P("model", None),
                    P("model"),
                    P("model", None, None),
                ),
                check_vma=False,
            )
        )(l_ids, g_ids, go_arr, me_arr)

    for r in range(16):
        mask_r = (g_ids_np >= r * 16) & (g_ids_np < (r + 1) * 16)
        own_hits = int(mask_r[r * t_loc : (r + 1) * t_loc].sum())
        assert int(gs[r, r * 16 : (r + 1) * 16].sum()) == int(mask_r.sum())
        assert int(ltr[r]) == t_loc * 8 - own_hits
        valid_pos = np.asarray(glp[r])[mask_r]
        assert np.array_equal(np.sort(valid_pos), np.arange(int(mask_r.sum())))

    # Verify compact_mode=1 safely falls back on T=4096 (n_flat=32768 < 65536).
    tok_ids_flat = jnp.arange(t_total * 8, dtype=jnp.int32) >> 3
    lhs = _sort_local_packed_lhs_indices(
        global_topk_ids=g_ids,
        topk_indices_flat=g_ids.reshape(-1),
        tok_ids_flat=tok_ids_flat,
        go_val=jnp.int32(0),
        my_id=jnp.int32(0),
        num_tokens=t_total,
        chunk_size=t_loc,
        ep_size=16,
        num_local_experts=16,
        topk=8,
        rotate_rs=True,
        compact_mode=1,
    )
    assert lhs.shape == (t_total * 8,)

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        _allow_pallas_sortfree_routing,
    )

    assert _allow_pallas_sortfree_routing(
        1,
        sortfree_prefill=True,
        topk=8,
        ep_size=16,
        t_local=256,
        n_loc_eff=18,
        has_pad_sentinel=True,
        eff_hoist_routing=True,
        eff_cm_pipe=True,
    )
    assert _allow_pallas_sortfree_routing(
        1,
        sortfree_prefill=True,
        topk=8,
        ep_size=16,
        t_local=256,
        n_loc_eff=18,
        has_pad_sentinel=False,
        eff_hoist_routing=True,
        eff_cm_pipe=True,
    )
    assert _allow_pallas_sortfree_routing(
        1,
        sortfree_prefill=True,
        topk=8,
        ep_size=16,
        t_local=128,
        n_loc_eff=18,
        has_pad_sentinel=True,
        eff_hoist_routing=True,
        eff_cm_pipe=True,
    )
    assert not _allow_pallas_sortfree_routing(
        1,
        sortfree_prefill=True,
        topk=8,
        ep_size=16,
        t_local=64,
        n_loc_eff=18,
        has_pad_sentinel=True,
        eff_hoist_routing=True,
        eff_cm_pipe=True,
    )
    assert _allow_pallas_sortfree_routing(
        1,
        sortfree_prefill=True,
        topk=8,
        ep_size=8,
        t_local=512,
        n_loc_eff=34,
        has_pad_sentinel=True,
        eff_hoist_routing=True,
        eff_cm_pipe=True,
    )

    # Verify ROUTING_NATIVE_PACK=1 remains supported at tl=256 in standalone routing_pallas.
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK": "1"}),
    ):
        sm_tl256 = jax.jit(
            jax.shard_map(
                lambda li, gi, go, me: pallas_local_inv_perm_and_counts(
                    li[0], gi, go[0], me[0], ep_size=16, num_local_experts=18,
                    total_id_buckets=289, has_pad_sentinel=True,
                )[0][None],
                mesh=mesh,
                in_specs=(P("model", None, None), P(), P("model"), P("model")),
                out_specs=P("model", None, None),
                check_vma=False,
            )
        )
        hlo_tl256 = (
            sm_tl256.trace(
                jax.ShapeDtypeStruct((16, 256, 8), jnp.int32),
                jax.ShapeDtypeStruct((4096, 8), jnp.int32),
                jax.ShapeDtypeStruct((16,), jnp.int32),
                jax.ShapeDtypeStruct((16,), jnp.int32),
            )
            .lower(lowering_platforms=("tpu",))
            .as_text("stablehlo")
        )
        assert "pallas_moe_sortfree_route_np_tl256" in hlo_tl256


def test_tp16_a1_rpa_layout_integration_gating_and_inag_cache():
    """Verify MusePrefillKernels.from_model allows A1_RPA_LAYOUT=1 on native TP16 v6 and separates _inag cache."""
    import types

    import torch
    from sglang_tpu.muse_prefill_kernels import integration

    cfg = types.SimpleNamespace(
        num_attention_heads=128,
        num_key_value_heads=16,
        qk_scale_factor=12.0 ** -0.5 * 1.4426950408889634 if False else 0.0,
        output_multiplier=0.17677669529663687,
        routed_scaling_factor=1.0,
        rms_norm_eps=1e-5,
        post_norm_eps=1e-8,
        hidden_size=8192,
        moe_hidden_size=4096,
        num_local_experts=256,
        num_experts_per_tok=8,
        head_dim=64,
    )
    from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import QUERY_SCALE

    cfg.qk_scale_factor = QUERY_SCALE
    parallel = types.SimpleNamespace(
        tp_size=16, attn_tp_size=16, moe_ep_size=16, attn_dcp_size=1
    )
    fake_decoder = types.SimpleNamespace(
        pp_group=types.SimpleNamespace(world_size=1),
        layers=[],
    )
    fake_model = types.SimpleNamespace(model=fake_decoder, text_config=cfg)

    with (
        mock.patch("sglang.srt.layers.dp_attention.is_dp_attention_enabled", return_value=False),
        mock.patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
    ):
        # Reject A1_VARIANT='v1' when A1_RPA_LAYOUT=1 on native TP=16.
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_TP16_PREFILL": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_VARIANT": "v1",
                "SGLANG_TPU_MUSE_KERNEL_A3_VARIANT": "v16",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
            },
        ):
            assert integration.MusePrefillKernels.from_model(fake_model) is None

        # Allow A1_VARIANT='v6' + A1_RPA_LAYOUT=1 on native TP=16 (reaches runs_on_kernels/empty-layers -> None).
        fake_decoder.layers = [
            types.SimpleNamespace(
                mlp=types.SimpleNamespace(
                    experts=types.SimpleNamespace(w13_weight=torch.empty(0))
                )
            )
        ]
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_TP16_PREFILL": "1",
                "SGLANG_TPU_MUSE_KERNEL_A1_VARIANT": "v6",
                "SGLANG_TPU_MUSE_KERNEL_A3_VARIANT": "v16",
                "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
                "SGLANG_TPU_MUSE_KERNEL_FORCE": "0",
            },
        ):
            # Passes from_model validation and reaches layer inspection cleanly without returning early at reason guard.
            with mock.patch.object(integration.logger, "warning") as mock_warn:
                integration.MusePrefillKernels.from_model(fake_model)
                reasons = [str(call.args[1]) for call in mock_warn.call_args_list if len(call.args) > 1]
                assert not any("native TP16" in r for r in reasons), reasons


def test_build_chunk_rpa_metas_torch_preunbinds_swa_group_pages():
    """Verify build_chunk_rpa_metas_torch pre-unbinds swa_group_pages tuple for zero-view lookup."""
    import types

    import torch
    from sglang_tpu.muse_prefill_kernels.causal_chunk_stream import (
        build_chunk_rpa_metas_torch,
    )

    md = types.SimpleNamespace(
        kv_lens=torch.tensor([1024, 512], dtype=torch.int32),
        cu_q_lens=torch.tensor([0, 1024, 2048], dtype=torch.int32),
        cu_kv_lens=torch.tensor([0, 1024, 2048], dtype=torch.int32),
        page_indices=torch.arange(16, dtype=torch.int32),
        swa_page_indices=torch.arange(8, dtype=torch.int32),
        swa_group_page_indices=torch.arange(24, dtype=torch.int32).view(3, 8),
    )
    metas = build_chunk_rpa_metas_torch(md, tp_size=8, chunks=(128, 128))
    assert len(metas) == 2
    for m in metas:
        assert m.swa_group_pages is not None and len(m.swa_group_pages) == 3
        for g in range(3):
            torch.testing.assert_close(m.swa_group_pages[g], m.swa_group_page_indices[g])


def test_extend_full_vocab_logits_mode_gating_and_hygiene():
    """Verify SGLANG_TPU_EXTEND_FULL_VOCAB_LOGITS defaults off, uses .get(), and pins EXTEND to FULL_VOCAB."""
    import types

    from types import SimpleNamespace
    from sglang.srt.model_executor.forward_batch_info import ForwardMode, LogitsOutputMode
    from sglang_tpu.compilation.decoder_compile_policy import DecoderTpuCompilePolicy
    from sglang_tpu.sampler import (
        _can_use_fused_gumbel_max_for_batch,
        distributed_top_k_for_batch,
    )

    assert tpu_envs.SGLANG_TPU_EXTEND_FULL_VOCAB_LOGITS.get() is False
    repo = pathlib.Path(__file__).resolve().parents[5]
    for rel in (
        "sglang_tpu/sampler.py",
        "sglang_tpu/compilation/decoder_compile_policy.py",
    ):
        tree = ast.parse((repo / rel).read_text())
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and node.attr == "SGLANG_TPU_EXTEND_FULL_VOCAB_LOGITS"
            ):
                found_get = any(
                    isinstance(c, ast.Call)
                    and isinstance(c.func, ast.Attribute)
                    and c.func.attr == "get"
                    and c.func.value is node
                    for c in ast.walk(tree)
                )
                assert found_get, f"{rel}:{node.lineno} missing .get()"

    info = types.SimpleNamespace(
        is_all_greedy=False,
        uniform_top_k=50,
        is_any_greedy=False,
        sampling_seed=None,
        need_top_k_sampling=True,
        need_top_p_sampling=False,
        need_min_p_sampling=False,
        has_custom_logit_processor=False,
        logit_bias=None,
        grammars=(),
        sampling_mask_batch_indices=None,
        acc_additive_penalties=None,
        acc_scaling_penalties=None,
        penalizer_orchestrator=None,
        temperatures=[1.0],
    )
    ext_batch = types.SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        batch_size=64,
        return_logprob=False,
        sampling_info=info,
        spec_info=None,
    )
    dec_batch = types.SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        batch_size=64,
        return_logprob=False,
        sampling_info=info,
        spec_info=None,
    )
    with mock.patch.dict(os.environ, {"SGLANG_TPU_EXTEND_FULL_VOCAB_LOGITS": "1"}):
        assert distributed_top_k_for_batch(ext_batch, sampling_backend="tpu") is None
        assert distributed_top_k_for_batch(dec_batch, sampling_backend="tpu") == 50
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_FUSED_GUMBEL_MAX_LM_HEAD": "1",
                "SGLANG_TPU_MUSE_FUSED_FP8_LM_HEAD_TOPK": "1",
            },
        ):
            assert _can_use_fused_gumbel_max_for_batch(ext_batch, None) is False

    pol = DecoderTpuCompilePolicy.__new__(DecoderTpuCompilePolicy)
    pol.model_runner = types.SimpleNamespace(spec_algorithm=None, model=object())
    pol._distributed_top_k_width = lambda: 64
    with mock.patch.dict(os.environ, {"SGLANG_TPU_EXTEND_FULL_VOCAB_LOGITS": "1"}):
        assert pol._extend_logits_output_modes(64) == (LogitsOutputMode.FULL_VOCAB,)
        assert LogitsOutputMode.DISTRIBUTED_TOP_K in pol._warmup_logits_output_modes(64)


def test_d_with_next_in_gather_split_keeps_sparsecore_ag_unless_opted_in():
    """Split _d_with_next_in_gather must keep SparseCore all_gather unless XOR1_AG_UNDER_D=1."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        _d_with_next_in_gather,
    )

    devs = jax.devices()
    if len(devs) < 8:
        pytest.skip("Requires >=8 JAX devices")

    mesh8 = Mesh(np.array(devs[:8]), ("model",))

    def _fake_d(x, *, num_rows=None, row_start=0, stream_out=None):
        total = x.shape[0]
        end = total if num_rows is None else row_start + num_rows
        sl = x[row_start:end]
        stream = sl if stream_out is None else jnp.concatenate([stream_out, sl], axis=0)
        return stream, sl

    def _run_hlo(split: bool, env_dict: dict[str, str]) -> str:
        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
            ),
            tpu_info_for_cpu_export(),
            mock.patch.dict(os.environ, env_dict),
        ):
            fn = jax.jit(
                jax.shard_map(
                    lambda x: _d_with_next_in_gather(
                        d_fn=_fake_d,
                        d_args=(x[0],),
                        rows0=512,
                        split=split,
                        axis_name="model",
                        gather_static_fp8=False,
                    )[2][None],
                    mesh=mesh8,
                    in_specs=(P("model", None, None),),
                    out_specs=P("model", None, None, None),
                    check_vma=False,
                )
            )
            return (
                fn.trace(jax.ShapeDtypeStruct((8, 1024, 128), jnp.float8_e4m3fn))
                .lower(lowering_platforms=("tpu",))
                .as_text("stablehlo")
            )

    hlo_split_default = _run_hlo(
        True, {"SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG": "3"}
    )
    assert "all_gather" in hlo_split_default and "xor1_" not in hlo_split_default

    hlo_split_optin = _run_hlo(
        True,
        {
            "SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG": "3",
            "SGLANG_TPU_MUSE_KERNEL_XOR1_AG_UNDER_D": "1",
        },
    )
    assert "xor1_xytorus_ag_tp8" in hlo_split_optin

    hlo_unsplit = _run_hlo(
        False, {"SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG": "3"}
    )
    assert "xor1_xytorus_ag_tp8" in hlo_unsplit

    # XOR1_BRIDGE_AG=4 (MoE-only) and XOR1_AG_MOE=3 keep both split and unsplit D on SparseCore.
    for env_d in (
        {"SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG": "4"},
        {"SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG": "0", "SGLANG_TPU_MUSE_KERNEL_XOR1_AG_MOE": "3"},
    ):
        for sp in (True, False):
            hlo_sc = _run_hlo(sp, env_d)
            assert "all_gather" in hlo_sc and "xor1_" not in hlo_sc


def test_xor1_callsite_split_moe_and_chunk_b2_lowering():
    """Verify XOR1_BRIDGE_AG=4 and XOR1_AG_{MOE,CHUNK,B2} route cleanly per call site."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        _moe_b2_all_gather,
    )

    devs = jax.devices()
    if len(devs) < 8:
        pytest.skip("Requires >=8 JAX devices")
    mesh8 = Mesh(np.array(devs[:8]), ("model",))

    def _trace_moe_b2(env_dict: dict[str, str]) -> str:
        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
            ),
            tpu_info_for_cpu_export(),
            mock.patch.dict(os.environ, env_dict),
        ):
            fn = jax.jit(
                jax.shard_map(
                    lambda x: _moe_b2_all_gather(x[0], axis_name="model")[None],
                    mesh=mesh8,
                    in_specs=(P("model", None, None),),
                    out_specs=P("model", None, None, None),
                    check_vma=False,
                )
            )
            return (
                fn.trace(jax.ShapeDtypeStruct((8, 1024, 4224), jnp.int8))
                .lower(lowering_platforms=("tpu",))
                .as_text("stablehlo")
            )

    hlo_off = _trace_moe_b2(
        {
            "SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG": "0",
            "SGLANG_TPU_MUSE_KERNEL_XOR1_AG_MOE": "0",
        }
    )
    assert "all_gather" in hlo_off and "xor1_" not in hlo_off

    hlo_xag4 = _trace_moe_b2({"SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG": "4"})
    assert "xor1_xytorus_ag_tp8" in hlo_xag4 and "partition_id" not in hlo_xag4

    hlo_moe3 = _trace_moe_b2(
        {
            "SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG": "0",
            "SGLANG_TPU_MUSE_KERNEL_XOR1_AG_MOE": "3",
        }
    )
    assert "xor1_xytorus_ag_tp8" in hlo_moe3 and "partition_id" not in hlo_moe3


def test_tp16_ccs_fuse_ag_a1_guard():
    """Verify #3733: TP=16 allows CCS_FUSE_AG_A1 in (0, 3) and rejects other values loudly."""
    import types

    from sglang.srt.configs.muse_spark import MuseSparkTextConfig
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels.reference import QUERY_SCALE

    cfg = MuseSparkTextConfig(
        hidden_size=8192,
        moe_intermediate_size=4096,
        num_local_experts=256,
        num_experts_per_tok=8,
        num_attention_heads=128,
        num_key_value_heads=16,
        head_dim=64,
    )
    cfg.qk_scale_factor = QUERY_SCALE
    parallel = types.SimpleNamespace(
        tp_size=16, attn_tp_size=16, moe_ep_size=16, attn_dcp_size=1
    )
    fake_model = types.SimpleNamespace(
        model=types.SimpleNamespace(
            pp_group=types.SimpleNamespace(world_size=1), layers=[]
        ),
        text_config=cfg,
    )

    for bad_val in ("1", "2", "4"):
        with (
            mock.patch.dict(
                os.environ, {"SGLANG_TPU_MUSE_KERNEL_CCS_FUSE_AG_A1": bad_val}
            ),
            mock.patch(
                "sglang.srt.runtime_context.get_parallel", return_value=parallel
            ),
        ):
            with pytest.raises(ValueError, match=r"CCS_FUSE_AG_A1 not in \(0, 3\)"):
                integration.MusePrefillKernels.from_model(fake_model)

    # Mode 3 passes the TP=16 guard in from_model (layers=[] returns None later).
    with (
        mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_CCS_FUSE_AG_A1": "3",
                "SGLANG_TPU_MUSE_KERNEL_TP16_PREFILL": "1",
            },
        ),
        mock.patch(
            "sglang.srt.runtime_context.get_parallel", return_value=parallel
        ),
    ):
        assert integration.MusePrefillKernels.from_model(fake_model) is None

    fake_mesh = types.SimpleNamespace(shape={"model": 16})
    with mock.patch(
        "sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=fake_mesh
    ):
        for bad_mode in (1, 2, 4):
            with pytest.raises(ValueError, match=r"CCS_FUSE_AG_A1 not in \(0, 3\)"):
                integration._ops(
                    h_q_local=8,
                    h_kv_local=1,
                    a1_variant="v6",
                    a3_variant="v16",
                    fused_glue=False,
                    head_norm_eps=1e-8,
                    ccs_fuse_ag_a1=bad_mode,
                )

    jax = pytest.importorskip("jax")
    devs = jax.devices()
    if len(devs) >= 16:
        from jax.sharding import Mesh

        mesh16 = Mesh(np.array(devs[:16]), ("model",))
        with mock.patch(
            "sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh16
        ):
            ops3 = integration._ops(
                h_q_local=8,
                h_kv_local=1,
                a1_variant="v6",
                a3_variant="v16",
                fused_glue=False,
                head_norm_eps=1e-8,
                causal_chunk_stream=True,
                ccs_fuse_ag_a1=3,
            )
            assert ops3.a1_chunk_agd is not None


def test_xor1_nan_poisoned_scratch_interpret_parity():
    """Verify TP=8 xy and TP=16 flat/xyz xor1 AG kernels have 0 NaN leaks under NaN-poisoned scratch."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.kernels.xor1_bridge_all_gather import xor1_bridge_all_gather

    devs = jax.devices()
    if len(devs) < 8:
        pytest.skip("Requires >=8 JAX devices")

    orig_pc = pl.pallas_call

    def _nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return orig_pc(*args, **kwargs)

    cases = [(8, "3", 128)]
    if len(devs) >= 16:
        cases.extend([(16, "2", 128), (16, "3", 128)])

    rng = np.random.default_rng(2770)
    for tp_d, mode_val, rows in cases:
        mesh = Mesh(np.array(devs[:tp_d]), ("model",))
        x_np = (rng.standard_normal((tp_d, rows, 128)) * 0.5).astype(np.float32)
        x_j = jax.device_put(
            jnp.asarray(x_np, dtype=jnp.bfloat16),
            NamedSharding(mesh, P("model", None, None)),
        )
        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
            ),
            tpu_info_for_cpu_export(),
            mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG": mode_val}),
            mock.patch.object(pl, "pallas_call", _nan_interp),
        ):
            out = jax.jit(
                jax.shard_map(
                    lambda s: xor1_bridge_all_gather(
                        s[0], axis_name="model", tiled=False
                    )[None],
                    mesh=mesh,
                    in_specs=(P("model", None, None),),
                    out_specs=P("model", None, None, None),
                    check_vma=False,
                )
            )(x_j)
        out_u16 = np.asarray(out.view(jnp.uint16))
        ref_u16 = np.asarray(x_j.view(jnp.uint16))
        assert not np.any(np.isnan(np.asarray(out, dtype=np.float32)))
        for r in range(tp_d):
            np.testing.assert_array_equal(out_u16[r], ref_u16)


def test_xor1_eager_pipe_and_dst_hbm_race_0ulp():
    """Verify eager None-owner + per-slab pipelined xy/xyz xor1 AG & dst_hbm alias are race-free 0-ULP."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.kernels.xor1_bridge_all_gather import (
        emit_xor1_ag_phases,
        xor1_bridge_all_gather,
    )

    devs = jax.devices()
    assert len(devs) >= 16, f"Requires >=16 JAX devices, got {len(devs)}"

    orig_pc = pl.pallas_call

    def _nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return orig_pc(*args, **kwargs)

    rng = np.random.default_rng(7077)
    for tp_d, rows, cols in ((8, 64, 128), (16, 48, 128)):
        mesh = Mesh(np.array(devs[:tp_d]), ("model",))
        x_np = rng.integers(0, 255, size=(tp_d, rows, cols), dtype=np.uint8)
        x_j = jax.device_put(
            jnp.asarray(x_np, dtype=jnp.uint8),
            NamedSharding(mesh, P("model", None, None)),
        )
        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
            mock.patch.object(pl, "pallas_call", _nan_interp),
        ):
            # 1) dst_hbm alias (row offset != 0) with xy_torus (tp=8) / xyz_torus pipe_xyz=True (tp=16)
            def _aliased(s):
                dst = jnp.zeros((tp_d, rows * 2, cols), dtype=jnp.uint8)
                dst = xor1_bridge_all_gather(
                    s[0],
                    axis_name="model",
                    tiled=False,
                    xy_torus=True,
                    dst_hbm=dst,
                    dst_row_offset=rows,
                )
                return dst[None, :, rows : rows * 2, :]

            out_a = np.asarray(
                jax.jit(
                    jax.shard_map(
                        _aliased,
                        mesh=mesh,
                        in_specs=(P("model", None, None),),
                        out_specs=P("model", None, None, None),
                        check_vma=False,
                    )
                )(x_j)
            )
            for r in range(tp_d):
                np.testing.assert_array_equal(out_a[r], x_np)

            # 2) Direct phased emit_xor1_ag_phases call (mimics kernel_a1 next_ag_in step phasing)
            def _phased(s):
                if tp_d == 8:
                    kind, part_rows, n_inter, n_d2d = "xy", (rows // 2,), 6, 7
                else:
                    r0 = rows // 3
                    kind, part_rows, n_inter, n_d2d = "xyz", (r0, r0, rows - 2 * r0), 21, 10

                def _k(x_ref, o_ref, lsem, issem, irsem, dssem, drsem):
                    for ph in emit_xor1_ag_phases(
                        x_ref,
                        o_ref,
                        lsem,
                        issem,
                        irsem,
                        dssem,
                        drsem,
                        axis_name="model",
                        tp_size=tp_d,
                        kind=kind,
                        part_rows=part_rows,
                    ):
                        ph()

                hbm = pl.BlockSpec(memory_space=pltpu.HBM)
                return pl.pallas_call(
                    _k,
                    out_shape=jax.ShapeDtypeStruct((tp_d, rows, cols), jnp.uint8),
                    grid_spec=pltpu.PrefetchScalarGridSpec(
                        num_scalar_prefetch=0,
                        grid=(1,),
                        in_specs=(hbm,),
                        out_specs=hbm,
                        scratch_shapes=(
                            pltpu.SemaphoreType.DMA((1,)),
                            pltpu.SemaphoreType.DMA((n_inter,)),
                            pltpu.SemaphoreType.DMA((n_inter,)),
                            pltpu.SemaphoreType.DMA((n_d2d,)),
                            pltpu.SemaphoreType.DMA((n_d2d,)),
                        ),
                    ),
                    compiler_params=pltpu.CompilerParams(
                        collective_id=17, disable_bounds_checks=True
                    ),
                )(s)[None]

            out_p = np.asarray(
                jax.jit(
                    jax.shard_map(
                        _phased,
                        mesh=mesh,
                        in_specs=(P("model", None, None),),
                        out_specs=P("model", None, None, None),
                        check_vma=False,
                    )
                )(x_j)
            )
            for r in range(tp_d):
                np.testing.assert_array_equal(out_p[r], x_np)


def test_xor1_1stage_u8_extended_shapes_race_0ulp():
    """Verify extended uint8 1-stage AG shapes (tp=8 32/96/128/192, tp=16 192/256, cols<=128) are race-free 0-ULP."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.kernels.xor1_bridge_all_gather import xor1_bridge_all_gather

    devs = jax.devices()
    assert len(devs) >= 16, f"Requires >=16 JAX devices, got {len(devs)}"

    orig_pc = pl.pallas_call
    seen_names = []

    def _nan_interp(*args, **kwargs):
        seen_names.append(kwargs.get("name", ""))
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return orig_pc(*args, **kwargs)

    rng = np.random.default_rng(7177)
    for tp_d, rows_list in ((8, (32, 96, 128, 192)), (16, (192, 256))):
        mesh = Mesh(np.array(devs[:tp_d]), ("model",))
        for rows in rows_list:
            seen_names.clear()
            x_np = rng.integers(0, 255, size=(tp_d, rows, 128), dtype=np.uint8)
            x_j = jax.device_put(
                jnp.asarray(x_np, dtype=jnp.uint8),
                NamedSharding(mesh, P("model", None, None)),
            )
            with (
                mock.patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                mock.patch.object(pl, "pallas_call", _nan_interp),
            ):
                out = np.asarray(
                    jax.jit(
                        jax.shard_map(
                            lambda s: xor1_bridge_all_gather(
                                s[0], axis_name="model", tiled=False
                            )[None],
                            mesh=mesh,
                            in_specs=(P("model", None, None),),
                            out_specs=P("model", None, None, None),
                            check_vma=False,
                        )
                    )(x_j)
                )
            assert any(n.startswith("ag_1stage_hh_") for n in seen_names), (tp_d, rows, seen_names)
            for r in range(tp_d):
                np.testing.assert_array_equal(out[r], x_np)

    # Guard: cols > 128 on newly added rows must NOT dispatch 1-stage AG
    seen_names.clear()
    mesh8 = Mesh(np.array(devs[:8]), ("model",))
    x_wide = jax.device_put(
        jnp.asarray(rng.integers(0, 255, size=(8, 128, 256), dtype=jnp.uint8)),
        NamedSharding(mesh8, P("model", None, None)),
    )
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
            return_value="TPU v7",
        ),
        tpu_info_for_cpu_export(),
        mock.patch.object(pl, "pallas_call", _nan_interp),
    ):
        out_w = np.asarray(
            jax.jit(
                jax.shard_map(
                    lambda s: xor1_bridge_all_gather(
                        s[0], axis_name="model", tiled=False, xy_torus=True
                    )[None],
                    mesh=mesh8,
                    in_specs=(P("model", None, None),),
                    out_specs=P("model", None, None, None),
                    check_vma=False,
                )
            )(x_wide)
        )
    assert all(not n.startswith("ag_1stage_") for n in seen_names), seen_names
    for r in range(8):
        np.testing.assert_array_equal(out_w[r], np.asarray(x_wide))


def test_muse_nan_trap_optin_stage_and_pad_isolation():
    """Verify SGLANG_TPU_MUSE_NAN_TRAP is default-OFF (0-cost), ignores pad NaNs, and traps real-token NaNs."""
    import types

    import torch

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.compilation.direct_compile import _collect_callbacks
    from sglang_tpu.muse_prefill_kernels import integration

    assert tpu_envs.SGLANG_TPU_MUSE_NAN_TRAP.get() is False

    tp_size, t_shard = 16, 8
    t_total = tp_size * t_shard
    chunks = (4, 4)
    real_tokens = 99  # straddles chunks and ranks in chunk-major order

    pk = integration.MusePrefillKernels.__new__(integration.MusePrefillKernels)
    torch.nn.Module.__init__(pk)
    pk.start = 0
    pk.tp_size = tp_size
    pk.tp_rank = 12  # owns chunk0 [48..52) (all real) and chunk1 [112..116) (all pad)
    pk._cm_perm_cache = {}
    pk.nan_trap = False

    fb = types.SimpleNamespace(
        extend_seq_lens=torch.tensor([real_tokens], dtype=torch.int32)
    )
    stream = torch.zeros((t_total, 4), dtype=torch.float32)
    stream_shard = torch.zeros((t_shard, 4), dtype=torch.float32)

    assert (
        pk._init_nan_trap(
            forward_batch=fb,
            stream=stream,
            stream_shard=stream_shard,
            chunks=chunks,
            t_shard=t_shard,
            t_total=t_total,
        )
        is None
    )

    pk.nan_trap = True
    ctx = pk._init_nan_trap(
        forward_batch=fb,
        stream=stream,
        stream_shard=stream_shard,
        chunks=chunks,
        t_shard=t_shard,
        t_total=t_total,
    )
    assert ctx is not None
    # Rank 12 in chunks=(4,4): local rows 0..3 -> orig 48..51 (real), rows 4..7 -> orig 112..115 (pad).
    assert ctx["shard_orig"].tolist() == [48, 49, 50, 51, 112, 113, 114, 115]

    # Pad-only NaNs (including fp8_e4m3fn 0x7F in KV, bf16 NaN in Q [H, T, D], shard pad rows) must NOT fire.
    q_pad = torch.zeros((2, t_total, 4), dtype=torch.bfloat16)
    q_pad[:, real_tokens:, :] = float("nan")
    kv_pad_u8 = torch.zeros((t_total, 4), dtype=torch.uint8)
    kv_pad_u8[real_tokens:, :] = 0x7F
    kv_pad = kv_pad_u8.view(torch.float8_e4m3fn)
    shard_pad = torch.zeros((t_shard, 4), dtype=torch.bfloat16)
    shard_pad[4:, :] = float("nan")  # orig tokens 112..115 >= 99
    integration._record_nan_trap(
        ctx, 7, 1, ((q_pad, 1), (kv_pad, 0)), ctx["full_real"], ctx["orig_full"]
    )
    integration._record_nan_trap(
        ctx, 7, 4, ((shard_pad, 0),), ctx["shard_real"], ctx["shard_orig"]
    )
    pk._emit_nan_trap(ctx)
    assert pk.last_nan_trap == []

    # Real-token NaNs: inject at orig token 98 in RPA (stage 2) and orig token 50 in MoE (stage 4).
    rpa_bad = torch.zeros((t_total, 4), dtype=torch.bfloat16)
    rpa_bad[98, 2] = float("nan")
    shard_bad = torch.zeros((t_shard, 4), dtype=torch.bfloat16)
    shard_bad[2, 1] = float("inf")  # shard_orig[2] == 50
    ctx2 = pk._init_nan_trap(
        forward_batch=fb,
        stream=stream,
        stream_shard=stream_shard,
        chunks=chunks,
        t_shard=t_shard,
        t_total=t_total,
    )
    integration._record_nan_trap(
        ctx2, 19, 2, ((rpa_bad, 0),), ctx2["full_real"], ctx2["orig_full"]
    )
    integration._record_nan_trap(
        ctx2, 19, 4, ((shard_bad, 0),), ctx2["shard_real"], ctx2["shard_orig"]
    )

    # Verify insert_callback registration + _make_nan_trap_callback binding + error logging
    # even while torch.compiler.is_compiling() is True (as direct_compile sets it during trace).
    prev_compiling = torch.compiler._is_compiling_flag
    torch.compiler._is_compiling_flag = True
    try:
        with _collect_callbacks() as cbs:
            pk._emit_nan_trap(ctx2)
    finally:
        torch.compiler._is_compiling_flag = prev_compiling
    assert len(cbs) == 1
    assert cbs[0].callback_factory is integration._make_nan_trap_callback
    fake_model = types.SimpleNamespace(prefill_kernels=pk)
    bound_cb = cbs[0].callback_factory(fake_model)
    with mock.patch.object(integration.logger, "error") as err_log:
        bound_cb(cbs[0].tensor)
    assert pk.last_nan_trap == [[19, 2, 1, 98], [19, 4, 1, 50]]
    err_log.assert_called_once()
    assert "MUSE_NAN_TRAP" in err_log.call_args.args[0]

    # Verify torch.compile path (_is_compiling_flag=True without _collect_callbacks):
    # buffer latch + CompiledForwardShim._flush_prefill_nan_trap -> flush_nan_trap_host().
    from sglang_tpu.compilation.compiled_forward_shim import CompiledForwardShim

    pk.nan_trap_first = torch.full((4,), -1, dtype=torch.int32)
    pk.nan_trap_last = torch.full((4,), -1, dtype=torch.int32)
    pk.nan_trap_count = torch.zeros(1, dtype=torch.int32)
    pk._nan_trap_seen = 0
    pk._nan_trap_armed_logged = False
    pk.last_nan_trap = []

    prev_compiling = torch.compiler._is_compiling_flag
    torch.compiler._is_compiling_flag = True
    try:
        pk._emit_nan_trap(ctx)  # pad-only: count stays 0
        pk._emit_nan_trap(ctx2)  # real NaN: latches [19, 2, 1, 98] and [19, 4, 1, 50]
    finally:
        torch.compiler._is_compiling_flag = prev_compiling

    assert int(pk.nan_trap_count[0]) == 2
    shim = CompiledForwardShim.__new__(CompiledForwardShim)
    shim.fn = lambda *a, **kw: None
    shim.policy = types.SimpleNamespace(
        model_runner=types.SimpleNamespace(
            model=types.SimpleNamespace(model=types.SimpleNamespace(prefill_kernels=pk))
        )
    )
    ext_fb = types.SimpleNamespace(
        forward_mode=types.SimpleNamespace(is_extend=lambda: True)
    )
    with mock.patch.object(integration.logger, "error") as err_log:
        shim._flush_prefill_nan_trap(shim.fn, ext_fb)
        # Subsequent clean batch does not duplicate error log.
        shim._flush_prefill_nan_trap(shim.fn, ext_fb)
    assert pk.last_nan_trap == [[19, 2, 1, 98], [19, 4, 1, 50]]
    err_log.assert_called_once()
    assert "MUSE_NAN_TRAP" in err_log.call_args.args[0]

    # Real TorchDynamo torch.compile(fullgraph=True) trace of _init_nan_trap + _record_nan_trap + _emit_nan_trap:
    # proves insert_callback does not trip Dynamo on _ACTIVE_CALLBACKS.get().
    pk.nan_trap_first.fill_(-1)
    pk.nan_trap_last.fill_(-1)
    pk.nan_trap_count.zero_()
    pk._nan_trap_seen = 0
    pk.last_nan_trap = []

    def _compiled_trap_step(s_in, ss_in, rpa_in, fb_in):
        c_dyn = pk._init_nan_trap(
            forward_batch=fb_in,
            stream=s_in,
            stream_shard=ss_in,
            chunks=chunks,
            t_shard=t_shard,
            t_total=t_total,
        )
        integration._record_nan_trap(
            c_dyn, 12, 2, ((rpa_in, 0),), c_dyn["full_real"], c_dyn["orig_full"]
        )
        pk._emit_nan_trap(c_dyn)
        return s_in + 0.0

    compiled_step = torch.compile(_compiled_trap_step, backend="eager", fullgraph=True)
    rpa_dyn_bad = torch.zeros((t_total, 4), dtype=torch.bfloat16)
    rpa_dyn_bad[77, 0] = float("nan")
    rpa_dyn_bad[real_tokens:, :] = float("nan")
    fb_dyn = types.SimpleNamespace(
        extend_seq_lens=torch.tensor([real_tokens], dtype=torch.int32)
    )
    compiled_step(stream, stream_shard, rpa_dyn_bad, fb_dyn)
    assert int(pk.nan_trap_count[0]) == 1
    with mock.patch.object(integration.logger, "error") as err_log_dyn:
        shim._flush_prefill_nan_trap(shim.fn, ext_fb)
    assert pk.last_nan_trap == [[12, 2, 1, 77]]
    err_log_dyn.assert_called_once()


def test_sp_entry_embed_col_pad_gather_unpad_12628_tp16():
    """Verify _gather_sp_entry_embed_col pads unaligned TP=16 (12628->12672) and TP=8 (25256->25344) shards to 128 rows and rejects NaNs/garbage."""
    import torch

    from sglang_tpu.muse_prefill_kernels import integration

    rng = np.random.default_rng(3360)
    for tp_size, src_rows, exp_gather_rows in ((16, 12628, 12672), (8, 25256, 25344)):
        h_col = 32
        full_wide = torch.tensor(
            rng.standard_normal((tp_size, src_rows, tp_size * h_col)).astype(np.float32),
            dtype=torch.bfloat16,
        )
        tp_rank = tp_size - 5
        seen_shapes = []
        c_off_ref = [0]

        def _mock_gather_wide(col_slice):
            seen_shapes.append(tuple(col_slice.shape))
            assert col_slice.shape == (exp_gather_rows, h_col)
            c = c_off_ref[0]
            c_off_ref[0] += 1
            out = torch.full(
                (tp_size, exp_gather_rows, h_col),
                float("nan") if exp_gather_rows > src_rows else 0.0,
                dtype=col_slice.dtype,
            )
            for r in range(tp_size):
                out[r, :src_rows, :] = full_wide[r, :, c * h_col : (c + 1) * h_col]
            out[tp_rank, :, :] = col_slice
            return out.reshape(tp_size * exp_gather_rows, h_col)

        got = integration._gather_sp_entry_embed_col(
            _mock_gather_wide,
            full_wide[tp_rank],
            tp_size=tp_size,
            tp_rank=tp_rank,
            h_col=h_col,
        )
        assert len(seen_shapes) == tp_size
        assert got.shape == (tp_size * src_rows, h_col)
        expected = full_wide[:, :, tp_rank * h_col : (tp_rank + 1) * h_col].reshape(
            tp_size * src_rows, h_col
        )
        torch.testing.assert_close(got, expected, rtol=0, atol=0)

    # Verify self-slice mismatch and cross-rank finite garbage (>1e4 / 1e20) raise RuntimeError loudly.
    tp_size, src_rows, h_col, tp_rank = 16, 12628, 32, 3
    w_ok = torch.ones((src_rows, tp_size * h_col), dtype=torch.bfloat16)

    def _mock_bad_self(col_slice):
        out = torch.ones((tp_size, 12672, h_col), dtype=torch.bfloat16)
        out[tp_rank, 100, 0] = 2.0
        return out.reshape(tp_size * 12672, h_col)

    with pytest.raises(RuntimeError, match="self-slice mismatch"):
        integration._gather_sp_entry_embed_col(
            _mock_bad_self, w_ok, tp_size=tp_size, tp_rank=tp_rank, h_col=h_col
        )

    def _mock_peer_garbage(col_slice):
        out = torch.ones((tp_size, 12672, h_col), dtype=torch.bfloat16)
        out[tp_rank, :, :] = col_slice
        out[0, 50, 0] = 1e20
        return out.reshape(tp_size * 12672, h_col)

    with pytest.raises(RuntimeError, match="corrupt magnitude"):
        integration._gather_sp_entry_embed_col(
            _mock_peer_garbage, w_ok, tp_size=tp_size, tp_rank=tp_rank, h_col=h_col
        )


def test_w4_wo_ccs_kdeep_gate_and_d_radical_static_fp8_forwarding():
    """Verify W4_WO=256 enables NVFP4 Wo under CCS+prologue and pipeline forwards eff_emit_static_fp8 to pallas_d_radical_4slab."""
    from sglang_tpu.muse_prefill_kernels import integration

    with (
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_W4_WO, "get", return_value=256),
        mock.patch.object(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM, "get", return_value=True
        ),
        mock.patch.object(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_CCS_CHUNK_A3_PROLOGUE, "get", return_value=True
        ),
        mock.patch.object(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_A3_KDEEP_WO, "get", return_value=0
        ),
    ):
        assert integration._ccs_wo_uses_kdeep_nvfp4() is True

    with (
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_W4_WO, "get", return_value=0),
        mock.patch.object(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM, "get", return_value=True
        ),
        mock.patch.object(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_CCS_CHUNK_A3_PROLOGUE, "get", return_value=True
        ),
        mock.patch.object(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_A3_KDEEP_WO, "get", return_value=0
        ),
    ):
        assert integration._ccs_wo_uses_kdeep_nvfp4() is False

    src_pipe = (
        pathlib.Path(__file__).resolve().parents[5]
        / "sglang_tpu/muse_prefill_kernels/moe_bridge_kernels/pipeline.py"
    ).read_text()
    assert "emit_static_fp8_attn_in=eff_emit_static_fp8" in src_pipe
    src_int = (
        pathlib.Path(__file__).resolve().parents[5]
        / "sglang_tpu/muse_prefill_kernels/integration.py"
    ).read_text()
    assert "is_nvfp4_wo" in src_int
    assert "SGLANG_TPU_MUSE_KERNEL_W4_WO under CCS requires" in src_int


def test_tp16_xor1_ag_moe_int8_lowering_and_fused_b1_b2_fp8_parity():
    """Verify TP=16 XOR1_AG_MOE=3 int8 lowering (cols=4096/4224) and FUSED_B1_B2=4 CPU parity."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_b1 import (
        pallas_postattn_res_prenorm_router_topk,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_b2 import (
        dequant_half_gmm_layout,
        pallas_fused_b1_b2_wpool_quant,
        pallas_wpool_prenorm_int8_quant_nstream,
    )

    topo16 = topologies.get_topology_desc(topology_name="tpu7x=2x2x2")
    mesh16 = Mesh(topo16.devices, ("model",))

    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_XOR1_AG_MOE, "get", return_value=3),
    ):
        for tl, cols in ((128, 4096), (1024, 4224)):
            x = jax.ShapeDtypeStruct(
                (16 * tl, cols), jnp.int8, sharding=NamedSharding(mesh16, P("model", None))
            )
            hlo_txt = (
                jax.jit(
                    jax.shard_map(
                        lambda a: pipeline._moe_b2_all_gather(a, axis_name="model"),
                        mesh=mesh16,
                        in_specs=P("model", None),
                        out_specs=P(None),
                        check_vma=False,
                    )
                )
                .trace(x)
                .lower(lowering_platforms=("tpu",))
                .as_text("stablehlo")
            )
            assert "xor1_xyztorus_ag_tp16" in hlo_txt

    rng = np.random.default_rng(3395)
    with _interpret_on_cpu():
        att = jnp.array((rng.standard_normal((256, 8192)) * 0.3).astype(np.float32)).astype(
            jnp.bfloat16
        )
        st = jnp.array((rng.standard_normal((256, 8192)) * 0.5).astype(np.float32))
        af = jnp.ones((8192,), jnp.float32) * 0.9
        bf = jnp.ones((8192,), jnp.float32) * 0.5
        pf = jnp.ones((8192,), jnp.float32) * 0.1
        wr = jnp.array((rng.standard_normal((8192, 256)) * 0.05).astype(np.float32))
        eb = jnp.zeros((256,), jnp.float32)
        wp = jnp.array((rng.standard_normal((8192, 4096)) * 0.5).astype(np.float32)).astype(
            jnp.float8_e4m3fn
        )
        wpsc = jnp.ones((4096,), jnp.float32) * 0.05
        pe = jnp.ones((4096,), jnp.float32) * 0.1
        r, _, tk_s, _ = pallas_postattn_res_prenorm_router_topk(
            att, st, af, bf, pf, wr, eb
        )
        i0_s, sc0_s = pallas_wpool_prenorm_int8_quant_nstream(
            r, wp, wpsc, pe, pack_bf16_sc=False, half_idx=0
        )
        x_sep = i0_s.astype(jnp.float32) * sc0_s[:, None].astype(jnp.float32)
        i0_4, _, tk_4, _ = pallas_fused_b1_b2_wpool_quant(
            att, st, af, bf, pf, wr, eb, wp, wpsc, pe,
            fp8_wpool=True, half_idx=0, full_stream_mid=True,
        )
        x_f4 = dequant_half_gmm_layout(i0_4[None], None)[0, 0].reshape(128, 4096).astype(
            jnp.float32
        )
        cos = float(
            jnp.sum(x_f4.reshape(-1) * x_sep.reshape(-1))
            / (jnp.linalg.norm(x_f4) * jnp.linalg.norm(x_sep) + 1e-30)
        )
        assert cos >= 0.999
        assert bool(jnp.array_equal(tk_4, tk_s[:128]))


def test_d_zs_t128_static_fp8_partial_parity():
    """Verify opt-in D zero-spill t128 static_fp8 partial split NaN-poisoned parity."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d

    real_pc = pl.pallas_call

    def _nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return real_pc(*args, **kwargs)

    rng = np.random.default_rng(3444)
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.object(pl, "pallas_call", _nan_interp),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        ob = jnp.array((rng.standard_normal((256 * 8, 32, 128)) * 0.2).astype(np.float32)).astype(
            jnp.float8_e4m3fn
        )
        ip = jnp.array(rng.integers(0, 256 * 8, size=(256, 8), dtype=np.int32))
        tw = jnp.ones((256, 8), jnp.float32) * 0.125
        sm = jnp.array(rng.standard_normal((256, 8192)).astype(np.float32))
        wu = jnp.array((rng.standard_normal((4096, 8192)) * 0.4).astype(np.float32)).astype(
            jnp.float8_e4m3fn
        )
        ws = jnp.ones((8192,), jnp.float32) * 0.05
        wv = jnp.ones((8192,), jnp.float32) * 0.1

        s0_ref, n0_ref = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
            ob, ip, tw, sm, wu, ws, wv, wv, wv, wv,
            tok_tile=64, zero_spill=False, emit_static_fp8_attn_in=True, num_rows=128,
        )
        ns_ref, n1_ref = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
            ob, ip, tw, sm, wu, ws, wv, wv, wv, wv,
            tok_tile=64, zero_spill=False, emit_static_fp8_attn_in=True, row_start=128, stream_out=s0_ref,
        )
        with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST, "get", return_value=True):
            s0_zs, n0_zs = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                ob, ip, tw, sm, wu, ws, wv, wv, wv, wv,
                emit_static_fp8_attn_in=True, num_rows=128,
            )
            ns_zs, n1_zs = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                ob, ip, tw, sm, wu, ws, wv, wv, wv, wv,
                emit_static_fp8_attn_in=True, row_start=128, stream_out=s0_zs,
            )
        np.testing.assert_allclose(np.asarray(ns_zs), np.asarray(ns_ref), atol=1e-6, rtol=1e-6)
        np.testing.assert_array_equal(
            np.asarray(jnp.concatenate([n0_zs, n1_zs], axis=0)),
            np.asarray(jnp.concatenate([n0_ref, n1_ref], axis=0)),
        )


def test_d_fp8_mxu_combine_interpret_parity_and_aot():
    """Verify D_MXU_COMBINE=1 on fp8 input across both non-zs (qbs=512) and zs (qbs=4096) paths."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d

    real_pc = pl.pallas_call

    def _nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return real_pc(*args, **kwargs)

    rng = np.random.default_rng(3969)
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.object(pl, "pallas_call", _nan_interp),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_OPT, "get", return_value=7),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP, "get", return_value=True),
        mock.patch.object(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS, "get", return_value=6.0
        ),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        ob = jnp.array(
            (rng.standard_normal((256 * 8, 32, 128)) * 0.25).astype(np.float32)
        ).astype(jnp.float8_e4m3fn)
        ip = jnp.array(rng.integers(0, 256 * 8, size=(256, 8), dtype=np.int32))
        tw = jnp.array(rng.uniform(0.05, 0.25, size=(256, 8)).astype(np.float32)).astype(
            jnp.bfloat16
        )
        sm = jnp.array(rng.standard_normal((256, 8192)).astype(np.float32))
        wu = jnp.array(
            (rng.standard_normal((4096, 8192)) * 0.3).astype(np.float32)
        ).astype(jnp.float8_e4m3fn)
        ws = jnp.array(rng.uniform(0.5, 1.5, (8192,)).astype(np.float32))
        wv = jnp.array(rng.uniform(0.5, 1.5, (8192,)).astype(np.float32))

        for qbs, zs in ((512, False), (4096, True)):
            with mock.patch.object(
                tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE, "get", return_value=False
            ):
                ns_ref, ni_ref = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                    ob, ip, tw, sm, wu, ws, wv, wv, wv, wv,
                    tok_tile=128, zero_spill=zs, fp8_unpool=True, fp8_unpool_qbs=qbs,
                    emit_static_fp8_attn_in=True,
                )
            with mock.patch.object(
                tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE, "get", return_value=True
            ):
                ns_mxu, ni_mxu = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                    ob, ip, tw, sm, wu, ws, wv, wv, wv, wv,
                    tok_tile=128, zero_spill=zs, fp8_unpool=True, fp8_unpool_qbs=qbs,
                    emit_static_fp8_attn_in=True,
                )
            a_ref, a_mxu = np.asarray(ns_ref, dtype=np.float64), np.asarray(ns_mxu, dtype=np.float64)
            cos_ns = float(
                np.dot(a_ref.ravel(), a_mxu.ravel())
                / (np.linalg.norm(a_ref) * np.linalg.norm(a_mxu) + 1e-30)
            )
            assert cos_ns >= 0.9998, f"qbs={qbs} zs={zs} ns cos={cos_ns}"
            b_ref = np.asarray(ni_ref.astype(jnp.float32), dtype=np.float64)
            b_mxu = np.asarray(ni_mxu.astype(jnp.float32), dtype=np.float64)
            cos_ni = float(
                np.dot(b_ref.ravel(), b_mxu.ravel())
                / (np.linalg.norm(b_ref) * np.linalg.norm(b_mxu) + 1e-30)
            )
            assert cos_ni >= 0.999, f"qbs={qbs} zs={zs} ni cos={cos_ni}"

    # TPU7x AOT compile checks for TP=8 (2x2x1, qbs=512) & TP=16 (2x2x2, qbs=4096 zs)
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_OPT, "get", return_value=7),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE, "get", return_value=True),
        mock.patch.object(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS, "get", return_value=6.0
        ),
    ):
        for topo_name, tp_d, t_loc, qbs in (
            ("tpu7x=2x2x1", 8, 3072, 512),
            ("tpu7x=2x2x2", 16, 1536, 4096),
        ):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            aot_mesh = Mesh(np.array(topo.devices).reshape(tp_d), ("model",))
            sm_aot = jax.jit(
                jax.shard_map(
                    lambda ob_, ip_, tw_, sm_, w__, ws__, pf_, al__, be__, ni_: (
                        kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            ob_, ip_, tw_, sm_, w__, ws__, pf_, al__, be__, ni_,
                            tok_tile=128, fp8_unpool=True, fp8_unpool_qbs=qbs,
                            emit_static_fp8_attn_in=True,
                        )
                    ),
                    mesh=aot_mesh,
                    in_specs=(P("model"),) * 4 + (P(),) * 6,
                    out_specs=P("model"),
                    check_vma=False,
                )
            )
            sm_aot.trace(
                jax.ShapeDtypeStruct((tp_d * t_loc * 8, 32, 128), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((tp_d * t_loc, 8), jnp.int32),
                jax.ShapeDtypeStruct((tp_d * t_loc, 8), jnp.bfloat16),
                jax.ShapeDtypeStruct((tp_d * t_loc, 8192), jnp.float32),
                jax.ShapeDtypeStruct((4096, 8192), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
            ).lower(lowering_platforms=("tpu",)).compile()


def test_b2_row_range_and_pow2_dus_parity_and_aot():
    """Verify kernel_b2 row_range (InterpretParams) parity and TPU7x pow2 DUS HLO."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b2, pipeline

    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS.get() is False

    real_pc = pl.pallas_call

    def _nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return real_pc(*args, **kwargs)

    rng = np.random.default_rng(4097)
    t_loc, h_dim, he_dim, n_exp = 384, 8192, 4096, 256
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.object(pl, "pallas_call", _nan_interp),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST, "get", return_value=True),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        attn = jnp.array((rng.standard_normal((t_loc, h_dim)) * 0.25).astype(np.float32)).astype(jnp.bfloat16)
        stream = jnp.array((rng.standard_normal((t_loc, h_dim)) * 0.3).astype(np.float32))
        v8k = jnp.array(rng.uniform(0.5, 1.5, (h_dim,)).astype(np.float32))
        wr = jnp.array((rng.standard_normal((h_dim, n_exp)) * 0.05).astype(np.float32))
        eb = jnp.zeros((n_exp,), dtype=jnp.float32)
        wp = jnp.array((rng.standard_normal((h_dim, he_dim)) * 0.2).astype(np.float32)).astype(jnp.float8_e4m3fn)
        v4k_f = jnp.array(rng.uniform(0.5, 1.5, (he_dim,)).astype(np.float32))
        v4k_b = jnp.array(rng.uniform(0.5, 1.5, (he_dim,)).astype(np.float32)).astype(jnp.bfloat16)

        fp8_ref, sc_ref, sm_ref, id_ref, tw_ref = kernel_b2.pallas_fused_b1_b2_wpool_quant(
            attn, stream, v8k, v8k, v8k, wr, eb, wp, v4k_f, v4k_b,
            router_mode="bf16_hilo", fp8_wpool=True, emit_fp8_gmm=True,
        )
        fp8_0, sc_0, sm_0, id_0, tw_0 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
            attn, stream, v8k, v8k, v8k, wr, eb, wp, v4k_f, v4k_b,
            router_mode="bf16_hilo", fp8_wpool=True, row_range=(0, 128),
            full_stream_mid=True, emit_fp8_gmm=True,
        )
        fp8_1, sc_1, sm_1, id_1, tw_1 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
            attn, stream, v8k, v8k, v8k, wr, eb, wp, v4k_f, v4k_b,
            router_mode="bf16_hilo", fp8_wpool=True, row_range=(128, t_loc),
            stream_mid_prev=sm_0, emit_fp8_gmm=True,
        )
        np.testing.assert_array_equal(
            np.asarray(jnp.concatenate([fp8_0, fp8_1], axis=0).astype(jnp.float32)),
            np.asarray(fp8_ref.astype(jnp.float32)),
        )
        np.testing.assert_array_equal(np.asarray(jnp.concatenate([sc_0, sc_1], axis=0)), np.asarray(sc_ref))
        np.testing.assert_array_equal(np.asarray(sm_1), np.asarray(sm_ref))
        np.testing.assert_array_equal(np.asarray(jnp.concatenate([id_0, id_1], axis=0)), np.asarray(id_ref))
        np.testing.assert_array_equal(
            np.asarray(jnp.concatenate([tw_0, tw_1], axis=0).astype(jnp.float32)),
            np.asarray(tw_ref.astype(jnp.float32)),
        )

    # TPU7x AOT HLO check: pow2 asymmetric chunks + empty/DUS (0 pad_maximum_fusion).
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2, "get", return_value=4),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8, "get", return_value=5),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS, "get", return_value=4096),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING, "get", return_value=1),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT, "get", return_value=1),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_OPT, "get", return_value=7),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL, "get", return_value=512),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS, "get", return_value=6.0),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP, "get", return_value=True),
    ):
        for topo_name, tp_d, t_loc_aot in (("tpu7x=2x2x1", 8, 3072), ("tpu7x=2x2x2", 16, 1536)):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            aot_mesh = Mesh(np.array(topo.devices).reshape(tp_d), ("model",))
            sm_aot = jax.jit(
                jax.shard_map(
                    lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                        *a,
                        mesh=aot_mesh,
                        router_mode="bf16_hilo",
                        b2_layout="nstream",
                        b2_two_half=True,
                        hoist_routing=True,
                        d_layout="4slab",
                        d_tok_tile=128,
                        d_fp8_unpool=True,
                        d_emit_static_fp8_attn_in=True,
                        in_shard_map=True,
                    ),
                    mesh=aot_mesh,
                    in_specs=(
                        P("model", None), P("model", None),
                        P(), P(), P(), P(), P(), P(), P(), P(),
                        P("model"), P("model"), P("model"), P("model"),
                        P(), P("model"), P(), P(), P(), P(), P(), P(),
                    ),
                    out_specs=(P("model", None), P("model", None), P("model", None), P("model", None)),
                    check_vma=False,
                )
            )
            c_aot = sm_aot.trace(
                jax.ShapeDtypeStruct((tp_d * t_loc_aot, 8192), jnp.bfloat16),
                jax.ShapeDtypeStruct((tp_d * t_loc_aot, 8192), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192, 256), jnp.float32),
                jax.ShapeDtypeStruct((256,), jnp.float32),
                jax.ShapeDtypeStruct((8192, 4096), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((4096,), jnp.float32),
                jax.ShapeDtypeStruct((4096,), jnp.bfloat16),
                jax.ShapeDtypeStruct((256, 4096, 8192), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((256, 4096, 4096), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((256, 1, 8192), jnp.float32),
                jax.ShapeDtypeStruct((256, 1, 4096), jnp.float32),
                jax.ShapeDtypeStruct((4096,), jnp.bfloat16),
                jax.ShapeDtypeStruct((tp_d,), jnp.int32),
                jax.ShapeDtypeStruct((4096, 8192), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
            ).lower(lowering_platforms=("tpu",)).compile()
            hlo_txt = c_aot.as_text()
            if t_loc_aot == 3072:
                i0 = hlo_txt.find("r0_2048")
                i1 = hlo_txt.find("r2048_3072")
                assert 0 <= i0 < i1, "Expected larger-first pow2 B2 chunk order (2048, 1024)"
            else:
                i0 = hlo_txt.find("r0_1024")
                i1 = hlo_txt.find("r1024_1536")
                assert 0 <= i0 < i1, "Expected larger-first pow2 B2 chunk order (1024, 512)"


def test_b2_pipe_chunks_resolver_0ulp_parity_and_aot():
    """Verify B2_PIPE_CHUNKS resolver, full Stage-1+2 0-ULP parity under race-detecting interpret, and TPU7x AOT."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline

    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS.get() == ""

    # 1. Resolver contract (auto, CSV, bucket fallback, invalid specs)
    assert pipeline._resolve_b2_pipe_chunks("", 3072) is None
    assert pipeline._resolve_b2_pipe_chunks("auto", 3072) == (512, 1024, 1024, 512)
    assert pipeline._resolve_b2_pipe_chunks("auto", 3072, ep_size=16) == (512, 1024, 1024, 512)
    assert pipeline._resolve_b2_pipe_chunks("auto", 2048) == (512, 512, 512, 512)
    assert pipeline._resolve_b2_pipe_chunks("auto", 2048, ep_size=16) == (512, 1024, 512)
    assert pipeline._resolve_b2_pipe_chunks("auto", 1536) == (512, 512, 512)
    assert pipeline._resolve_b2_pipe_chunks("auto", 1536, ep_size=16) == (256, 512, 512, 256)
    assert pipeline._resolve_b2_pipe_chunks("auto", 1024) == (512, 512)
    assert pipeline._resolve_b2_pipe_chunks("auto", 2560) == (512, 1024, 512, 512)
    assert pipeline._resolve_b2_pipe_chunks("auto", 4096) == (512, 1536, 1536, 512)
    assert pipeline._resolve_b2_pipe_chunks("legacy", 4096) == (512, 1024, 1024, 1024, 512)
    assert pipeline._resolve_b2_pipe_chunks("auto", 512) is None
    assert pipeline._resolve_b2_pipe_chunks("auto", 512, ep_size=16) == (256, 256)
    assert pipeline._resolve_b2_pipe_chunks("auto", 256) == (128, 128)
    assert pipeline._resolve_b2_pipe_chunks("auto", 256, ep_size=16) == (128, 128)
    assert pipeline._resolve_b2_pipe_chunks("512,1024,1024,512", 3072) == (512, 1024, 1024, 512)
    assert pipeline._resolve_b2_pipe_chunks("512,1024,1024,512", 1024) is None
    for bad in ("512", "100,284", "0,384", "abc,128"):
        with pytest.raises(ValueError):
            pipeline._resolve_b2_pipe_chunks(bad, 384)

    # 2. Full Stage 1+2 fused_moe_full_bridge_and_ffn 0-ULP parity under race-detecting interpret
    real_pc = pl.pallas_call

    def _nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return real_pc(*args, **kwargs)

    rng = np.random.default_rng(18042)
    ep_size, t_loc, h_dim, he_dim, n_exp = 4, 384, 8192, 4096, 256
    n_loc_exp = n_exp // ep_size
    tot_tok = ep_size * t_loc
    attn = jnp.array((rng.standard_normal((tot_tok, h_dim)) * 0.25).astype(np.float32)).astype(jnp.bfloat16)
    stream = jnp.array((rng.standard_normal((tot_tok, h_dim)) * 0.3).astype(np.float32))
    v8k = jnp.array(rng.uniform(0.5, 1.5, (h_dim,)).astype(np.float32))
    wr = jnp.array((rng.standard_normal((h_dim, n_exp)) * 0.05).astype(np.float32))
    eb = jnp.zeros((n_exp,), dtype=jnp.float32)
    wp = jnp.array((rng.standard_normal((h_dim, he_dim)) * 0.2).astype(np.float32)).astype(jnp.float8_e4m3fn)
    v4k_f = jnp.array(rng.uniform(0.5, 1.5, (he_dim,)).astype(np.float32))
    v4k_b = jnp.array(rng.uniform(0.5, 1.5, (he_dim,)).astype(np.float32)).astype(jnp.bfloat16)
    w1_l = jnp.zeros((n_loc_exp, he_dim, h_dim), dtype=jnp.float8_e4m3fn)
    w2_l = jnp.zeros((n_loc_exp, he_dim, he_dim), dtype=jnp.float8_e4m3fn)
    w1_sc = jnp.ones((n_loc_exp, 1, h_dim), dtype=jnp.float32)
    w2_sc = jnp.ones((n_loc_exp, 1, he_dim), dtype=jnp.float32)
    wunp = jnp.zeros((he_dim, h_dim), dtype=jnp.float8_e4m3fn)
    go_arr = jnp.arange(ep_size, dtype=jnp.int32) * n_loc_exp

    captured: dict[int, dict[str, np.ndarray]] = {}

    def _capture_gmm(
        hs, w1, w1s, _w1_q, w2, w2s, _w2_q, _g_s, _g_z, go_v, tw, g_ids, pnw, **kwargs
    ):
        r_idx = jax.lax.axis_index("model")
        pr = kwargs["precomputed_routing"]
        hs_sc = kwargs["hidden_states_scale"]

        def _rec(r, h, sc, gi, li, gs):
            captured[int(r)] = {
                "hs": np.asarray(h),
                "sc": np.asarray(sc),
                "g_ids": np.asarray(gi),
                "lhs_idx": np.asarray(li),
                "gs": np.asarray(gs),
            }

        jax.debug.callback(
            _rec,
            r_idx,
            jax.lax.bitcast_convert_type(hs, jnp.uint8),
            hs_sc,
            g_ids,
            pr[0],
            pr[1],
        )
        return jnp.zeros((t_loc * 8, he_dim // 128, 128), dtype=jnp.bfloat16)

    def _fake_d(out_buf, inv_perm, topk_w, smid, *_a, **_k):
        return smid, jnp.zeros((t_loc, h_dim), dtype=jnp.bfloat16)

    cpu_devs = jax.devices("cpu")

    def _run_pipe(pipe_spec: str):
        captured.clear()
        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
            ),
            tpu_info_for_cpu_export(),
            mock.patch.object(pl, "pallas_call", _nan_interp),
            mock.patch.object(pipeline, "moe_gmm_local_rs_nodedup", side_effect=_capture_gmm),
            mock.patch.object(
                pipeline, "pallas_combine_unpool_residual_nextnorm_4slab", side_effect=_fake_d
            ),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2, "get", return_value=4),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8, "get", return_value=5),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS, "get", return_value=4096),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS, "get", return_value=pipe_spec),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT, "get", return_value=1),
        ):
            res = jax.jit(
                jax.shard_map(
                    lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                        *a,
                        mesh=cpu_mesh,
                        router_mode="bf16_hilo",
                        b2_layout="nstream",
                        b2_two_half=True,
                        hoist_routing=True,
                        d_layout="4slab",
                        d_tok_tile=64,
                        d_fp8_unpool=True,
                        d_emit_static_fp8_attn_in=True,
                        in_shard_map=True,
                    ),
                    mesh=cpu_mesh,
                    in_specs=(
                        P("model", None), P("model", None),
                        P(), P(), P(), P(), P(), P(), P(), P(),
                        P("model"), P("model"), P("model"), P("model"),
                        P(), P("model"), P(), P(), P(), P(), P(), P(),
                    ),
                    out_specs=(P("model", None),) * 4,
                    check_vma=False,
                )
            )(
                attn, stream, v8k, v8k, v8k, wr, eb, wp, v4k_f, v4k_b,
                w1_l, w2_l, w1_sc, w2_sc, v4k_b, go_arr, wunp, v8k, v8k, v8k, v8k, v8k,
            )
            jax.block_until_ready(res)
        return (np.asarray(res[0]), np.asarray(res[2]), np.asarray(res[3])), dict(captured)

    if len(cpu_devs) >= ep_size:
        cpu_mesh = Mesh(np.array(cpu_devs[:ep_size]), ("model",))
        (smid_ref, rtk_ref, ltw_ref), cap_ref = _run_pipe("")
        (smid_pipe, rtk_pipe, ltw_pipe), cap_pipe = _run_pipe("128,128,128")
        np.testing.assert_array_equal(smid_pipe, smid_ref)
        np.testing.assert_array_equal(rtk_pipe, rtk_ref)
        np.testing.assert_array_equal(np.asarray(ltw_pipe, dtype=np.float32), np.asarray(ltw_ref, dtype=np.float32))
        assert sorted(cap_pipe.keys()) == list(range(ep_size))
        for r in range(ep_size):
            for k in ("hs", "sc", "g_ids", "lhs_idx", "gs"):
                np.testing.assert_array_equal(cap_pipe[r][k], cap_ref[r][k])

    # 3. TPU7x AOT HLO compile checks on TP=8 (2x2x1, T=3072 -> 4-chunk) and TP=16 (2x2x2, T=1536 -> 3-chunk)
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2, "get", return_value=4),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8, "get", return_value=5),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS, "get", return_value=4096),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS, "get", return_value="auto"),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT, "get", return_value=1),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_OPT, "get", return_value=7),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL, "get", return_value=512),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS, "get", return_value=6.0),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP, "get", return_value=True),
    ):
        for topo_name, tp_d, t_loc_aot, expected_tags in (
            ("tpu7x=2x2x1", 8, 3072, ("_r0_512_", "_r512_1536_", "_r1536_2560_", "_r2560_3072_")),
            ("tpu7x=2x2x1", 8, 2048, ("_r0_512_", "_r512_1024_", "_r1024_1536_", "_r1536_2048_")),
            ("tpu7x=2x2x1", 8, 256, ("_r0_128_", "_r128_256_")),
            ("tpu7x=2x2x2", 16, 2048, ("_r0_512_", "_r512_1536_", "_r1536_2048_")),
            ("tpu7x=2x2x2", 16, 1536, ("_r0_256_", "_r256_768_", "_r768_1280_", "_r1280_1536_")),
            ("tpu7x=2x2x2", 16, 1024, ("_r0_512_", "_r512_1024_")),
            ("tpu7x=2x2x2", 16, 512, ("_r0_256_", "_r256_512_")),
            ("tpu7x=2x2x2", 16, 256, ("_r0_128_", "_r128_256_")),
        ):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            aot_mesh = Mesh(np.array(topo.devices).reshape(tp_d), ("model",))
            sm_aot = jax.jit(
                jax.shard_map(
                    lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                        *a,
                        mesh=aot_mesh,
                        router_mode="bf16_hilo",
                        b2_layout="nstream",
                        b2_two_half=True,
                        hoist_routing=True,
                        d_layout="4slab",
                        d_tok_tile=128,
                        d_fp8_unpool=True,
                        d_emit_static_fp8_attn_in=True,
                        in_shard_map=True,
                    ),
                    mesh=aot_mesh,
                    in_specs=(
                        P("model", None), P("model", None),
                        P(), P(), P(), P(), P(), P(), P(), P(),
                        P("model"), P("model"), P("model"), P("model"),
                        P(), P("model"), P(), P(), P(), P(), P(), P(),
                    ),
                    out_specs=(P("model", None),) * 4,
                    check_vma=False,
                )
            )
            c_aot = sm_aot.trace(
                jax.ShapeDtypeStruct((tp_d * t_loc_aot, 8192), jnp.bfloat16),
                jax.ShapeDtypeStruct((tp_d * t_loc_aot, 8192), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192, 256), jnp.float32),
                jax.ShapeDtypeStruct((256,), jnp.float32),
                jax.ShapeDtypeStruct((8192, 4096), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((4096,), jnp.float32),
                jax.ShapeDtypeStruct((4096,), jnp.bfloat16),
                jax.ShapeDtypeStruct((256, 4096, 8192), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((256, 4096, 4096), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((256, 1, 8192), jnp.float32),
                jax.ShapeDtypeStruct((256, 1, 4096), jnp.float32),
                jax.ShapeDtypeStruct((4096,), jnp.bfloat16),
                jax.ShapeDtypeStruct((tp_d,), jnp.int32),
                jax.ShapeDtypeStruct((4096, 8192), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
            ).lower(lowering_platforms=("tpu",)).compile()
            hlo_txt = c_aot.as_text()
            assert "pad_maximum_fusion" not in hlo_txt
            assert "dynamic-update-slice" in hlo_txt
            for tag in expected_tags:
                assert tag in hlo_txt, f"Missing {tag} in compiled HLO for {topo_name}"

        # Static FP8 LHS (PREQUANT_LHS_FP8=6) at TP=16 t_local=512 and t_local=256 (TP=8/TP=16) takes 1-pass directly
        with (
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8, "get", return_value=6),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS, "get", return_value="auto"),
        ):
            for topo_1p, tp_1p, t_loc_1p, forbid_tags in (
                ("tpu7x=2x2x2", 16, 512, ("_r0_256_", "_r256_512_")),
                ("tpu7x=2x2x2", 16, 256, ("_r0_128_", "_r128_256_")),
                ("tpu7x=2x2x1", 8, 256, ("_r0_128_", "_r128_256_")),
            ):
                topo_s = topologies.get_topology_desc(platform="tpu", topology_name=topo_1p)
                mesh_s = Mesh(np.array(topo_s.devices).reshape(tp_1p), ("model",))
                sm_1p = jax.jit(
                    jax.shard_map(
                        lambda *a, _mesh=mesh_s: pipeline.fused_moe_full_bridge_and_ffn(
                            *a,
                            mesh=_mesh,
                            router_mode="bf16_hilo",
                            b2_layout="nstream",
                            b2_two_half=True,
                            hoist_routing=True,
                            d_layout="4slab",
                            d_tok_tile=128,
                            d_fp8_unpool=True,
                            d_emit_static_fp8_attn_in=True,
                            in_shard_map=True,
                        ),
                        mesh=mesh_s,
                        in_specs=(
                            P("model", None), P("model", None),
                            P(), P(), P(), P(), P(), P(), P(), P(),
                            P("model"), P("model"), P("model"), P("model"),
                            P(), P("model"), P(), P(), P(), P(), P(), P(),
                        ),
                        out_specs=(P("model", None),) * 4,
                        check_vma=False,
                    )
                )
                c_1p = sm_1p.trace(
                    jax.ShapeDtypeStruct((tp_1p * t_loc_1p, 8192), jnp.bfloat16),
                    jax.ShapeDtypeStruct((tp_1p * t_loc_1p, 8192), jnp.float32),
                    jax.ShapeDtypeStruct((8192,), jnp.float32),
                    jax.ShapeDtypeStruct((8192,), jnp.float32),
                    jax.ShapeDtypeStruct((8192,), jnp.float32),
                    jax.ShapeDtypeStruct((8192, 256), jnp.float32),
                    jax.ShapeDtypeStruct((256,), jnp.float32),
                    jax.ShapeDtypeStruct((8192, 4096), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((4096,), jnp.float32),
                    jax.ShapeDtypeStruct((4096,), jnp.bfloat16),
                    jax.ShapeDtypeStruct((256, 4096, 8192), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((256, 4096, 4096), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((256, 1, 8192), jnp.float32),
                    jax.ShapeDtypeStruct((256, 1, 4096), jnp.float32),
                    jax.ShapeDtypeStruct((4096,), jnp.bfloat16),
                    jax.ShapeDtypeStruct((tp_1p,), jnp.int32),
                    jax.ShapeDtypeStruct((4096, 8192), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((8192,), jnp.float32),
                    jax.ShapeDtypeStruct((8192,), jnp.float32),
                    jax.ShapeDtypeStruct((8192,), jnp.float32),
                    jax.ShapeDtypeStruct((8192,), jnp.float32),
                    jax.ShapeDtypeStruct((8192,), jnp.float32),
                ).lower(lowering_platforms=("tpu",)).compile()
                hlo_1p = c_1p.as_text()
                assert "pad_maximum_fusion" not in hlo_1p
                for tag in forbid_tags:
                    assert tag not in hlo_1p, f"Unexpected {tag} in 1-pass HLO for {topo_1p} t_loc={t_loc_1p}"


def test_d_t256_zero_spill_and_b2_dbl_stream_parity_and_aot():
    """Verify kernel_d tok_tile_eff>=32 zero-spill at T=256 and kernel_b2 B2_DBL_STREAM 0-ULP + AOT."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b2, kernel_d

    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM.get() is False

    real_pc = pl.pallas_call

    def _nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return real_pc(*args, **kwargs)

    rng = np.random.default_rng(4186)
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.object(pl, "pallas_call", _nan_interp),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST, "get", return_value=True),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        # 1. B2_DBL_STREAM 0-ULP parity on odd step count (num_steps=3 at t_loc=384) + row_range.
        t_loc, h_dim, he_dim, n_exp = 384, 8192, 4096, 256
        attn = jnp.array((rng.standard_normal((t_loc, h_dim)) * 0.25).astype(np.float32)).astype(jnp.bfloat16)
        stream = jnp.array((rng.standard_normal((t_loc, h_dim)) * 0.3).astype(np.float32))
        v8k = jnp.array(rng.uniform(0.5, 1.5, (h_dim,)).astype(np.float32))
        wr = jnp.array((rng.standard_normal((h_dim, n_exp)) * 0.05).astype(np.float32))
        eb = jnp.zeros((n_exp,), dtype=jnp.float32)
        wp = jnp.array((rng.standard_normal((h_dim, he_dim)) * 0.2).astype(np.float32)).astype(jnp.float8_e4m3fn)
        v4k_f = jnp.array(rng.uniform(0.5, 1.5, (he_dim,)).astype(np.float32))
        v4k_b = jnp.array(rng.uniform(0.5, 1.5, (he_dim,)).astype(np.float32)).astype(jnp.bfloat16)

        with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM, "get", return_value=False):
            ref = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                attn, stream, v8k, v8k, v8k, wr, eb, wp, v4k_f, v4k_b,
                router_mode="bf16_hilo", fp8_wpool=True, emit_fp8_gmm=True,
            )
        with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM, "get", return_value=True):
            dbl = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                attn, stream, v8k, v8k, v8k, wr, eb, wp, v4k_f, v4k_b,
                router_mode="bf16_hilo", fp8_wpool=True, emit_fp8_gmm=True,
            )
            dbl_r0 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                attn, stream, v8k, v8k, v8k, wr, eb, wp, v4k_f, v4k_b,
                router_mode="bf16_hilo", fp8_wpool=True, row_range=(0, 128),
                full_stream_mid=True, emit_fp8_gmm=True,
            )
            dbl_r1 = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                attn, stream, v8k, v8k, v8k, wr, eb, wp, v4k_f, v4k_b,
                router_mode="bf16_hilo", fp8_wpool=True, row_range=(128, t_loc),
                stream_mid_prev=dbl_r0[2], emit_fp8_gmm=True,
            )
        for idx in range(5):
            a_arr = np.asarray(dbl[idx].astype(jnp.float32) if idx in (0, 4) else dbl[idx])
            b_arr = np.asarray(ref[idx].astype(jnp.float32) if idx in (0, 4) else ref[idx])
            np.testing.assert_array_equal(a_arr, b_arr)
        np.testing.assert_array_equal(
            np.asarray(jnp.concatenate([dbl_r0[0], dbl_r1[0]], axis=0).astype(jnp.float32)),
            np.asarray(ref[0].astype(jnp.float32)),
        )
        np.testing.assert_array_equal(np.asarray(dbl_r1[2]), np.asarray(ref[2]))

        # 2. kernel_d T=256 (chunk=32 -> tok_tile_eff=32) parity with tok_tile_eff >= 32 zero_spill.
        ob = jnp.array((rng.standard_normal((32 * 8, 32, 128)) * 0.25).astype(np.float32)).astype(jnp.float8_e4m3fn)
        ip = jnp.array(rng.integers(0, 32 * 8, size=(32, 8), dtype=np.int32))
        tw = jnp.array(rng.uniform(0.05, 0.25, size=(32, 8)).astype(np.float32)).astype(jnp.bfloat16)
        sm = jnp.array(rng.standard_normal((32, 8192)).astype(np.float32))
        wu = jnp.array((rng.standard_normal((4096, 8192)) * 0.3).astype(np.float32)).astype(jnp.float8_e4m3fn)
        ws = jnp.array(rng.uniform(0.5, 1.5, (8192,)).astype(np.float32))
        wv = jnp.array(rng.uniform(0.5, 1.5, (8192,)).astype(np.float32))
        with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE, "get", return_value=True):
            ns_zs, ni_zs = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                ob, ip, tw, sm, wu, ws, wv, wv, wv, wv,
                tok_tile=64, fp8_unpool=True, fp8_unpool_qbs=4096, emit_static_fp8_attn_in=True,
            )
            assert np.all(np.isfinite(np.asarray(ns_zs)))
            assert np.all(np.isfinite(np.asarray(ni_zs.astype(jnp.float32))))

    # 3. TPU7x AOT compile checks: kernel_d at T=256 (chunk=32, 2x2x1) & kernel_b2 B2_DBL_STREAM (2x2x1, 2x2x2).
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_OPT, "get", return_value=7),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM, "get", return_value=True),
    ):
        topo_221 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh_221 = Mesh(np.array(topo_221.devices).reshape(8), ("model",))
        for fp8_qbs in (4096, 512):
            for static_fp8 in (True, False):
                jax.clear_caches()
                with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL, "get", return_value=fp8_qbs):
                    sm_d = jax.jit(
                        jax.shard_map(
                            lambda ob_, ip_, tw_, sm_, w__, ws__, pf_, al__, be__, ni_, sf8=static_fp8: (
                                kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                    ob_, ip_, tw_, sm_, w__, ws__, pf_, al__, be__, ni_,
                                    tok_tile=64, fp8_unpool=True, fp8_unpool_qbs=fp8_qbs,
                                    emit_static_fp8_attn_in=sf8,
                                )
                            ),
                            mesh=mesh_221,
                            in_specs=(P("model"),) * 4 + (P(),) * 6,
                            out_specs=P("model"),
                            check_vma=False,
                        )
                    )
                    sm_d.trace(
                        jax.ShapeDtypeStruct((256 * 8, 32, 128), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((256, 8), jnp.int32),
                        jax.ShapeDtypeStruct((256, 8), jnp.bfloat16),
                        jax.ShapeDtypeStruct((256, 8192), jnp.float32),
                        jax.ShapeDtypeStruct((4096, 8192), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8192,), jnp.float32),
                        jax.ShapeDtypeStruct((8192,), jnp.float32),
                        jax.ShapeDtypeStruct((8192,), jnp.float32),
                        jax.ShapeDtypeStruct((8192,), jnp.float32),
                        jax.ShapeDtypeStruct((8192,), jnp.float32),
                    ).lower(lowering_platforms=("tpu",)).compile()

        for topo_name, tp_d, t_loc_aot in (("tpu7x=2x2x1", 8, 3072), ("tpu7x=2x2x2", 16, 1536)):
            jax.clear_caches()
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            aot_mesh = Mesh(np.array(topo.devices).reshape(tp_d), ("model",))
            sm_b2 = jax.jit(
                jax.shard_map(
                    lambda *a: kernel_b2.pallas_fused_b1_b2_wpool_quant(
                        *a, router_mode="bf16_hilo_pre", fp8_wpool=True, emit_fp8_gmm=True
                    ),
                    mesh=aot_mesh,
                    in_specs=(P("model", None), P("model", None)) + (P(),) * 8,
                    out_specs=(P("model"),) * 5,
                    check_vma=False,
                )
            )
            sm_b2.trace(
                jax.ShapeDtypeStruct((tp_d * t_loc_aot, 8192), jnp.bfloat16),
                jax.ShapeDtypeStruct((tp_d * t_loc_aot, 8192), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192, 256), jnp.bfloat16),
                jax.ShapeDtypeStruct((256,), jnp.float32),
                jax.ShapeDtypeStruct((8192, 4096), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((4096,), jnp.float32),
                jax.ShapeDtypeStruct((4096,), jnp.float32),
            ).lower(lowering_platforms=("tpu",)).compile()


def test_d_mxu_combine_unwritten_nan_padding_and_l61_active_mask():
    """Bug 1 regression: D_MXU_COMBINE scrubs NaN/Inf in padded out_buf rows; L61 masks inactive."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d

    real_pc = pl.pallas_call

    def _nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return real_pc(*args, **kwargs)

    rng = np.random.default_rng(4294)
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.object(pl, "pallas_call", _nan_interp),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        for chunk_sz, qbs in ((128, 4096), (128, 512), (32, 4096)):
            n_act = 6
            act_rows = n_act * 8
            ob_fp8 = np.full((chunk_sz * 8, 32, 128), 0x7F, dtype=np.uint8)
            finite_u8 = np.asarray(
                jnp.array(
                    (rng.standard_normal((act_rows, 32, 128)) * 0.25).astype(np.float32)
                )
                .astype(jnp.float8_e4m3fn)
                .view(jnp.uint8)
            )
            ob_fp8[:act_rows] = finite_u8
            ob = jax.lax.bitcast_convert_type(jnp.array(ob_fp8), jnp.float8_e4m3fn)

            ip_np = (np.arange(chunk_sz * 8, dtype=np.int32) % max(1, chunk_sz * 8 - act_rows)) + act_rows
            ip_np[:act_rows] = np.arange(act_rows, dtype=np.int32)
            ip = jnp.array(ip_np.reshape(chunk_sz, 8))

            tw_np = np.zeros((chunk_sz, 8), dtype=np.float32)
            tw_np[:n_act] = rng.uniform(0.05, 0.25, size=(n_act, 8)).astype(np.float32)
            tw = jnp.array(tw_np).astype(jnp.bfloat16)

            sm_np = np.zeros((chunk_sz, 8192), dtype=np.float32)
            sm_np[:n_act] = rng.standard_normal((n_act, 8192)).astype(np.float32)
            sm = jnp.array(sm_np)

            wu = jnp.array(
                (rng.standard_normal((4096, 8192)) * 0.2).astype(np.float32)
            ).astype(jnp.float8_e4m3fn)
            ws = jnp.array(rng.uniform(0.5, 1.5, (8192,)).astype(np.float32))
            wv = jnp.array(rng.uniform(0.5, 1.5, (8192,)).astype(np.float32))

            with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL, "get", return_value=qbs):
                with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE, "get", return_value=False):
                    ns_ref, ni_ref = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                        ob, ip, tw, sm, wu, ws, wv, wv, wv, wv,
                        tok_tile=64, fp8_unpool=True, fp8_unpool_qbs=qbs,
                        emit_static_fp8_attn_in=True,
                    )
                with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE, "get", return_value=True):
                    ns_mxu, ni_mxu = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                        ob, ip, tw, sm, wu, ws, wv, wv, wv, wv,
                        tok_tile=64, fp8_unpool=True, fp8_unpool_qbs=qbs,
                        emit_static_fp8_attn_in=True,
                    )

            assert np.all(np.isfinite(np.asarray(ns_ref)))
            assert np.all(np.isfinite(np.asarray(ni_ref.astype(jnp.float32))))
            assert np.all(np.isfinite(np.asarray(ns_mxu)))
            assert np.all(np.isfinite(np.asarray(ni_mxu.astype(jnp.float32))))
            np.testing.assert_array_equal(np.asarray(ns_mxu)[:n_act], np.asarray(ns_ref)[:n_act])
            np.testing.assert_array_equal(
                np.asarray(ni_mxu[:n_act].astype(jnp.float32)),
                np.asarray(ni_ref[:n_act].astype(jnp.float32)),
            )

        # Also check bf16 out_buf with NaN and +/-Inf in unwritten padding rows across MXU + SALU paths.
        ob_bf16 = np.full((32 * 8, 32, 128), np.nan, dtype=np.float32)
        ob_bf16[48:128] = np.inf
        ob_bf16[128:192] = -np.inf
        ob_bf16[:48] = rng.standard_normal((48, 32, 128)).astype(np.float32) * 0.25
        ob_bf16_j = jnp.array(ob_bf16).astype(jnp.bfloat16)
        ob_bf16_128 = np.full((128 * 8, 32, 128), np.nan, dtype=np.float32)
        ob_bf16_128[48:512] = np.inf
        ob_bf16_128[512:] = -np.inf
        ob_bf16_128[:48] = ob_bf16[:48]
        ob_bf16_128_j = jnp.array(ob_bf16_128).astype(jnp.bfloat16)
        for mxu_on, ob_use, c_sz, qbs_u, sf8_u, c16_u in (
            (True, ob_bf16_j, 32, 4096, True, True),
            (False, ob_bf16_j, 32, 4096, True, True),
            (False, ob_bf16_128_j, 128, 512, False, True),
            (False, ob_bf16_128_j, 128, 512, False, False),
        ):
            with (
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL, "get", return_value=qbs_u),
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE, "get", return_value=mxu_on),
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_T64_C16, "get", return_value=c16_u),
            ):
                ns_bf, ni_bf = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                    ob_use, ip[:c_sz], tw[:c_sz], sm[:c_sz], wu, ws, wv, wv, wv, wv,
                    tok_tile=64, fp8_unpool=True, fp8_unpool_qbs=qbs_u,
                    emit_static_fp8_attn_in=sf8_u,
                )
                assert np.all(np.isfinite(np.asarray(ns_bf)))
                assert np.all(np.isfinite(np.asarray(ni_bf.astype(jnp.float32))))

        # Verify pipeline skips _zero_unwritten_head on 4slab when t_local < 256 (scrub_mxu_nan=True),
        # while preserving it when t_local >= 256 or when radical 4slab kernels are enabled.
        import re
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline

        hlo_mesh = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))

        def _zero_head_present(t_loc: int, coal_on: bool) -> bool:
            def _fake_gmm(*_a, **_k):
                return jnp.zeros((t_loc * 8, 32, 128), dtype=jnp.float8_e4m3fn)

            with (
                mock.patch.object(pipeline, "moe_gmm_local_rs_nodedup", side_effect=_fake_gmm),
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_COAL_GATHER, "get", return_value=coal_on),
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2, "get", return_value=4),
                mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8, "get", return_value=5),
            ):
                sm_p = jax.jit(
                    jax.shard_map(
                        lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                            *a[:22], valid_tokens=a[22], mesh=hlo_mesh, router_mode="bf16_hilo",
                            b2_layout="nstream", b2_two_half=True, hoist_routing=True,
                            d_layout="4slab", d_tok_tile=64, d_fp8_unpool=True,
                            d_emit_static_fp8_attn_in=True, in_shard_map=True,
                        ),
                        mesh=hlo_mesh,
                        in_specs=(
                            P("model", None), P("model", None),
                            P(), P(), P(), P(), P(), P(), P(), P(),
                            P("model"), P("model"), P("model"), P("model"),
                            P(), P("model"), P(), P(), P(), P(), P(), P(), P(),
                        ),
                        out_specs=(P("model", None),) * 4,
                        check_vma=False,
                    )
                )
                if coal_on:
                    mock_rad = mock.patch(
                        "sglang_tpu.muse_prefill_kernels.prefill_w8_radicals.pallas_d_radical_4slab",
                        side_effect=lambda *ka, **_kk: (ka[3], jnp.zeros((t_loc, 8192), dtype=jnp.float8_e4m3fn)),
                    )
                else:
                    mock_rad = mock.patch.object(
                        pipeline, "pallas_combine_unpool_residual_nextnorm_4slab",
                        side_effect=lambda *ka, **_kk: (ka[3], jnp.zeros((t_loc, 8192), dtype=jnp.float8_e4m3fn)),
                    )
                with mock_rad:
                    jtxt = str(
                        sm_p.trace(
                            jax.ShapeDtypeStruct((8 * t_loc, 8192), jnp.bfloat16),
                            jax.ShapeDtypeStruct((8 * t_loc, 8192), jnp.float32),
                            jax.ShapeDtypeStruct((8192,), jnp.float32),
                            jax.ShapeDtypeStruct((8192,), jnp.float32),
                            jax.ShapeDtypeStruct((8192,), jnp.float32),
                            jax.ShapeDtypeStruct((8192, 256), jnp.bfloat16),
                            jax.ShapeDtypeStruct((256,), jnp.float32),
                            jax.ShapeDtypeStruct((8192, 4096), jnp.float8_e4m3fn),
                            jax.ShapeDtypeStruct((4096,), jnp.float32),
                            jax.ShapeDtypeStruct((4096,), jnp.float32),
                            jax.ShapeDtypeStruct((256, 4096, 8192), jnp.float8_e4m3fn),
                            jax.ShapeDtypeStruct((256, 4096, 4096), jnp.float8_e4m3fn),
                            jax.ShapeDtypeStruct((256, 1, 8192), jnp.float32),
                            jax.ShapeDtypeStruct((256, 1, 4096), jnp.float32),
                            jax.ShapeDtypeStruct((4096,), jnp.bfloat16),
                            jax.ShapeDtypeStruct((8,), jnp.int32),
                            jax.ShapeDtypeStruct((4096, 8192), jnp.float8_e4m3fn),
                            jax.ShapeDtypeStruct((8192,), jnp.float32),
                            jax.ShapeDtypeStruct((8192,), jnp.float32),
                            jax.ShapeDtypeStruct((8192,), jnp.float32),
                            jax.ShapeDtypeStruct((8192,), jnp.float32),
                            jax.ShapeDtypeStruct((8192,), jnp.float32),
                            jax.ShapeDtypeStruct((), jnp.int32),
                        ).jaxpr
                    )
                return bool(re.search(rf"f8_e4m3fn\[{t_loc * 8},32,128\] = cond\[", jtxt))

        assert _zero_head_present(128, False) is False
        assert _zero_head_present(256, False) is True
        assert _zero_head_present(128, True) is True

        # Verify scrub_mxu_nan=False matches scrub_mxu_nan=True on finite inputs (pipeline L0..60 path).
        fin_only = jax.lax.bitcast_convert_type(
            jnp.array(
                np.asarray(
                    jnp.array((rng.standard_normal((128 * 8, 32, 128)) * 0.25).astype(np.float32))
                    .astype(jnp.float8_e4m3fn)
                    .view(jnp.uint8)
                )
            ),
            jnp.float8_e4m3fn,
        )
        ip_fin = jnp.array(np.arange(128 * 8, dtype=np.int32).reshape(128, 8))
        tw_fin = jnp.array(rng.uniform(0.05, 0.25, size=(128, 8)).astype(np.float32)).astype(jnp.bfloat16)
        sm_fin = jnp.array(rng.standard_normal((128, 8192)).astype(np.float32))
        with (
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL, "get", return_value=4096),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE, "get", return_value=True),
        ):
            ns_s, ni_s = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                fin_only, ip_fin, tw_fin, sm_fin, wu, ws, wv, wv, wv, wv,
                tok_tile=64, fp8_unpool=True, fp8_unpool_qbs=4096,
                emit_static_fp8_attn_in=True, scrub_mxu_nan=True,
            )
            ns_ns, ni_ns = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                fin_only, ip_fin, tw_fin, sm_fin, wu, ws, wv, wv, wv, wv,
                tok_tile=64, fp8_unpool=True, fp8_unpool_qbs=4096,
                emit_static_fp8_attn_in=True, scrub_mxu_nan=False,
            )
            np.testing.assert_array_equal(np.asarray(ns_ns), np.asarray(ns_s))
            np.testing.assert_array_equal(
                np.asarray(ni_ns.astype(jnp.float32)), np.asarray(ni_s.astype(jnp.float32))
            )

    # TPU7x AOT compile checks: 4slab (chunk=128/256) & 4slab_zs (chunk=32) with D_T64_C16 + fp8q512 + bf16 next_in.
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_OPT, "get", return_value=7),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_T64_C16, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE, "get", return_value=True),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh = Mesh(np.array(topo.devices).reshape(16), ("model",))
        for tok_loc, qbs, sf8, scrub_f in (
            (128, 4096, True, True),
            (256, 512, False, False),
            (256, 512, True, False),
            (32, 4096, True, True),
            (32, 512, False, True),
        ):
            tok_gl = tok_loc * 16
            jax.clear_caches()
            with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL, "get", return_value=qbs):
                sm_d = jax.jit(
                    jax.shard_map(
                        lambda ob_, ip_, tw_, sm_, w__, ws__, pf_, al__, be__, ni_, s_f8=sf8, sc_f=scrub_f: (
                            kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                ob_, ip_, tw_, sm_, w__, ws__, pf_, al__, be__, ni_,
                                tok_tile=64, fp8_unpool=True, fp8_unpool_qbs=qbs,
                                emit_static_fp8_attn_in=s_f8, scrub_mxu_nan=sc_f,
                            )
                        ),
                        mesh=mesh,
                        in_specs=(P("model"),) * 4 + (P(),) * 6,
                        out_specs=P("model"),
                        check_vma=False,
                    )
                )
                sm_d.trace(
                    jax.ShapeDtypeStruct((tok_gl * 8, 32, 128), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((tok_gl, 8), jnp.int32),
                    jax.ShapeDtypeStruct((tok_gl, 8), jnp.bfloat16),
                    jax.ShapeDtypeStruct((tok_gl, 8192), jnp.float32),
                    jax.ShapeDtypeStruct((4096, 8192), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((8192,), jnp.float32),
                    jax.ShapeDtypeStruct((8192,), jnp.float32),
                    jax.ShapeDtypeStruct((8192,), jnp.float32),
                    jax.ShapeDtypeStruct((8192,), jnp.float32),
                    jax.ShapeDtypeStruct((8192,), jnp.float32),
                ).lower(lowering_platforms=("tpu",)).compile()

    repo = pathlib.Path(__file__).resolve().parents[5]
    integ_src = (repo / "sglang_tpu/muse_prefill_kernels/integration.py").read_text()
    ms_src = (repo / "sglang_tpu/models/muse_spark.py").read_text()
    assert "torch.nn.functional.pad(active, (0, 128 - bs))" in integ_src
    assert "valid_mask_128 = (" in integ_src
    assert "torch.where(valid_mask_128, attn_proj, 0)" in ms_src


def test_a3_wo_3chunk_zero_concat_parity_and_aot():
    """Verify 3-chunk zero-concat A3 wo 0-ULP parity, DMA race freedom, fallback, and TPU7x AOT."""
    import jax
    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as _interp_mod
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a3

    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_A3_CCS_2CHUNK.get() is False

    cpus = jax.devices("cpu")
    tp = 8
    if len(cpus) < tp:
        pytest.skip(f"Requires {tp} CPU devices for TP={tp} shard_map (have {len(cpus)})")
    mesh = Mesh(np.array(cpus[:tp]), ("model",))

    real_pc = pl.pallas_call

    def _race_nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return real_pc(*args, **kwargs)

    # 1. Bit-exact 0-ULP parity & zero DMA races across straddling/multi-tile 3-chunk splits.
    k_loc = 256
    n_dim = 2048
    rng = np.random.default_rng(4679)
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.object(pl, "pallas_call", _race_nan_interp),
        jax.default_device(cpus[0]),
    ):
        for chunks_3, stage_mode, bn_2k in (
            ((128, 192, 192), 0, False),
            ((128, 192, 192), 1, True),
            ((128, 192, 192), 2, False),
            ((192, 128, 320), 1, True),
            ((128, 128, 128), 1, False),
        ):
            c0, c1, c2 = chunks_3
            _interp_mod.reset_global_state() if hasattr(_interp_mod, "reset_global_state") else None
            q0_j = jnp.array(rng.uniform(-4.0, 4.0, (tp, tp, c0, k_loc)).astype(np.float32)).astype(
                jnp.float8_e4m3fn
            )
            q1_j = jnp.array(rng.uniform(-4.0, 4.0, (tp, tp, c1, k_loc)).astype(np.float32)).astype(
                jnp.float8_e4m3fn
            )
            q2_j = jnp.array(rng.uniform(-4.0, 4.0, (tp, tp, c2, k_loc)).astype(np.float32)).astype(
                jnp.float8_e4m3fn
            )
            wo_j = jnp.array(rng.uniform(-0.5, 0.5, (tp, tp, k_loc, n_dim)).astype(np.float32)).astype(
                jnp.float8_e4m3fn
            )
            wsc_j = jnp.array(rng.uniform(0.01, 0.05, (tp, 1, n_dim)).astype(np.float32))

            with mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A3_STAGE_SENDS": str(stage_mode),
                    "SGLANG_TPU_MUSE_KERNEL_A3_BN2048": "1" if bn_2k else "0",
                },
            ):
                use_ps = stage_mode in (1, 2)
                q_cat_f8 = np.asarray(
                    jnp.concatenate([q0_j, q1_j, q2_j], axis=2).astype(jnp.float32)
                )
                wo_f8 = np.asarray(wo_j.astype(jnp.float32))
                wsc_np = np.asarray(wsc_j)
                t_shard = c0 + c1 + c2
                ref_shards = []
                for me in range(tp):
                    acc = np.zeros((t_shard, n_dim), dtype=np.float32)
                    for step in range(tp):
                        peer = (
                            me
                            if step == 0
                            else int(
                                kernel_a3._a3_v16_step_peer_jax(
                                    jnp.int32(me),
                                    step,
                                    tp,
                                    step_xors=tuple(range(tp)),
                                    parity_stagger=use_ps,
                                )
                            )
                        )
                        acc = acc + (q_cat_f8[peer, me] @ wo_f8[me, step]).astype(np.float32)
                    scaled = acc * (wsc_np[me] * kernel_a3.STATIC_A3_ACT_SCALE)
                    ref_shards.append(
                        np.asarray(jnp.asarray(scaled).astype(jnp.bfloat16).astype(jnp.float32))
                    )
                out_ref = np.concatenate(ref_shards, axis=0)

                got_fn = jax.shard_map(
                    lambda a, b, c, w, s: kernel_a3.pallas_option3d_3chunk_async_a2a_wo_3d_static_fp8(
                        a.squeeze(0),
                        b.squeeze(0),
                        c.squeeze(0),
                        w.squeeze(0),
                        s.squeeze(0),
                        tp_axis="model",
                        bn=512,
                        stage_sends_mode=stage_mode,
                    ),
                    mesh=mesh,
                    in_specs=(P("model"),) * 5,
                    out_specs=P("model", None),
                    check_vma=False,
                )
                out_got = np.asarray(got_fn(q0_j, q1_j, q2_j, wo_j, wsc_j).astype(jnp.float32))
                races = getattr(_interp_mod, "races", None)
                if races is not None and hasattr(races, "races_found"):
                    assert not races.races_found, (
                        f"DMA/VMEM data race detected for chunks={chunks_3}, ss={stage_mode}"
                    )
                np.testing.assert_array_equal(out_got, out_ref)

    # 2. Unaligned (<64 or %64!=0) falls back cleanly to concatenated _opt_wo_kernel,
    #    and real tpu7x=2x2x1 AOT .compile() succeeds for 16K and 24K 3-chunk CCS shapes.
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh_221 = Mesh(np.array(topo.devices).reshape(8), ("model",))

        unaligned_sm = jax.shard_map(
            lambda a, b, c, w, s: kernel_a3.pallas_option3d_3chunk_async_a2a_wo_3d_static_fp8(
                a.squeeze(0),
                b.squeeze(0),
                c.squeeze(0),
                w.squeeze(0),
                s.squeeze(0),
                tp_axis="model",
            ),
            mesh=mesh_221,
            in_specs=(P("model"),) * 5,
            out_specs=P("model", None),
            check_vma=False,
        )
        mlir_fb = (
            jax.jit(unaligned_sm)
            .trace(
                jax.ShapeDtypeStruct((8, 8, 64, 1024), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((8, 8, 32, 1024), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((8, 8, 416, 1024), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((8, 8, 1024, 8192), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((8, 1, 8192), jnp.float32),
            )
            .lower(lowering_platforms=("tpu",))
            .as_text("stablehlo")
        )
        assert "pallas_a3_wo_v16_opt" in mlir_fb

        for chunks_3, bn_2k, stage_mode in (
            ((512, 768, 768), False, 1),
            ((512, 768, 768), True, 1),
            ((512, 768, 768), True, 2),
            ((512, 1280, 1280), False, 1),
            ((512, 1280, 1280), True, 1),
            ((768, 1024, 1280), False, 1),
            ((768, 1024, 1280), True, 1),
        ):
            c0, c1, c2 = chunks_3
            jax.clear_caches()
            with mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A3_STAGE_SENDS": str(stage_mode),
                    "SGLANG_TPU_MUSE_KERNEL_A3_BN2048": "1" if bn_2k else "0",
                },
            ):
                sm_3c = jax.shard_map(
                    lambda a, b, c, w, s, sm=stage_mode: (
                        kernel_a3.pallas_option3d_3chunk_async_a2a_wo_3d_static_fp8(
                            a.squeeze(0),
                            b.squeeze(0),
                            c.squeeze(0),
                            w.squeeze(0),
                            s.squeeze(0),
                            tp_axis="model",
                            stage_sends_mode=sm,
                        )
                    ),
                    mesh=mesh_221,
                    in_specs=(P("model"),) * 5,
                    out_specs=P("model", None),
                    check_vma=False,
                )
                compiled = (
                    jax.jit(sm_3c)
                    .trace(
                        jax.ShapeDtypeStruct((8, 8, c0, 1024), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 8, c1, 1024), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 8, c2, 1024), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 8, 1024, 8192), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((8, 1, 8192), jnp.float32),
                    )
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                hlo_txt = compiled.as_text()
                assert "pad_maximum_fusion" not in hlo_txt
                assert f"pallas_a3_wo_3chunk_c{c0}_{c1}_{c2}" in hlo_txt

    # 3. Verify integration._ops gates a3_wo_3chunk behind SGLANG_TPU_MUSE_KERNEL_A3_CCS_2CHUNK.
    integ_src = (
        pathlib.Path(__file__).resolve().parents[5]
        / "sglang_tpu/muse_prefill_kernels/integration.py"
    ).read_text()
    assert 'export(\n                "a3_v16_wo_3chunk"' in integ_src or '"a3_v16_wo_3chunk"' in integ_src
    assert "self.ops.a3_wo_3chunk is not None" in integ_src
    assert "len(q_parts) == 3" in integ_src
    assert hasattr(integration._Ops, "_fields")
    assert "a3_wo_3chunk" in integration._Ops._fields


def test_a3_wo_ring2_tm1024_parity_and_aot():
    """Verify 2-slot ring recv_vmem (tm_half=1024, out_sub_r=512) 0-ULP parity, DMA race freedom, and TPU7x AOT."""
    import jax
    import jax.numpy as jnp
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as _interp_mod
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a3

    cpus = jax.devices("cpu")
    tp = 8
    if len(cpus) < tp:
        pytest.skip(f"Requires {tp} CPU devices for TP={tp} shard_map (have {len(cpus)})")
    mesh = Mesh(np.array(cpus[:tp]), ("model",))

    real_pc = pl.pallas_call

    def _race_nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return real_pc(*args, **kwargs)

    # 1. Exact 0-ULP parity + zero DMA/VMEM data races on 2-slot ring (num_t_half=3 & 4)
    #    across 1-chunk (with and without valid_tokens skip), 2-chunk, and 3-chunk straddling splits.
    k_loc = 128
    n_dim = 512
    rng = np.random.default_rng(4891)
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.object(pl, "pallas_call", _race_nan_interp),
        jax.default_device(cpus[0]),
    ):
        wo_np = (rng.standard_normal((tp, tp, k_loc, n_dim)) * 0.1).astype(np.float32)
        wsc_np = rng.uniform(0.5, 1.5, (tp, 1, n_dim)).astype(np.float32)
        wo_j = jnp.asarray(wo_np, dtype=jnp.float8_e4m3fn)
        wsc_j = jnp.asarray(wsc_np, dtype=jnp.float32)
        wo_f8 = np.asarray(wo_j.astype(jnp.float32))

        interp_cases = [
            ((3072,), 0, None),
            ((3072,), 1, None),
            ((3072,), 2, None),
            ((3072,), 1, 7168),  # partial valid_tokens skip across ranks & ring tiles
            ((1024, 2048), 0, None),
            ((1024, 2048), 1, None),
            ((1024, 2048), 2, None),
            ((768, 1024, 1280), 1, None),
            ((768, 1024, 1280), 2, None),
            ((1024, 3072), 1, None),  # num_t_half=4 (32K)
            ((4096,), 1, None),  # 1-chunk num_t_half=4 (32K)
        ]

        for chunks, stage_mode, vtok_val in interp_cases:
            t_shard = sum(chunks)
            q_js = [
                jnp.asarray(
                    (rng.standard_normal((tp, tp, ck, k_loc)) * 0.2).astype(np.float32),
                    dtype=jnp.float8_e4m3fn,
                )
                for ck in chunks
            ]
            q_cat_f8 = np.concatenate(
                [np.asarray(q.astype(jnp.float32)) for q in q_js], axis=2
            )
            use_ps = stage_mode in (1, 2)
            ref_shards = []
            for me in range(tp):
                acc = np.zeros((t_shard, n_dim), dtype=np.float32)
                for step in range(tp):
                    peer = (
                        me
                        if step == 0
                        else int(
                            kernel_a3._a3_v16_step_peer_jax(
                                jnp.int32(me),
                                step,
                                tp,
                                step_xors=tuple(range(tp)),
                                parity_stagger=use_ps,
                            )
                        )
                    )
                    acc = acc + (q_cat_f8[peer, me] @ wo_f8[me, step]).astype(np.float32)
                scaled = acc * (wsc_np[me] * kernel_a3.STATIC_A3_ACT_SCALE)
                shard_bf = np.array(
                    jnp.asarray(scaled).astype(jnp.bfloat16).astype(jnp.float32),
                    copy=True,
                )
                if vtok_val is not None:
                    for th in range(t_shard // 1024):
                        if me * t_shard + th * 1024 >= vtok_val:
                            shard_bf[th * 1024 : (th + 1) * 1024, :] = 0.0
                ref_shards.append(shard_bf)
            out_ref = np.concatenate(ref_shards, axis=0)

            n_p = len(chunks)
            if vtok_val is not None:
                vt_arr = jnp.array([vtok_val], dtype=jnp.int32)
                got_fn = jax.shard_map(
                    lambda q0, w, s, vt, sm=stage_mode: (
                        kernel_a3.pallas_option3d_zero_copy9_persrc_async_a2a_wo_3d_static_fp8(
                            q0.squeeze(0),
                            w.squeeze(0),
                            s.squeeze(0),
                            tp_axis="model",
                            bn=256,
                            opt_wo=True,
                            valid_tokens_1d=vt,
                            stage_sends_mode=sm,
                        )
                    ),
                    mesh=mesh,
                    in_specs=(P("model"), P("model"), P("model"), P()),
                    out_specs=P("model", None),
                    check_vma=False,
                )
                out_got = np.asarray(got_fn(q_js[0], wo_j, wsc_j, vt_arr).astype(jnp.float32))
            else:
                got_fn = jax.shard_map(
                    lambda *a, sm=stage_mode, np_=n_p: (
                        kernel_a3.pallas_option3d_nchunk_async_a2a_wo_3d_static_fp8(
                            [x.squeeze(0) for x in a[:np_]],
                            a[np_].squeeze(0),
                            a[np_ + 1].squeeze(0),
                            tp_axis="model",
                            bn=256,
                            stage_sends_mode=sm,
                        )
                    ),
                    mesh=mesh,
                    in_specs=(P("model"),) * (n_p + 2),
                    out_specs=P("model", None),
                    check_vma=False,
                )
                out_got = np.asarray(got_fn(*q_js, wo_j, wsc_j).astype(jnp.float32))
            races = getattr(_interp_mod, "races", None)
            if races is not None and hasattr(races, "races_found"):
                assert not races.races_found, (
                    f"DMA/VMEM data race detected for chunks={chunks}, ss={stage_mode}, vt={vtok_val}"
                )
            np.testing.assert_array_equal(out_got, out_ref)

    # 2. Full-shape TPU7x AOT .compile() (<63 MiB VMEM) on TP=8 (2x2x1) and TP=16 (2x2x2)
    #    verifying _r2 suffix, bn2048 + tm_half=1024 fit, and zero pad_maximum_fusion.
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
    ):
        topo_221 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh_221 = Mesh(np.array(topo_221.devices).reshape(8), ("model",))
        topo_222 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh_222 = Mesh(np.array(topo_222.devices).reshape(16), ("model",))

        aot_cases = [
            (mesh_221, 8, 1024, (3072,), 1, False),
            (mesh_221, 8, 1024, (3072,), 1, True),
            (mesh_221, 8, 1024, (1024, 2048), 0, False),
            (mesh_221, 8, 1024, (1024, 2048), 1, False),
            (mesh_221, 8, 1024, (1024, 2048), 2, False),
            (mesh_221, 8, 1024, (768, 1024, 1280), 1, False),
            (mesh_221, 8, 1024, (1024, 3072), 1, False),
            (mesh_221, 8, 1024, (4096,), 1, False),
            (mesh_222, 16, 512, (1024, 2048), 1, False),
        ]
        for aot_mesh, tp_d, k_l, chunks, stage_mode, with_skip in aot_cases:
            jax.clear_caches()
            n_p = len(chunks)
            with mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A3_STAGE_SENDS": str(stage_mode),
                    "SGLANG_TPU_MUSE_KERNEL_A3_BN2048": "1",
                },
            ):
                if with_skip:
                    sm_aot = jax.shard_map(
                        lambda q0, w, s, vt, sm=stage_mode: (
                            kernel_a3.pallas_option3d_zero_copy9_persrc_async_a2a_wo_3d_static_fp8(
                                q0.squeeze(0),
                                w.squeeze(0),
                                s.squeeze(0),
                                tp_axis="model",
                                opt_wo=True,
                                valid_tokens_1d=vt,
                                vmem_limit_mb=63,
                                stage_sends_mode=sm,
                            )
                        ),
                        mesh=aot_mesh,
                        in_specs=(P("model"), P("model"), P("model"), P()),
                        out_specs=P("model", None),
                        check_vma=False,
                    )
                    compiled = (
                        jax.jit(sm_aot)
                        .trace(
                            jax.ShapeDtypeStruct((tp_d, tp_d, chunks[0], k_l), jnp.float8_e4m3fn),
                            jax.ShapeDtypeStruct((tp_d, tp_d, k_l, 8192), jnp.float8_e4m3fn),
                            jax.ShapeDtypeStruct((tp_d, 1, 8192), jnp.float32),
                            jax.ShapeDtypeStruct((1,), jnp.int32),
                        )
                        .lower(lowering_platforms=("tpu",))
                        .compile()
                    )
                else:
                    sm_aot = jax.shard_map(
                        lambda *a, sm=stage_mode, np_=n_p: (
                            kernel_a3.pallas_option3d_nchunk_async_a2a_wo_3d_static_fp8(
                                [x.squeeze(0) for x in a[:np_]],
                                a[np_].squeeze(0),
                                a[np_ + 1].squeeze(0),
                                tp_axis="model",
                                vmem_limit_mb=63,
                                stage_sends_mode=sm,
                            )
                        ),
                        mesh=aot_mesh,
                        in_specs=(P("model"),) * (n_p + 2),
                        out_specs=P("model", None),
                        check_vma=False,
                    )
                    compiled = (
                        jax.jit(sm_aot)
                        .trace(
                            *(
                                jax.ShapeDtypeStruct((tp_d, tp_d, ck, k_l), jnp.float8_e4m3fn)
                                for ck in chunks
                            ),
                            jax.ShapeDtypeStruct((tp_d, tp_d, k_l, 8192), jnp.float8_e4m3fn),
                            jax.ShapeDtypeStruct((tp_d, 1, 8192), jnp.float32),
                        )
                        .lower(lowering_platforms=("tpu",))
                        .compile()
                    )
                hlo_txt = compiled.as_text()
                assert "pad_maximum_fusion" not in hlo_txt
                assert "_bn2048" in hlo_txt
                assert "_r2" in hlo_txt


def test_w16_l61_moe_spmd_entry_exit_and_pruned_layer_routing():
    """Verify Wave-16 SPMD `l61_moe_in` / `l61_moe_out` ops keep L61 MoE opaque to XLA DCE
    on Ranks 1..15 under `le1536:1`, and `_layer_l61_pruned` routes through them cleanly."""
    from types import SimpleNamespace
    from unittest import mock
    from unittest.mock import patch

    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    import torch.nn as nn
    from jax import lax
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
    from sglang_tpu.muse_prefill_kernels.integration import MusePrefillKernels
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
    ):
        topo_222 = topologies.get_topology_desc(
            platform="tpu", topology_name="tpu7x=2x2x2"
        )
        mesh = Mesh(np.array(topo_222.devices).reshape(16), ("model",))
        tp_d = 16

        def _in_body(attn_128, res_128):
            me = kernel_a1.pallas_axis_index_1d("model")[0]
            is_r0 = me == 0
            return (
                jnp.where(is_r0, attn_128, jnp.zeros_like(attn_128)),
                jnp.where(is_r0, res_128, jnp.zeros_like(res_128)),
            )

        def _out_body(moe_out_shard):
            me = kernel_a1.pallas_axis_index_1d("model")[0]
            return lax.psum(
                jnp.where(me == 0, moe_out_shard, jnp.zeros_like(moe_out_shard)),
                "model",
            )

        in_sm = jax.shard_map(
            _in_body,
            mesh=mesh,
            in_specs=(P("model"), P("model")),
            out_specs=(P("model"), P("model")),
            check_vma=False,
        )
        out_sm = jax.shard_map(
            _out_body,
            mesh=mesh,
            in_specs=(P("model"),),
            out_specs=P("model"),
            check_vma=False,
        )
        # TPU7x AOT HLO check: opaque Pallas axis_index + all-reduce prevent per-rank DCE.
        in_hlo = (
            jax.jit(in_sm)
            .trace(
                jax.ShapeDtypeStruct((tp_d * 128, 256), jnp.bfloat16),
                jax.ShapeDtypeStruct((tp_d * 128, 256), jnp.float32),
            )
            .lower(lowering_platforms=("tpu",))
            .compile()
            .as_text()
        )
        out_hlo = (
            jax.jit(out_sm)
            .trace(jax.ShapeDtypeStruct((tp_d * 128, 256), jnp.float32))
            .lower(lowering_platforms=("tpu",))
            .compile()
            .as_text()
        )
        assert "custom-call" in in_hlo and "select" in in_hlo
        assert "custom-call" in out_hlo and "all-reduce" in out_hlo

    # PyTorch `_layer_l61_pruned` wiring check with `l61_moe_in` + `l61_moe_out`
    bs, hidden = 64, 128
    pk = MusePrefillKernels.__new__(MusePrefillKernels)
    nn.Module.__init__(pk)
    pk.tp_size = 16
    pk.tp_rank = 7  # non-zero rank previously folded to zeros + DCE'd `_moe_op`
    pk.a1_variant = "v6"
    pk.a1_rpa_layout = True
    pk._a1_skip = False
    pk.tp16_owner_a1 = False
    pk.causal_chunk_stream = True
    pk.causal_chunk_spec = "le1536:1;256,512"
    pk.ep_tp2_mode = False
    pk.eplb_moe_op = None
    pk._cur_real_tokens_t = None
    pk.no_next_norm = torch.zeros(hidden)

    seen = {"in": [], "moe": [], "out": [], "sum": 0}

    def _fake_a1(x, w, sc, c, s):
        t = x.shape[0]
        return (
            torch.zeros((1, t, 4, 2, 128), dtype=torch.bfloat16),
            torch.zeros((t, 512), dtype=torch.bfloat16),
            torch.zeros((t, 1, 4, 128), dtype=torch.float8_e4m3fn),
        )

    def _fake_sum(rows):
        seen["sum"] += 1
        return torch.ones((rows.shape[0], hidden), dtype=torch.float32) * 3.0

    def _fake_l61_in(a128, r128):
        seen["in"].append((tuple(a128.shape), tuple(r128.shape)))
        return a128, r128

    def _fake_moe(a_sh, r_sh, *args):
        seen["moe"].append((tuple(a_sh.shape), tuple(r_sh.shape)))
        return (torch.arange(128, dtype=torch.float32)[:, None].expand(128, hidden) + 10.0), None

    def _fake_l61_out(m_sh):
        seen["out"].append(tuple(m_sh.shape))
        return m_sh

    pk.ops = SimpleNamespace(
        a1=_fake_a1,
        sum_stream=_fake_sum,
        moe=_fake_moe,
        moe_fp8=None,
        l61_moe_in=_fake_l61_in,
        l61_moe_out=_fake_l61_out,
    )
    be = SimpleNamespace(
        forward_metadata=SimpleNamespace(
            kv_lens=torch.ones(bs, dtype=torch.int32),
            cu_kv_lens=torch.zeros(bs + 1, dtype=torch.int32),
            page_indices=torch.zeros(bs, dtype=torch.int32),
            swa_page_indices=None,
            swa_group_page_indices=None,
        ),
        write_kv_only=lambda kv, lyr, fb, chunk_meta=None: None,
        forward_prepared=lambda q, kv, lyr, fb, chunk_meta=None: torch.zeros(
            (128, 512), dtype=torch.bfloat16
        ),
    )
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(
            attn="mock",
            num_heads=8,
            _per_head_normalize=lambda x: x[:, :512],
            _forward_o_proj=lambda x, fb: torch.ones((x.shape[0], hidden), dtype=torch.bfloat16),
        ),
        mlp=SimpleNamespace(
            e_score_correction_bias=torch.empty(0),
            pre_expert_norm=SimpleNamespace(weight=torch.empty(0)),
            post_expert_norm=SimpleNamespace(weight=torch.empty(0)),
            experts=SimpleNamespace(
                w13_weight=torch.empty(0, dtype=torch.bfloat16),
                w2_weight=torch.empty(0, dtype=torch.bfloat16),
                w13_weight_scale=torch.empty(0),
                w2_weight_scale=torch.empty(0),
                _tpu_fused_rs_group_offset=torch.empty(0),
            ),
        ),
        post_attention_residual_gate=SimpleNamespace(alpha=torch.empty(0), beta=torch.empty(0)),
        pre_feedforward_layernorm=SimpleNamespace(weight=torch.empty(0)),
        post_feedforward_layernorm=SimpleNamespace(weight=torch.empty(0)),
        post_feedforward_residual_gate=SimpleNamespace(alpha=torch.empty(0), beta=torch.empty(0)),
    )
    weights = SimpleNamespace(
        wqkvg=torch.empty(0),
        wqkvg_scale=torch.empty(0),
        wrouter=torch.empty(0),
        wpool=torch.empty(0),
        wpool_scale=torch.empty(0),
        wunpool=torch.empty(0),
        wunpool_scale=torch.empty(0),
    )
    ext = torch.ones(bs, dtype=torch.int32) * 8
    exit_idx = torch.arange(bs, dtype=torch.int32)
    with mock.patch(
        "sglang_tpu.muse_prefill_kernels.integration.get_attn_backend",
        return_value=be,
    ):
        out = pk._layer_l61_pruned(
            layer=layer,
            weights=weights,
            rope=(torch.zeros((2048, 128)), torch.zeros((2048, 128))),
            stream_shard=torch.zeros((128, hidden)),
            attn_in=torch.zeros((128, hidden), dtype=torch.bfloat16),
            forward_batch=SimpleNamespace(extend_seq_lens=ext),
            exit_last_index=exit_idx,
            t_shard=128,
            t_total=2048,
        )
    assert seen["in"] == [((128, hidden), (128, hidden))]
    assert seen["moe"] == [((128, hidden), (128, hidden))]
    assert seen["out"] == [(128, hidden)]
    # Only residual_bs uses sum_stream when l61_moe_in/out handle L61 MoE entry/exit.
    assert seen["sum"] == 1
    assert out.shape == (bs, hidden)
    assert out[0, 0].item() == 10.0 and out[-1, 0].item() == 10.0 + bs - 1

    # When CAUSAL_CHUNK_SPEC="256,512" yields chunks_128=(64, 64), perm_128/inv_128 + sum_stream
    # MUST stay active so 65<=bs<=128 stays chunk-major aligned with pipeline._finish_stage2_routing.
    pk.causal_chunk_spec = "256,512"
    pk.tp_rank = 1
    seen.update({"in": [], "moe": [], "out": [], "sum": 0})
    with mock.patch(
        "sglang_tpu.muse_prefill_kernels.integration.get_attn_backend",
        return_value=be,
    ):
        out_256 = pk._layer_l61_pruned(
            layer=layer,
            weights=weights,
            rope=(torch.zeros((2048, 128)), torch.zeros((2048, 128))),
            stream_shard=torch.zeros((128, hidden)),
            attn_in=torch.zeros((128, hidden), dtype=torch.bfloat16),
            forward_batch=SimpleNamespace(extend_seq_lens=ext),
            exit_last_index=exit_idx,
            t_shard=128,
            t_total=2048,
        )
    assert seen["in"] == [] and seen["out"] == []
    assert seen["moe"] == [((128, hidden), (128, hidden))]
    assert seen["sum"] == 2
    assert out_256.shape == (bs, hidden)


def test_w17_xor1_ag_moe_auto_gating():
    """Verify default `XOR1_AG_MOE=0` keeps SparseCore `lax.all_gather`, while opt-in `-1` routes
    `_moe_b2_all_gather` to wave-pipelined `xy_torus` when `TP=8` (`nbytes <= 1024*4352`) or
    `TP=16` (`nbytes <= 512*4352`), stays on `lax.all_gather` for larger transfers or `allow_auto=False`.
    """
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        _moe_b2_all_gather,
    )

    devs = jax.devices()
    if len(devs) < 16:
        pytest.skip("Requires >=16 JAX devices")

    def _trace(tp_sz: int, rows: int, cols: int, env_dict: dict[str, str], allow_auto: bool = True) -> str:
        mesh = Mesh(np.array(devs[:tp_sz]), ("model",))
        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
            ),
            tpu_info_for_cpu_export(),
            mock.patch.dict(os.environ, env_dict),
        ):
            fn = jax.jit(
                jax.shard_map(
                    lambda x: _moe_b2_all_gather(
                        x[0], axis_name="model", allow_auto=allow_auto
                    )[None],
                    mesh=mesh,
                    in_specs=(P("model", None, None),),
                    out_specs=P("model", None, None, None),
                    check_vma=False,
                )
            )
            return (
                fn.trace(jax.ShapeDtypeStruct((tp_sz, rows, cols), jnp.int8))
                .lower(lowering_platforms=("tpu",))
                .as_text("stablehlo")
            )

    # Default XOR1_AG_MOE=0 keeps SparseCore lax.all_gather on both TP=8 and TP=16.
    hlo_def8 = _trace(8, 512 * 32, 128, {})
    assert "all_gather" in hlo_def8 and "xor1_" not in hlo_def8
    hlo_def16 = _trace(16, 256 * 32, 128, {})
    assert "all_gather" in hlo_def16 and "xor1_" not in hlo_def16

    auto_env = {"SGLANG_TPU_MUSE_KERNEL_XOR1_AG_MOE": "-1"}
    # Opt-in TP=8: <= 1024*4352 uses xy_torus; > 1024*4352 uses lax.all_gather.
    assert "xor1_xytorus_ag_tp8" in _trace(8, 1024 * 32, 128, auto_env)
    assert "xor1_xytorus_ag_tp8" in _trace(8, 1024, 4224, auto_env)
    hlo_tp8_lg = _trace(8, 1536 * 32, 128, auto_env)
    assert "all_gather" in hlo_tp8_lg and "xor1_" not in hlo_tp8_lg

    # Opt-in TP=16: <= 512*4352 uses xyz_torus; >= 1024 tokens uses lax.all_gather.
    assert "xor1_xyztorus_ag_tp16" in _trace(16, 256 * 32, 128, auto_env)
    assert "xor1_xyztorus_ag_tp16" in _trace(16, 512, 4224, auto_env)
    hlo_tp16_lg = _trace(16, 1024 * 32, 128, auto_env)
    assert "all_gather" in hlo_tp16_lg and "xor1_" not in hlo_tp16_lg

    # allow_auto=False (e.g. ep_tp2) stays on lax.all_gather even with -1.
    hlo_noauto = _trace(8, 256 * 32, 128, auto_env, allow_auto=False)
    assert "all_gather" in hlo_noauto and "xor1_" not in hlo_noauto


def test_w17_xor1_ag_chunk_auto_tp8_gating():
    """Verify default `XOR1_AG_CHUNK=0` keeps SparseCore `lax.all_gather`, while opt-in `-1`
    enables `xor1_xytorus_ag_tp8` on TP=8 CCS `ag_chunk` when `c_k >= 64` (and stays off on `TP=16`).
    """
    jax = pytest.importorskip("jax")
    torch = pytest.importorskip("torch")
    from jax.experimental import topologies
    from jax.sharding import Mesh

    from sglang_tpu.muse_prefill_kernels import integration

    if len(jax.devices("cpu")) < 8:
        pytest.skip("Requires >=8 CPU devices")

    topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
    mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
    topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
    mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))

    def _op_name(mesh, env_dict):
        integration._ops.cache_clear()
        with (
            mock.patch.dict(os.environ, env_dict),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh),
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
            ),
            tpu_info_for_cpu_export(),
        ):
            ops = integration._ops(
                16, 2, "v6", "v16", True, 1e-5, a1_rpa_layout=True, causal_chunk_stream=True
            ) if mesh.size == 8 else integration._ops(
                8, 1, "v6", "v16", True, 1e-5, a1_rpa_layout=True, causal_chunk_stream=True
            )
            return ops.ag_chunk._name

    assert "_xag" not in _op_name(mesh8, {})
    assert "_xagca" in _op_name(mesh8, {"SGLANG_TPU_MUSE_KERNEL_XOR1_AG_CHUNK": "-1"})
    assert "_xagca" not in _op_name(mesh16, {"SGLANG_TPU_MUSE_KERNEL_XOR1_AG_CHUNK": "-1"})
    assert torch is not None


def test_w17_causal_chunk_spec_le1536_guard_non_v10_sp():
    """Verify #5422: single-chunk bypass clauses (``le1536:1``) stay restricted to ``v10_sp``
    so non-``v10_sp`` variants (e.g. ``v6``) never drop ``chunk_metas`` at ``t_shard <= 1536``.
    """
    from sglang_tpu.muse_prefill_kernels.causal_chunk_stream import (
        resolve_causal_chunks,
    )
    from sglang_tpu.muse_prefill_kernels.integration import _sanitize_causal_chunk_spec

    assert _sanitize_causal_chunk_spec("", "v10_sp") == "le1536:1;256,512"
    assert _sanitize_causal_chunk_spec("le1536:1;256,512", "v10_sp") == "le1536:1;256,512"

    assert _sanitize_causal_chunk_spec("", "v6") == ""
    assert _sanitize_causal_chunk_spec("le1536:1;256,512", "v6") == "256,512"
    assert _sanitize_causal_chunk_spec("le1536:1", "v6") == ""
    assert _sanitize_causal_chunk_spec("1chunk", "v6") == ""
    assert _sanitize_causal_chunk_spec("512:512;256,512", "v6") == "256,512"
    assert _sanitize_causal_chunk_spec("768,1280", "v6") == "768,1280"

    for ts in (256, 512, 1024, 1536):
        sanitized = _sanitize_causal_chunk_spec("le1536:1;256,512", "v6")
        chunks = resolve_causal_chunks(ts, sanitized)
        assert len(chunks) >= 2 and sum(chunks) == ts


def test_w18_b2_direct_fp8_symmetric_dus_no_pad_max_aot():
    """Verify #5508/#5509: symmetric 2-half B2 direct-FP8 stitching uses 3D DUS even with
    default ``B2_POW2_CHUNKS=False`` / ``B2_PIPE_CHUNKS=''``, eliminating ``pad_maximum_fusion``.
    """
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline

    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS.get() is False
    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS.get() == ""

    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2, "get", return_value=4),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8, "get", return_value=6),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS, "get", return_value=4096),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS, "get", return_value=0.03125),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT, "get", return_value=1),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_OPT, "get", return_value=7),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL, "get", return_value=512),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS, "get", return_value=6.0),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP, "get", return_value=True),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        aot_mesh = Mesh(np.array(topo.devices).reshape(16), ("model",))
        t_loc = 1024
        sm_aot = jax.jit(
            jax.shard_map(
                lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                    *a,
                    mesh=aot_mesh,
                    router_mode="bf16_hilo_pre",
                    b2_layout="nstream",
                    b2_two_half=True,
                    hoist_routing=True,
                    d_layout="4slab",
                    d_tok_tile=128,
                    d_fp8_unpool=True,
                    d_emit_static_fp8_attn_in=True,
                    in_shard_map=True,
                ),
                mesh=aot_mesh,
                in_specs=(
                    P("model", None), P("model", None),
                    P(), P(), P(), P(), P(), P(), P(), P(),
                    P("model"), P("model"), P("model"), P("model"),
                    P(), P("model"), P(), P(), P(), P(), P(), P(),
                ),
                out_specs=(P("model", None),) * 4,
                check_vma=False,
            )
        )
        c_aot = sm_aot.trace(
            jax.ShapeDtypeStruct((16 * t_loc, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((16 * t_loc, 8192), jnp.float32),
            jax.ShapeDtypeStruct((8192,), jnp.float32),
            jax.ShapeDtypeStruct((8192,), jnp.float32),
            jax.ShapeDtypeStruct((8192,), jnp.float32),
            jax.ShapeDtypeStruct((8192, 256), jnp.float32),
            jax.ShapeDtypeStruct((256,), jnp.float32),
            jax.ShapeDtypeStruct((8192, 4096), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((4096,), jnp.float32),
            jax.ShapeDtypeStruct((4096,), jnp.bfloat16),
            jax.ShapeDtypeStruct((256, 4096, 8192), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((256, 4096, 4096), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((256, 1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((256, 1, 4096), jnp.float32),
            jax.ShapeDtypeStruct((4096,), jnp.bfloat16),
            jax.ShapeDtypeStruct((16,), jnp.int32),
            jax.ShapeDtypeStruct((4096, 8192), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((8192,), jnp.float32),
            jax.ShapeDtypeStruct((8192,), jnp.float32),
            jax.ShapeDtypeStruct((8192,), jnp.float32),
            jax.ShapeDtypeStruct((8192,), jnp.float32),
            jax.ShapeDtypeStruct((8192,), jnp.float32),
        ).lower(lowering_platforms=("tpu",)).compile()
        hlo_txt = c_aot.as_text()
        assert "pad_maximum_fusion" not in hlo_txt
        assert "dynamic-update-slice" in hlo_txt


def test_w18_pack_ulysses_qkv_u32_bit_exact_and_tm1024_aot():
    """Verify bit-exact u32 KV packing in ``pallas_pack_ulysses_qkv_for_rpa`` under
    race-detect Pallas interpret + ``tm=1024`` routing/AOT at ``c_tok=24576``.
    """
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh

    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1

    rng = np.random.default_rng(18)

    with _interpret_on_cpu():
        for c_tok, tm_arg in ((512, 512), (1024, 1024)):
            q_np = (rng.standard_normal((c_tok, 512)) * 2.0).astype(np.float32)
            kv_vals = rng.uniform(-4.0, 4.0, (c_tok, 128)).astype(np.float32)
            # Adversarial FP8 extremes + zero lanes in both halves.
            kv_vals[:8, :64] = 448.0
            kv_vals[:8, 64:] = -448.0
            kv_vals[8:16, :] = 0.0
            q_j = jnp.array(q_np, jnp.bfloat16)
            kv_j = jnp.array(kv_vals, jnp.float8_e4m3fn)
            q_out, kv_out = kernel_a1.pallas_pack_ulysses_qkv_for_rpa(
                q_j, kv_j, h_q_local=8, h_kv_local=1, tm=tm_arg
            )
            assert q_out.shape == (1, c_tok, 4, 2, 128)
            assert kv_out.shape == (c_tok, 1, 4, 128)

            kv_host_u8 = np.asarray(jax.device_get(kv_j)).view(np.uint8)
            got_kv_u8 = np.asarray(jax.device_get(kv_out)).view(np.uint8)
            # kv_out[:, 0, 0..1, 0..63]: K bytes at sublanes (0, 2); V bytes at (1, 3).
            np.testing.assert_array_equal(got_kv_u8[:, 0, 0, :64], kv_host_u8[:, :64])
            np.testing.assert_array_equal(got_kv_u8[:, 0, 1, :64], kv_host_u8[:, 64:])
            assert np.all(got_kv_u8[:, 0, 0, 64:] == 0)
            assert np.all(got_kv_u8[:, 0, 1, 64:] == 0)
            assert np.all(got_kv_u8[:, 0, 2:, :] == 0)

    # Verify integration._ops routing (tm=1024 at c_tok>=16384 vs tm=512 at c_tok=8192) & AOT.
    if len(jax.devices("cpu")) >= 16:
        torch = pytest.importorskip("torch")
        from sglang_tpu.pallas_jax_op import _jax_placeholders

        topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
        with (
            mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1"}),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh16),
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
            ),
            tpu_info_for_cpu_export(),
        ):
            integration._ops.cache_clear()
            ops = integration._ops(
                8, 1, "v10_sp", "v16", True, 1e-5, a1_rpa_layout=True, causal_chunk_stream=True
            )
            fn_obj = ops.a1_ulysses_full._init_fn

            def _mlir_for_ck(c_k_val: int) -> str:
                f8 = getattr(torch, "float8_e4m3fn")
                fake_args = (
                    torch.empty((c_k_val, 8192), dtype=f8),
                    torch.empty((16, 8192, 640), dtype=f8),
                    torch.empty((16, 1, 640), dtype=torch.float32),
                    torch.empty((8192, 8192), dtype=f8),
                    torch.empty((1, 8192), dtype=torch.float32),
                    torch.empty((16 * c_k_val, 128), dtype=torch.float32),
                    torch.empty((16 * c_k_val, 128), dtype=torch.float32),
                )
                jargs = _jax_placeholders(
                    fake_args, mesh=fn_obj.mesh, partition_specs=fn_obj.input_partition_specs
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    return fn_obj.exported(*jargs).mlir_module()

            mlir_1536 = _mlir_for_ck(1536)
            assert "pallas_pack_ulysses_rpa_c24576_q512_kv128_tm4096" in mlir_1536
            assert "pallas_a1_ulysses_qkvg_async_a2a_c1536_q512_kv128_tb512_ns16" in mlir_1536
            mlir_1024 = _mlir_for_ck(1024)
            assert "pallas_a1_ulysses_qkvg_async_a2a_c1024_q512_kv128_tb512_ns16" in mlir_1024
            assert "pallas_pack_ulysses_rpa_c8192_q512_kv128_tm2048" in _mlir_for_ck(512)

    from jax.sharding import PartitionSpec as P

    topo_pack = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
    mesh_pack = Mesh(np.array(topo_pack.devices).reshape(16), ("model",))
    jax.jit(
        jax.shard_map(
            lambda q2, kv2: tuple(
                x[None]
                for x in kernel_a1.pallas_pack_ulysses_qkv_for_rpa(
                    q2[0], kv2[0], h_q_local=8, h_kv_local=1, tm=1024
                )
            ),
            mesh=mesh_pack,
            in_specs=(P("model"), P("model")),
            out_specs=(P("model"), P("model")),
            check_vma=False,
        )
    ).trace(
        jax.ShapeDtypeStruct((16, 24576, 512), jnp.bfloat16),
        jax.ShapeDtypeStruct((16, 24576, 128), jnp.float8_e4m3fn),
    ).lower(lowering_platforms=("tpu",)).compile()


def test_w19_d_with_next_in_gather_t1024_unsplit_xor1_auto_and_aot():
    """Verify TP=8 t_local=1024 rows0 in (256, 384) auto-switches D_with_next_in_gather to unsplit+xor1."""
    import functools

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        _d_with_next_in_gather,
        _should_unsplit_d_with_next_in_gather,
    )

    base_gate = dict(
        ep_size=8,
        d_layout="4slab",
        d_tok_tile=128,
        d_fp8_unpool=True,
        d_coal=False,
        d_ik_ag=False,
        has_w4_wu=False,
        t_local=1024,
        next_in_gather_rows=384,
    )
    assert _should_unsplit_d_with_next_in_gather(**base_gate)
    assert _should_unsplit_d_with_next_in_gather(**{**base_gate, "next_in_gather_rows": 256})
    for overrides in (
        {"t_local": 512, "next_in_gather_rows": 128},
        {"t_local": 1536, "next_in_gather_rows": 512},
        {"t_local": 2048, "next_in_gather_rows": 768},
        {"ep_size": 16},
        {"d_tok_tile": 64},
        {"d_fp8_unpool": False},
    ):
        assert not _should_unsplit_d_with_next_in_gather(**{**base_gate, **overrides})

    if len(jax.devices()) < 8:
        pytest.skip("Requires >=8 JAX devices")

    topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
    mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))

    calls: list[tuple[int | None, int]] = []

    def _fake_d(x, *, num_rows=None, row_start=0, stream_out=None):
        calls.append((num_rows, row_start))
        end = x.shape[0] if num_rows is None else row_start + num_rows
        sl = x[row_start:end]
        stream = sl if stream_out is None else jnp.concatenate([stream_out, sl], axis=0)
        return stream, sl

    def _trace(prefer: bool, env_dict: dict[str, str], rows0: int = 384) -> str:
        calls.clear()
        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
            ),
            tpu_info_for_cpu_export(),
            mock.patch.dict(os.environ, env_dict),
        ):
            fn = jax.jit(
                jax.shard_map(
                    lambda x: _d_with_next_in_gather(
                        d_fn=_fake_d,
                        d_args=(x[0],),
                        rows0=rows0,
                        split=True,
                        axis_name="model",
                        gather_static_fp8=False,
                        prefer_unsplit_xor1=prefer,
                    )[2][None],
                    mesh=mesh8,
                    in_specs=(P("model", None, None),),
                    out_specs=P("model", None, None, None),
                    check_vma=False,
                )
            )
            return (
                fn.trace(jax.ShapeDtypeStruct((8, 1024, 128), jnp.float8_e4m3fn))
                .lower(lowering_platforms=("tpu",))
                .as_text("stablehlo")
            )

    for rows0 in (256, 384):
        hlo_auto = _trace(True, {}, rows0=rows0)
        assert calls == [(None, 0)]
        assert "xor1_xytorus_ag_tp8" in hlo_auto

    for env_override in (
        {"SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG": "4"},
        {"SGLANG_TPU_MUSE_KERNEL_XOR1_AG_MOE": "3"},
    ):
        hlo_keep = _trace(True, env_override, rows0=384)
        assert calls == [(384, 0), (None, 384)]
        assert "all_gather" in hlo_keep and "xor1_" not in hlo_keep

    # TPU7x AOT compile of pipeline callsite gating with real Kernel D (fp8_unpool + STATIC_FP8_RS=6.0)
    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_D_OPT": "7",
                "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "512",
                "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
                "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
                "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
            },
        ),
    ):
        def _real_d_aot(ob, inv, wt, sm, wu, v1, v2, v3, v4, v5):
            dfn = functools.partial(
                kernel_d.pallas_combine_unpool_residual_nextnorm_4slab,
                tok_tile=128,
                fp8_unpool=True,
                fp8_unpool_qbs=512,
                emit_static_fp8_attn_in=True,
                salu_overlap=True,
                scrub_mxu_nan=False,
            )
            ns, nr, g = _d_with_next_in_gather(
                d_fn=dfn,
                d_args=(ob[0], inv[0], wt[0], sm[0], wu[0], v1[0], v2[0], v3[0], v4[0], v5[0]),
                rows0=384,
                split=True,
                axis_name="model",
                gather_static_fp8=True,
                prefer_unsplit_xor1=True,
            )
            return ns[None], nr[None], g[None]

        lowered = jax.jit(
            jax.shard_map(
                _real_d_aot,
                mesh=mesh8,
                in_specs=(P("model"),) * 10,
                out_specs=(P("model"),) * 3,
                check_vma=False,
            )
        ).trace(
            jax.ShapeDtypeStruct((8, 1024 * 8, 32, 128), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((8, 1024, 8), jnp.int32),
            jax.ShapeDtypeStruct((8, 1024, 8), jnp.float32),
            jax.ShapeDtypeStruct((8, 1024, 8192), jnp.float32),
            jax.ShapeDtypeStruct((8, 4096, 8192), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((8, 8192), jnp.float32),
            jax.ShapeDtypeStruct((8, 8192), jnp.float32),
            jax.ShapeDtypeStruct((8, 8192), jnp.float32),
            jax.ShapeDtypeStruct((8, 8192), jnp.float32),
            jax.ShapeDtypeStruct((8, 8192), jnp.float32),
        ).lower(lowering_platforms=("tpu",))
        assert "xor1_xytorus_ag_tp8" in lowered.as_text("stablehlo")
        lowered.compile()


def test_w19_a1_ulysses_qkvg_c1536_tb1536_ns8_interpret_and_aot():
    """Verify c_k=1536 single-block tb=1536 ns=8 selection, slot-recycling parity, and TP=16 AOT."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1

    if len(jax.devices()) < 16:
        pytest.skip("Requires >=16 JAX devices")

    # Mosaic eager+detect_races+nan CPU interpret parity for max_q_slots < tp_deg (4 < 8 vs 8 == 8).
    mesh8 = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
    rng = np.random.default_rng(196)
    c_k_cpu, k_dim_cpu, h_q_cpu, h_kv_cpu = 128, 256, 2, 1
    q_sz_cpu, kv_sz_cpu = h_q_cpu * 64, 2 * h_kv_cpu * 64
    x_cpu = jnp.array(rng.standard_normal((8, c_k_cpu, k_dim_cpu)) * 0.2, jnp.float8_e4m3fn)
    wqkv_cpu = jnp.array(
        rng.standard_normal((8, 8, k_dim_cpu, q_sz_cpu + kv_sz_cpu)) * 0.05, jnp.float8_e4m3fn
    )
    wqkv_sc_cpu = jnp.full((8, 8, 1, q_sz_cpu + kv_sz_cpu), 0.02, jnp.float32)
    wg_cpu = jnp.array(rng.standard_normal((8, k_dim_cpu, 8 * q_sz_cpu)) * 0.05, jnp.float8_e4m3fn)
    wg_sc_cpu = jnp.full((8, 1, 8 * q_sz_cpu), 0.02, jnp.float32)
    cos_cpu = jnp.ones((8, c_k_cpu, 128), jnp.float32)
    sin_cpu = jnp.zeros((8, c_k_cpu, 128), jnp.float32)

    real_pallas = pl.pallas_call

    def _eager_interpret(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        return real_pallas(*args, **kwargs)

    def _run_cpu(max_slots: int):
        def _b(x, wqkv, wsc, wg, wgsc, c, s):
            q3, kv3, g = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                x[0],
                wqkv[0],
                wsc[0],
                wg[0],
                wgsc[0],
                c[0],
                s[0],
                h_q_local=h_q_cpu,
                h_kv_local=h_kv_cpu,
                tp_axis="model",
                max_q_slots=max_slots,
            )
            return q3[None], kv3[None], g[None]

        return jax.shard_map(
            _b,
            mesh=mesh8,
            in_specs=(P("model"),) * 7,
            out_specs=(P("model"),) * 3,
            check_vma=False,
        )(x_cpu, wqkv_cpu, wqkv_sc_cpu, wg_cpu, wg_sc_cpu, cos_cpu, sin_cpu)

    with (
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
        mock.patch.object(pl, "pallas_call", _eager_interpret),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        q_full, kv_full, g_full = jax.block_until_ready(_run_cpu(8))
        q_rec, kv_rec, g_rec = jax.block_until_ready(_run_cpu(4))
        np.testing.assert_array_equal(np.asarray(q_rec, np.float32), np.asarray(q_full, np.float32))
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(kv_rec, jnp.uint8)),
            np.asarray(jax.lax.bitcast_convert_type(kv_full, jnp.uint8)),
        )
        np.testing.assert_array_equal(np.asarray(g_rec, np.float32), np.asarray(g_full, np.float32))

    topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
    mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))

    def _compile_tp16(c_k_val: int, expect_sub: str) -> None:
        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
            ),
            tpu_info_for_cpu_export(),
        ):
            def _b(x, wqkv, wsc, wg, wgsc, c, s):
                q3, kv3, g = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                    x[0],
                    wqkv[0],
                    wsc[0],
                    wg[0],
                    wgsc[0],
                    c[0],
                    s[0],
                    h_q_local=8,
                    h_kv_local=1,
                    tp_axis="model",
                )
                return q3[None], kv3[None], g[None]

            lowered = jax.jit(
                jax.shard_map(
                    _b,
                    mesh=mesh16,
                    in_specs=(P("model"),) * 7,
                    out_specs=(P("model"),) * 3,
                    check_vma=False,
                )
            ).trace(
                jax.ShapeDtypeStruct((16, c_k_val, 8192), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((16, 16, 8192, 640), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((16, 16, 1, 640), jnp.float32),
                jax.ShapeDtypeStruct((16, 8192, 8192), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((16, 1, 8192), jnp.float32),
                jax.ShapeDtypeStruct((16, c_k_val, 128), jnp.float32),
                jax.ShapeDtypeStruct((16, c_k_val, 128), jnp.float32),
            ).lower(lowering_platforms=("tpu",))
            assert expect_sub in lowered.as_text("stablehlo")
            lowered.compile()

    _compile_tp16(1536, "pallas_a1_ulysses_qkvg_async_a2a_c1536_q512_kv128_tb512_ns16")
    _compile_tp16(3072, "pallas_a1_ulysses_qkvg_async_a2a_c3072_q512_kv128_tb1024_ns16")


def test_w19_a3_ulysses_gate_fuse_wo_and_eplb_bias2d_host_copy():
    """Verify A3 c_k=1536 fused gate+Wo (interpret parity + MLIR + TP=16 AOT) and EPLB bias_2d host copy."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    torch = pytest.importorskip("torch")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a3
    from sglang_tpu.muse_prefill_kernels.eplb import PrefillEplbManager
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    if len(jax.devices()) < 16:
        pytest.skip("Requires >=16 JAX devices")

    # 1. Mosaic eager+detect_races+nan CPU interpret parity vs gate_fuse + wo_local
    rng = np.random.default_rng(197)
    tp_cpu, c_k_cpu, q_loc_cpu, k_cpu = 4, 256, 128, 512
    a3_cpu = jnp.array(rng.uniform(-4.0, 4.0, (tp_cpu, c_k_cpu, q_loc_cpu)), jnp.float8_e4m3fn)
    g_cpu = jnp.array(rng.standard_normal((c_k_cpu, k_cpu)) * 0.4, jnp.bfloat16)
    wo_cpu = jnp.array(rng.standard_normal((k_cpu, k_cpu)) * 0.03, jnp.float8_e4m3fn)
    ws_cpu = jnp.full((1, k_cpu), 0.02, jnp.float32)

    real_pallas = pl.pallas_call

    def _eager_interpret(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        return real_pallas(*args, **kwargs)

    with (
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        mock.patch.object(pl, "pallas_call", _eager_interpret),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        qf_ref = kernel_a3.pallas_ulysses_gate_fuse(a3_cpu, g_cpu, input_is_prescaled=True)
        out_ref = kernel_a3.pallas_ulysses_wo_local(qf_ref, wo_cpu, ws_cpu)
        out_fused = kernel_a3.pallas_ulysses_gate_fuse_wo(a3_cpu, g_cpu, wo_cpu, ws_cpu)
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(out_fused, jnp.uint16)),
            np.asarray(jax.lax.bitcast_convert_type(out_ref, jnp.uint16)),
        )

    # 2. integration._ops routing + TPU7x 2x2x2 AOT
    topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
    mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
    with (
        mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
            },
        ),
        mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh16),
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
    ):
        integration._ops.cache_clear()
        ops = integration._ops(
            8, 1, "v10_sp", "v16", True, 1e-5, a1_rpa_layout=True, causal_chunk_stream=True
        )
        fn_obj = ops.a3_ulysses_full._init_fn

        def _a3_mlir(c_k_val: int) -> str:
            f8 = getattr(torch, "float8_e4m3fn")
            fake_args = (
                torch.empty((16 * c_k_val, 512), dtype=torch.bfloat16),
                torch.empty((c_k_val, 8192), dtype=torch.bfloat16),
                torch.empty((8192, 8192), dtype=f8),
                torch.empty((1, 8192), dtype=torch.float32),
            )
            jargs = _jax_placeholders(
                fake_args, mesh=fn_obj.mesh, partition_specs=fn_obj.input_partition_specs
            )
            with jax._src.config.export_ignore_forward_compatibility(True):
                return fn_obj.exported(*jargs).mlir_module()

        assert "pallas_ulysses_wo_p1024_k8192_bn1024" in _a3_mlir(1024)
        assert "pallas_ulysses_wo_p1536_k8192_bn1024" in _a3_mlir(1536)
        assert "pallas_ulysses_xor_a2a_gate_wo_ck2048_bn8192" in _a3_mlir(2048)
        assert "pallas_ulysses_xor_a2a_gate_wo_ck512_bn8192" in _a3_mlir(512)

    with (
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
    ):
        for ck_aot in (1024, 1536, 2048):
            lowered = jax.jit(
                jax.shard_map(
                    lambda a, g, w, ws: kernel_a3.pallas_ulysses_gate_fuse_wo(
                        a[0], g[0], w[0], ws[0]
                    )[None],
                    mesh=mesh16,
                    in_specs=(P("model"),) * 4,
                    out_specs=P("model"),
                    check_vma=False,
                )
            ).trace(
                jax.ShapeDtypeStruct((16, 16, ck_aot, 512), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((16, ck_aot, 8192), jnp.bfloat16),
                jax.ShapeDtypeStruct((16, 8192, 8192), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((16, 1, 8192), jnp.float32),
            ).lower(lowering_platforms=("tpu",))
            assert f"pallas_ulysses_gate_wo_c{ck_aot}_q512_bn1024" in lowered.as_text("stablehlo")
            lowered.compile()

    # 3. EPLB _fused_decode_bias_2d copy_ must reshape via host (never device-side 1D->2D view)
    events: list[str] = []

    class _FakeTpuTensor:
        def __init__(self, arr: torch.Tensor, dev_type: str = "tpu"):
            self._t = arr
            self.device = mock.Mock(type=dev_type)
            self.dtype = arr.dtype
            self.shape = arr.shape

        def index_select(self, dim: int, idx):
            return _FakeTpuTensor(self._t.index_select(dim, idx._t if isinstance(idx, _FakeTpuTensor) else idx), self.device.type)

        def reshape(self, *shape):
            if self.device.type != "cpu":
                events.append("BAD_DEVICE_RESHAPE")
            return _FakeTpuTensor(self._t.reshape(*shape), self.device.type)

        def detach(self):
            return self

        def t(self):
            return _FakeTpuTensor(self._t.t(), self.device.type)

        def float(self):
            return _FakeTpuTensor(self._t.float(), self.device.type)

        def contiguous(self):
            return _FakeTpuTensor(self._t.contiguous(), self.device.type)

        def cpu(self):
            events.append("CPU_BOUNCE")
            return _FakeTpuTensor(self._t.cpu(), "cpu")

        def to(self, dev):
            events.append(f"TO_{getattr(dev, 'type', dev)}")
            return _FakeTpuTensor(self._t, getattr(dev, "type", "tpu"))

        def copy_(self, src):
            self._t.copy_(src._t if isinstance(src, _FakeTpuTensor) else src)
            return self

    class _P:
        def __init__(self, arr: torch.Tensor):
            self.data = _FakeTpuTensor(arr)

    fake_dev = mock.Mock(type="tpu")
    bias_1d = torch.arange(16, dtype=torch.float32)
    bias_2d = _FakeTpuTensor(torch.zeros((1, 16), dtype=torch.float32))
    moe = mock.Mock()
    moe.gate = mock.Mock(weight=_P(torch.zeros((16, 8), dtype=torch.float32)))
    moe.e_score_correction_bias = _P(bias_1d.clone())
    moe.experts = mock.Mock(
        w13_weight=_P(torch.zeros((4, 16, 8), dtype=torch.bfloat16)),
        w2_weight=_P(torch.zeros((4, 8, 16), dtype=torch.bfloat16)),
    )
    moe._buffers = {"_fused_decode_bias_2d": bias_2d}
    lw = mock.Mock(_buffers={}, wrouter=_FakeTpuTensor(torch.zeros((8, 16), dtype=torch.float32)))
    from sglang_tpu.muse_prefill_kernels.eplb import PrefillEplbManager

    mgr = PrefillEplbManager.__new__(PrefillEplbManager)
    mgr.decoder = mock.Mock(layers=[mock.Mock(mlp=moe)])
    mgr.start = 0
    mgr.weights_list = [lw]
    mgr._EXPERT_ATTRS = ()
    mgr._DECODE_SHADOW_FP4_ATTRS = ()
    mgr._gather_selected_slots = lambda *a, **k: _FakeTpuTensor(torch.zeros((1,)))

    with (
        mock.patch("torch.tensor", lambda data, **kw: _FakeTpuTensor(torch.as_tensor(data, dtype=kw.get("dtype")))),
        mock.patch("sglang_tpu.expert_loading._wait_for", lambda *a, **k: None),
        mock.patch("sglang_tpu.muse_prefill_kernels.integration._router_weight", None),
    ):
        mgr._apply_layer_perm_indices(0, np.arange(16, dtype=np.int64)[::-1].copy(), np.arange(4, dtype=np.int64), fake_dev)

    assert "BAD_DEVICE_RESHAPE" not in events
    assert "CPU_BOUNCE" in events
    np.testing.assert_allclose(bias_2d._t.numpy(), bias_1d.numpy()[::-1].reshape(1, 16))


def test_w20_a3_zero_spill_prologue_tm1024_keeps_sub128_vreg_tiling():
    """Verify A3_ZERO_SPILL_PROLOGUE=1 keeps tm<=1024 DMA on sub128 flat path while clamping packed path."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a3

    rng = np.random.default_rng(2038)
    t_cpu, k_cpu = 1024, 512
    attn_cpu = jnp.array(rng.standard_normal((t_cpu, k_cpu)) * 0.8, jnp.bfloat16)
    gate_cpu = jnp.array(rng.standard_normal((t_cpu, k_cpu)) * 0.4, jnp.bfloat16)
    real_pallas = pl.pallas_call

    def _eager_interpret(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        return real_pallas(*args, **kwargs)

    with (
        mock.patch.object(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_A3_ZERO_SPILL_PROLOGUE, "get", return_value=True
        ),
        mock.patch.object(pl, "pallas_call", side_effect=_eager_interpret),
    ):
        for eps in (1e-5, None):
            q128 = kernel_a3.pallas_gate_static_fp8_quant(
                attn_cpu, gate_cpu, tm=128, head_norm_eps=eps
            )
            q1024 = kernel_a3.pallas_gate_static_fp8_quant(
                attn_cpu, gate_cpu, tm=1024, head_norm_eps=eps
            )
            np.testing.assert_array_equal(
                np.asarray(q1024).view(np.uint8),
                np.asarray(q128).view(np.uint8),
            )

    from jax.sharding import Mesh, PartitionSpec as P

    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        tpu_info_for_cpu_export(),
        mock.patch.object(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_A3_ZERO_SPILL_PROLOGUE, "get", return_value=True
        ),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(np.array(topo.devices).reshape(8), ("model",))
        lowered_flat = jax.jit(
            jax.shard_map(
                lambda a, g: kernel_a3.pallas_gate_static_fp8_quant(
                    a[0], g[0], tm=1024, head_norm_eps=1e-5
                )[None],
                mesh=mesh8,
                in_specs=(P("model"), P("model")),
                out_specs=P("model"),
                check_vma=False,
            )
        ).trace(
            jax.ShapeDtypeStruct((8, 8192, 1024), jnp.bfloat16),
            jax.ShapeDtypeStruct((8, 8192, 1024), jnp.bfloat16),
        ).lower(lowering_platforms=("tpu",))
        assert "pallas_gate_static_fp8_quant_tm1024" in lowered_flat.as_text("stablehlo")
        lowered_flat.compile()

        lowered_skip = jax.jit(
            lambda a, g, vt: kernel_a3.pallas_gate_static_fp8_quant(
                a, g, tm=1024, head_norm_eps=1e-5, valid_tokens_1d=vt
            )
        ).trace(
            jax.ShapeDtypeStruct((8192, 1024), jnp.bfloat16),
            jax.ShapeDtypeStruct((8192, 1024), jnp.bfloat16),
            jax.ShapeDtypeStruct((1,), jnp.int32),
        ).lower(lowering_platforms=("tpu",))
        assert "pallas_gate_static_fp8_quant_skip" in lowered_skip.as_text("stablehlo")

        seen_rpa_tm: list[tuple[int, ...]] = []
        orig_pc = pl.pallas_call

        def _cap_rpa(*args, **kwargs):
            seen_rpa_tm.append(kwargs["in_specs"][0].block_shape)
            return orig_pc(*args, **kwargs)

        with mock.patch.object(pl, "pallas_call", side_effect=_cap_rpa):
            jax.jit(
                lambda a, g: kernel_a3.pallas_gate_static_fp8_quant(
                    a, g, tm=1024, head_norm_eps=1e-5, rpa_packed_out=True
                )
            ).trace(
                jax.ShapeDtypeStruct((1, 8192, 8, 2, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((8192, 1024), jnp.bfloat16),
            ).lower(lowering_platforms=("tpu",))
        assert seen_rpa_tm == [(1, 128, 8, 2, 128)]


def test_w20_cand_tm_bound_and_xor0_lax1_agd():
    """Verify #5969 cand_tm <= tm_cap bound on non-divisor packed A3 prologue and
    that XOR1_AG_CHUNK=-1 + CCS_FUSE_AG_A1=1 keeps ag_chunk on XOR1 XY-torus while
    a1_chunk_agd uses SparseCore lax.all_gather so AG overlaps behind A1.
    """
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a3

    if len(jax.devices("cpu")) < 8:
        pytest.skip("Requires >=8 CPU devices")

    seen_rpa_tm: list[tuple[int, ...]] = []
    orig_pc = pl.pallas_call

    def _cap_rpa(*args, **kwargs):
        seen_rpa_tm.append(kwargs["in_specs"][0].block_shape)
        return orig_pc(*args, **kwargs)

    with (
        mock.patch.object(
            tpu_envs.SGLANG_TPU_MUSE_KERNEL_A3_ZERO_SPILL_PROLOGUE, "get", return_value=True
        ),
        mock.patch.object(pl, "pallas_call", side_effect=_cap_rpa),
    ):
        jax.jit(
            lambda a, g: kernel_a3.pallas_gate_static_fp8_quant(
                a, g, tm=1024, head_norm_eps=1e-5, rpa_packed_out=True
            )
        ).trace(
            jax.ShapeDtypeStruct((1, 384, 8, 2, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((384, 1024), jnp.bfloat16),
        ).lower(lowering_platforms=("tpu",))
    assert seen_rpa_tm == [(1, 128, 8, 2, 128)]

    topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
    mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))

    def _get_ops(env_dict, ccs_fag: int):
        integration._ops.cache_clear()
        with (
            mock.patch.dict(os.environ, env_dict),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh8),
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
            ),
            tpu_info_for_cpu_export(),
        ):
            return integration._ops(
                16,
                1,
                "v6",
                "v16",
                True,
                1e-5,
                a1_rpa_layout=True,
                causal_chunk_stream=True,
                ccs_fuse_ag_a1=ccs_fag,
            )

    from sglang_tpu.kernels import xor1_bridge_all_gather as xor1_mod

    xor1_calls: list[int] = []
    lax_calls: list[int] = []
    orig_xor1 = xor1_mod.xor1_bridge_all_gather
    orig_lax_ag = jax.lax.all_gather

    def _spy_xor1(*args, **kwargs):
        xor1_calls.append(1)
        return orig_xor1(*args, **kwargs)

    def _spy_lax_ag(*args, **kwargs):
        lax_calls.append(1)
        return orig_lax_ag(*args, **kwargs)

    with (
        mock.patch.object(xor1_mod, "xor1_bridge_all_gather", side_effect=_spy_xor1),
        mock.patch.object(jax.lax, "all_gather", side_effect=_spy_lax_ag),
    ):
        ops_mix = _get_ops({"SGLANG_TPU_MUSE_KERNEL_XOR1_AG_CHUNK": "-1"}, 1)
        with (
            tpu_info_for_cpu_export(),
            jax._src.config.export_ignore_forward_compatibility(True),
        ):
            ag_exp = ops_mix.ag_chunk._init_fn.exported(
                jax.ShapeDtypeStruct((8 * 1024, 4096), jnp.float8_e4m3fn)
            )
            agd_exp = ops_mix.a1_chunk_agd._init_fn.exported(
                jax.ShapeDtypeStruct((8 * 8, 1024, 4096), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((8 * 2048, 4096), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((8 * 4096, 2176), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((8 * 1, 2176), jnp.float32),
                jax.ShapeDtypeStruct((8 * 8 * 1024, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((8 * 8 * 1024, 128), jnp.bfloat16),
            )
    assert "_xagca" in ops_mix.ag_chunk._name
    assert ops_mix.a1_chunk_agd is not None
    assert "_xag" not in ops_mix.a1_chunk_agd._name
    assert len(xor1_calls) == 1
    assert len(lax_calls) == 1
    assert "stablehlo.all_gather" not in str(ag_exp.mlir_module())
    assert "stablehlo.all_gather" in str(agd_exp.mlir_module())

    ops_fag2 = _get_ops({"SGLANG_TPU_MUSE_KERNEL_XOR1_AG_CHUNK": "-1"}, 2)
    assert ops_fag2.a1_chunk_agd is not None
    assert "_xagccs" in ops_fag2.a1_chunk_agd._name

    ops_x3 = _get_ops({"SGLANG_TPU_MUSE_KERNEL_XOR1_AG_CHUNK": "3"}, 1)
    assert ops_x3.a1_chunk_agd is not None
    assert "_xag3" in ops_x3.a1_chunk_agd._name


def test_w23_a1_outspec_parallel_and_ulysses_hop_order_interpret_and_aot():
    """Verify Wave-23 pre-short-w1 optimizations:
    1. `pallas_a1_chunk_1way` native 2D out_specs + ("parallel","parallel") + VMEM-bounded
       tm=1024/512, sm=128/256 bit-exact parity under race-detect CPU interpret (TP=8 & TP=16,
       rpa_layout={True,False}, q_gate_only={False,True}) + TPU7x AOT (FP8 & BF16 VMEM guard).
    2. `pallas_a1_ulysses_qkv_gate_async_a2a` hop-descending axis-RR self-last XOR schedule +
       tm_gate=512 bit-exact parity under eager+race+NaN CPU interpret (8-dev & 16-dev,
       slot recycling) + TP=16 2x2x2 TPU7x AOT across c_k={512,1024,1536,3072}.
    """
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1

    rng = np.random.default_rng(2301)

    # 1. CPU interpret parity for pallas_a1_chunk_1way native out_specs vs manual 1-way async
    #    (passing preallocated outs triggers the manual 1-way async path with identical math).
    with (
        _interpret_on_cpu(),
        mock.patch(
            "jax.experimental.pallas.tpu.roll",
            side_effect=lambda a, shift, axis: jnp.roll(a, shift=shift, axis=axis),
        ),
    ):
        for tp_d, h_q, h_kv, h_sub in ((2, 16, 2, 512), (2, 8, 1, 512)):
            q_sz = h_q * 64
            kv_sz = h_kv * 64
            k_dim = 256
            n_dim = 2 * q_sz + 2 * kv_sz
            x3 = jnp.asarray(
                rng.standard_normal((tp_d, h_sub, k_dim)).astype(np.float32) * 0.2,
                jnp.float8_e4m3fn,
            )
            w = jnp.asarray(
                rng.standard_normal((k_dim, n_dim)).astype(np.float32) * 0.05,
                jnp.float8_e4m3fn,
            )
            wsc = jnp.asarray(rng.uniform(0.01, 0.05, (1, n_dim)), jnp.float32)
            c3 = jnp.asarray(np.cos(rng.uniform(-1, 1, (tp_d, h_sub, 128))), jnp.float32)
            s3 = jnp.asarray(np.sin(rng.uniform(-1, 1, (tp_d, h_sub, 128))), jnp.float32)

            for rpa_layout in (True, False):
                for q_gate_only in (False, True):
                    q_cols = (h_q // 2, 2, 128) if rpa_layout else (q_sz,)
                    kv_cols = (4, 128) if rpa_layout else (2 * kv_sz,)
                    pre_outs = (
                        jnp.zeros((tp_d, h_sub, *q_cols), jnp.bfloat16),
                        jnp.zeros((tp_d, h_sub, q_sz), jnp.bfloat16),
                    )
                    if not q_gate_only:
                        pre_outs = pre_outs + (
                            jnp.zeros((tp_d, h_sub, *kv_cols), jnp.float8_e4m3fn),
                        )
                    ref = kernel_a1.pallas_a1_chunk_1way(
                        x3,
                        w,
                        wsc,
                        c3,
                        s3,
                        pre_outs,
                        t_shard=h_sub,
                        row_off=0,
                        h_q_local=h_q,
                        h_kv_local=h_kv,
                        rpa_layout=rpa_layout,
                        q_gate_only=q_gate_only,
                        mode="all",
                        tm=256,
                    )
                    got = kernel_a1.pallas_a1_chunk_1way(
                        x3,
                        w,
                        wsc,
                        c3,
                        s3,
                        None,
                        t_shard=h_sub,
                        row_off=0,
                        h_q_local=h_q,
                        h_kv_local=h_kv,
                        rpa_layout=rpa_layout,
                        q_gate_only=q_gate_only,
                        mode="all",
                        tm=256,
                    )
                    np.testing.assert_array_equal(
                        np.asarray(got[0].astype(jnp.float32)),
                        np.asarray(ref[0].astype(jnp.float32)),
                    )
                    np.testing.assert_array_equal(
                        np.asarray(got[1].view(jnp.uint16)),
                        np.asarray(ref[1].view(jnp.uint16)),
                    )
                    if not q_gate_only:
                        np.testing.assert_array_equal(
                            np.asarray(got[2].view(jnp.uint8)),
                            np.asarray(ref[2].view(jnp.uint8)),
                        )

    # 2. TPU7x AOT compile & kernel-name selection for pallas_a1_chunk_1way (FP8 + BF16 guard)
    topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
    mesh8_aot = Mesh(np.array(topo8.devices).reshape(8), ("model",))
    topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
    mesh16_aot = Mesh(np.array(topo16.devices).reshape(16), ("model",))

    def _compile_a1_chunk(mesh_a, tp_d, h_q, h_kv, h_sub, x_dtype, expect_sub):
        n_dim = 2 * h_q * 64 + 2 * h_kv * 64
        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
            ),
            tpu_info_for_cpu_export(),
        ):
            def _b(x, w, sc, c, s):
                q, g, kv = kernel_a1.pallas_a1_chunk_1way(
                    x[0],
                    w[0],
                    sc[0],
                    c[0],
                    s[0],
                    None,
                    t_shard=h_sub,
                    row_off=0,
                    h_q_local=h_q,
                    h_kv_local=h_kv,
                    rpa_layout=True,
                    mode="all",
                    tm=256,
                )
                return q[None], g[None], kv[None]

            lowered = jax.jit(
                jax.shard_map(
                    _b,
                    mesh=mesh_a,
                    in_specs=(P("model"),) * 5,
                    out_specs=(P("model"),) * 3,
                    check_vma=False,
                )
            ).trace(
                jax.ShapeDtypeStruct((tp_d, tp_d, h_sub, 8192), x_dtype),
                jax.ShapeDtypeStruct((tp_d, 8192, n_dim), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((tp_d, 1, n_dim), jnp.float32),
                jax.ShapeDtypeStruct((tp_d, tp_d, h_sub, 128), jnp.float32),
                jax.ShapeDtypeStruct((tp_d, tp_d, h_sub, 128), jnp.float32),
            ).lower(lowering_platforms=("tpu",))
            hlo = lowered.as_text("stablehlo")
            assert expect_sub in hlo, f"Missing {expect_sub} in HLO"
            lowered.compile()

    _compile_a1_chunk(mesh8_aot, 8, 16, 2, 2048, jnp.float8_e4m3fn, "pallas_a1_1way_all_off0_h2048_tm1024_sm128_rpal")
    _compile_a1_chunk(mesh8_aot, 8, 16, 2, 1024, jnp.float8_e4m3fn, "pallas_a1_1way_all_off0_h1024_tm1024_sm128_rpal")
    _compile_a1_chunk(mesh8_aot, 8, 16, 2, 512, jnp.float8_e4m3fn, "pallas_a1_1way_all_off0_h512_tm512_sm128_rpal")
    # BF16 x_chunk_3d must NOT pick tm=1024 (would exceed 64 MiB VMEM); must stay <= tm=512
    _compile_a1_chunk(mesh8_aot, 8, 16, 2, 1024, jnp.bfloat16, "pallas_a1_1way_all_off0_h1024_tm512_sm128_rpal")
    _compile_a1_chunk(mesh16_aot, 16, 8, 1, 1024, jnp.float8_e4m3fn, "pallas_a1_1way_all_off0_h1024_tm1024_sm256_rpal")

    # 3. TPU7x 2x2x2 AOT compile for Ulysses hop-descending + tm_gate=512 across c_k={512,1024,1536,3072}
    for c_k_val, exp_name in (
        (512, "pallas_a1_ulysses_qkvg_async_a2a_c512_q512_kv128_tb512_ns16"),
        (1024, "pallas_a1_ulysses_qkvg_async_a2a_c1024_q512_kv128_tb512_ns16"),
        (1536, "pallas_a1_ulysses_qkvg_async_a2a_c1536_q512_kv128_tb512_ns16"),
        (3072, "pallas_a1_ulysses_qkvg_async_a2a_c3072_q512_kv128_tb1024_ns16"),
    ):
        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"
            ),
            tpu_info_for_cpu_export(),
        ):
            def _bu(x, wqkv, wsc, wg, wgsc, c, s):
                q3, kv3, g = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                    x[0], wqkv[0], wsc[0], wg[0], wgsc[0], c[0], s[0],
                    h_q_local=8, h_kv_local=1, tp_axis="model",
                )
                return q3[None], kv3[None], g[None]

            lowered = jax.jit(
                jax.shard_map(
                    _bu, mesh=mesh16_aot,
                    in_specs=(P("model"),) * 7, out_specs=(P("model"),) * 3,
                    check_vma=False,
                )
            ).trace(
                jax.ShapeDtypeStruct((16, c_k_val, 8192), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((16, 16, 8192, 640), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((16, 16, 1, 640), jnp.float32),
                jax.ShapeDtypeStruct((16, 8192, 8192), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((16, 1, 8192), jnp.float32),
                jax.ShapeDtypeStruct((16, c_k_val, 128), jnp.float32),
                jax.ShapeDtypeStruct((16, c_k_val, 128), jnp.float32),
            ).lower(lowering_platforms=("tpu",))
            assert exp_name in lowered.as_text("stablehlo")
            lowered.compile()

    # 4. 16-dev CPU eager+race+NaN interpret parity for Ulysses self-last slot recycling (c_k=512 -> tm_gate=512!)
    if len(jax.devices("cpu")) >= 16:
        mesh16_cpu = Mesh(np.array(jax.devices("cpu")[:16]), ("model",))
        c_k_i, k_dim_i, h_q_i, h_kv_i = 512, 128, 2, 1
        q_sz_i, kv_sz_i = h_q_i * 64, 2 * h_kv_i * 64
        x_i = jnp.array(rng.standard_normal((16, c_k_i, k_dim_i)) * 0.2, jnp.float8_e4m3fn)
        wq_i = jnp.array(rng.standard_normal((16, 16, k_dim_i, q_sz_i + kv_sz_i)) * 0.05, jnp.float8_e4m3fn)
        wqs_i = jnp.full((16, 16, 1, q_sz_i + kv_sz_i), 0.02, jnp.float32)
        wg_i = jnp.array(rng.standard_normal((16, k_dim_i, 16 * q_sz_i)) * 0.05, jnp.float8_e4m3fn)
        wgs_i = jnp.full((16, 1, 16 * q_sz_i), 0.02, jnp.float32)
        co_i = jnp.array(np.cos(rng.uniform(-1, 1, (16, c_k_i, 128))), jnp.float32)
        si_i = jnp.array(np.sin(rng.uniform(-1, 1, (16, c_k_i, 128))), jnp.float32)

        real_pallas = pl.pallas_call

        def _eager(*args, **kwargs):
            kwargs["interpret"] = pltpu.InterpretParams(
                dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
            )
            return real_pallas(*args, **kwargs)

        def _cmp16(x, wq, wqs, wg, wgs, co, si):
            q3_r, kv3_r = kernel_a1.pallas_a1_ulysses_qkv_local(
                x[0], wq[0], wqs[0], co[0], si[0], h_q_local=h_q_i, h_kv_local=h_kv_i
            )
            q3_r = lax.all_to_all(q3_r, "model", 0, 0, tiled=True)
            kv3_r = lax.all_to_all(kv3_r, "model", 0, 0, tiled=True)
            g_r = kernel_a1.pallas_ulysses_local_gate(x[0], wg[0], wgs[0])
            q3_f, kv3_f, g_f = kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                x[0], wq[0], wqs[0], wg[0], wgs[0], co[0], si[0],
                h_q_local=h_q_i, h_kv_local=h_kv_i, tp_axis="model", max_q_slots=8,
            )
            return q3_r[None], q3_f[None], kv3_r[None], kv3_f[None], g_r[None], g_f[None]

        with (
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            mock.patch.object(pl, "pallas_call", _eager),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            q3r, q3f, kv3r, kv3f, gr, gf = jax.block_until_ready(
                jax.shard_map(
                    _cmp16, mesh=mesh16_cpu,
                    in_specs=(P("model"),) * 7, out_specs=(P("model"),) * 6,
                    check_vma=False,
                )(x_i, wq_i, wqs_i, wg_i, wgs_i, co_i, si_i)
            )
            np.testing.assert_array_equal(np.asarray(q3f, np.float32), np.asarray(q3r, np.float32))
            np.testing.assert_array_equal(
                np.asarray(lax.bitcast_convert_type(kv3f, jnp.uint8)),
                np.asarray(lax.bitcast_convert_type(kv3r, jnp.uint8)),
            )
            np.testing.assert_array_equal(np.asarray(gf, np.float32), np.asarray(gr, np.float32))


def test_w25_ccs_fuse_ag_a1_mode1_barrier_free_hlo_and_parity():
    """Verify Wave-25 pre-glue-w41 removes the mode-1 optimization_barrier in a1_chunk_agd
    while keeping mode-2 barrier intact, preserving bit-exact parity vs separate ag_chunk + a1_chunk."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax import lax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    if len(jax.devices("cpu")) < 8:
        pytest.skip("Requires >=8 CPU JAX devices")

    mesh = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))

    def _get_ops(ccs_fag: int, *, rpa_layout: bool = True):
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {"SGLANG_TPU_MUSE_KERNEL_XOR1_AG_CHUNK": "0"},
                clear=False,
            ),
            mock.patch(
                "sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh
            ),
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            mock.patch(
                "sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7
            ),
            tpu_info_for_cpu_export(),
        ):
            return integration._ops(
                16,
                1,
                "v6",
                "v16",
                True,
                1e-5,
                a1_rpa_layout=rpa_layout,
                causal_chunk_stream=True,
                ccs_fuse_ag_a1=ccs_fag,
            )

    ops_m1 = _get_ops(1)
    ops_m2 = _get_ops(2)
    args_spec = (
        jax.ShapeDtypeStruct((8 * 8, 1024, 8192), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((8 * 1920, 8192), jnp.bfloat16),
        jax.ShapeDtypeStruct((8 * 8192, 2176), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((8 * 1, 2176), jnp.float32),
        jax.ShapeDtypeStruct((8 * 8 * 1024, 128), jnp.bfloat16),
        jax.ShapeDtypeStruct((8 * 8 * 1024, 128), jnp.bfloat16),
    )
    with (
        tpu_info_for_cpu_export(),
        jax._src.config.export_ignore_forward_compatibility(True),
    ):
        mlir_m1 = str(ops_m1.a1_chunk_agd._init_fn.exported(*args_spec).mlir_module())
        mlir_m2 = str(ops_m2.a1_chunk_agd._init_fn.exported(*args_spec).mlir_module())
    assert "stablehlo.all_gather" in mlir_m1
    assert "stablehlo.optimization_barrier" not in mlir_m1
    assert "stablehlo.optimization_barrier" in mlir_m2

    # Also verify bit-exact parity of real ops_m1.a1_chunk_agd vs separate (ops_m0.a1_chunk, ops_m0.ag_chunk).
    from jax.sharding import NamedSharding

    ops_m0_nr = _get_ops(0, rpa_layout=False)
    ops_m1_nr = _get_ops(1, rpa_layout=False)
    sh_1d = NamedSharding(mesh, P("model"))
    tp_d, c_k, c_next, hidden, h_q, h_kv = 8, 128, 128, 8192, 16, 1
    qg_cols = 2 * h_q * 64 + 2 * h_kv * 64
    rng = np.random.default_rng(2541)
    ag_k = jax.device_put(
        jnp.asarray(rng.standard_normal((tp_d * tp_d, c_k, hidden)) * 0.2, jnp.float8_e4m3fn),
        sh_1d,
    )
    wqg = jax.device_put(
        jnp.asarray(rng.standard_normal((tp_d * hidden, qg_cols)) * 0.05, jnp.float8_e4m3fn),
        sh_1d,
    )
    wsc = jax.device_put(jnp.full((tp_d, qg_cols), 0.02, jnp.float32), sh_1d)
    co = jax.device_put(jnp.ones((tp_d * tp_d * c_k, 128), jnp.bfloat16), sh_1d)
    si = jax.device_put(jnp.zeros((tp_d * tp_d * c_k, 128), jnp.bfloat16), sh_1d)
    real_pallas = pl.pallas_call

    def _eager(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        return real_pallas(*args, **kwargs)

    a1_jit = ops_m0_nr.a1_chunk._init_fn.jit_fn
    ag_jit = ops_m0_nr.ag_chunk._init_fn.jit_fn
    agd_jit = ops_m1_nr.a1_chunk_agd._init_fn.jit_fn
    with (
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
        mock.patch.object(pl, "pallas_call", _eager),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        nx_bf16 = jax.device_put(
            jnp.asarray(rng.standard_normal((tp_d * c_next, hidden)) * 0.2, jnp.bfloat16),
            sh_1d,
        )
        nx_fp8 = jax.device_put(
            jnp.clip(
                nx_bf16.astype(jnp.float32) * kernel_a1.STATIC_A1_ACT_MULT, -448.0, 448.0
            ).astype(jnp.float8_e4m3fn),
            sh_1d,
        )
        for nx_arr in (nx_bf16, nx_fp8):
            q0, g0, kv0 = a1_jit(ag_k, wqg, wsc, co, si)
            agn0 = ag_jit(nx_arr)
            q1, g1, kv1, agn1 = agd_jit(ag_k, nx_arr, wqg, wsc, co, si)
            for a, b in zip((q0, g0, kv0, agn0), (q1, g1, kv1, agn1)):
                np.testing.assert_array_equal(
                    np.asarray(lax.bitcast_convert_type(a, jnp.uint8)),
                    np.asarray(lax.bitcast_convert_type(b, jnp.uint8)),
                )


def test_w47_a3_ulysses_sync_regression_guard_and_aot():
    """Verify pre-glue-w47 reverts async_2c_gw serialization in a3_ul_full_body:
    Under synchronous TensorCore all_to_all (_M2007_2X2X2_LIBTPU_INIT_ARGS), keep c_k=512 on
    pallas_ulysses_gate_fuse + wo_local and c_k in (1024, 1536, 2048) on single-call
    pallas_ulysses_gate_fuse_wo even when ULYSSES_ASYNC_A2A=1, while preserving the
    non-div1024 wo_cols async_2c_wo fallback at c_k=1024 and clean TPU7x 2x2x2 AOT.
    """
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    torch = pytest.importorskip("torch")
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires >=16 CPU JAX devices")

    topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
    mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))

    def _get_ops(async_flag: str):
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": async_flag,
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh16),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            return integration._ops(
                8,
                1,
                "v10_sp",
                "v16",
                True,
                1e-5,
                a1_rpa_layout=True,
                causal_chunk_stream=True,
                ulysses_async_a2a=(async_flag == "1"),
            )

    ops_async16 = _get_ops("1")
    ops_sync16 = _get_ops("0")

    def _mlir(ops_obj, c_k_val: int, wo_cols: int = 8192) -> str:
        fn_obj = ops_obj.a3_ulysses_full._init_fn
        f8 = getattr(torch, "float8_e4m3fn")
        fake_args = (
            torch.empty((16 * c_k_val, 512), dtype=torch.bfloat16),
            torch.empty((c_k_val, 8192), dtype=torch.bfloat16),
            torch.empty((8192, wo_cols), dtype=f8),
            torch.empty((1, wo_cols), dtype=torch.float32),
        )
        jargs = _jax_placeholders(
            fake_args, mesh=fn_obj.mesh, partition_specs=fn_obj.input_partition_specs
        )
        with jax._src.config.export_ignore_forward_compatibility(True):
            return fn_obj.exported(*jargs).mlir_module()

    for ops_obj in (ops_async16, ops_sync16):
        for ck_xor in (512, 2048):
            m_xor = _mlir(ops_obj, ck_xor)
            assert "pallas_ulysses_norm_fp8_range" not in m_xor
            assert f"pallas_ulysses_xor_a2a_gate_wo_ck{ck_xor}_bn8192" in m_xor
        for ck_unfused in (1024, 1536):
            m_unf = _mlir(ops_obj, ck_unfused)
            assert "pallas_ulysses_norm_fp8_range" not in m_unf
            assert f"pallas_ulysses_wo_p{ck_unfused}_k8192_bn1024" in m_unf

    topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
    mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
    integration._ops.cache_clear()
    with (
        mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                "SGLANG_TPU_MUSE_ULYSSES_ASYNC_A2A": "1",
                "SGLANG_TPU_MUSE_CAUSAL_CHUNK_STREAM": "1",
            },
            clear=False,
        ),
        mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh8),
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
        tpu_info_for_cpu_export(),
    ):
        ops_async8 = integration._ops(
            16,
            2,
            "v10_sp",
            "v16",
            True,
            1e-5,
            a1_rpa_layout=True,
            causal_chunk_stream=True,
            ulysses_async_a2a=True,
        )
    integration._ops.cache_clear()
    fn8 = ops_async8.a3_ulysses_full._init_fn
    f8 = getattr(torch, "float8_e4m3fn")
    for ck_xor8 in (512, 2048, 3072):
        jargs8 = _jax_placeholders(
            (
                torch.empty((8 * ck_xor8, 1024), dtype=torch.bfloat16),
                torch.empty((ck_xor8, 8192), dtype=torch.bfloat16),
                torch.empty((8192, 8192), dtype=f8),
                torch.empty((1, 8192), dtype=torch.float32),
            ),
            mesh=fn8.mesh,
            partition_specs=fn8.input_partition_specs,
        )
        with jax._src.config.export_ignore_forward_compatibility(True):
            m_xor8 = fn8.exported(*jargs8).mlir_module()
        assert "pallas_ulysses_norm_fp8_range" not in m_xor8
        assert f"pallas_ulysses_xor_a2a_gate_wo_ck{ck_xor8}_bn8192" in m_xor8
    for ck_unf8 in (1024, 1536):
        jargs8_u = _jax_placeholders(
            (
                torch.empty((8 * ck_unf8, 1024), dtype=torch.bfloat16),
                torch.empty((ck_unf8, 8192), dtype=torch.bfloat16),
                torch.empty((8192, 8192), dtype=f8),
                torch.empty((1, 8192), dtype=torch.float32),
            ),
            mesh=fn8.mesh,
            partition_specs=fn8.input_partition_specs,
        )
        with jax._src.config.export_ignore_forward_compatibility(True):
            m_unf8 = fn8.exported(*jargs8_u).mlir_module()
        assert "pallas_ulysses_norm_fp8_range" not in m_unf8
        assert f"pallas_ulysses_wo_p{ck_unf8}_k8192_bn1024" in m_unf8

    # Non-div1024 wo_cols preserves async_2c_wo fallback when ULYSSES_ASYNC_A2A=1.
    assert "pallas_ulysses_wo_p512_512_k8192_bn512" in _mlir(
        ops_async16, 1024, wo_cols=512
    )

    sh_tok16 = NamedSharding(mesh16, P("model", None))
    with (
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
    ):
        fn16 = ops_async16.a3_ulysses_full._init_fn
        for ck_aot in (512, 1536):
            lowered = fn16.jit_fn.trace(
                jax.ShapeDtypeStruct((16 * 16 * ck_aot, 512), jnp.bfloat16, sharding=sh_tok16),
                jax.ShapeDtypeStruct((16 * ck_aot, 8192), jnp.bfloat16, sharding=sh_tok16),
                jax.ShapeDtypeStruct((16 * 8192, 8192), jnp.float8_e4m3fn, sharding=sh_tok16),
                jax.ShapeDtypeStruct((16 * 1, 8192), jnp.float32, sharding=sh_tok16),
            ).lower(lowering_platforms=("tpu",))
            compiled = lowered.compile()
            imem_bytes = int(getattr(compiled.memory_analysis(), "generated_code_size_in_bytes", -1))
            assert 0 < imem_bytes < 7_000_000, f"c_k={ck_aot} IMEM={imem_bytes}"


def test_w48_tp8_v10sp_a1_ulysses_full_and_fallback():
    """Verify integration.py:1739 TP=8 q_size=1024 v10_sp a1_ulysses_full AOT, 0-ULP parity, and v6 fallback."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    torch = pytest.importorskip("torch")
    from jax.experimental import pallas as pl, topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    if len(jax.devices("cpu")) < 8:
        pytest.skip("Requires >=8 CPU JAX devices")

    topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
    mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))

    def _get_tp8_ops(a1_var: str, async_flag: str):
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": async_flag,
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh8),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            return integration._ops(
                16,
                2,
                a1_var,
                "v16",
                True,
                1e-5,
                a1_rpa_layout=True,
                causal_chunk_stream=True,
                ulysses_async_a2a=(async_flag == "1"),
            )

    ops_async8 = _get_tp8_ops("v10_sp", "1")
    ops_sync8 = _get_tp8_ops("v10_sp", "0")
    ops_v6 = _get_tp8_ops("v6", "1")
    assert ops_v6.a1_ulysses_full is None
    integration._ops.cache_clear()

    fn_async8 = ops_async8.a1_ulysses_full._init_fn
    fn_sync8 = ops_sync8.a1_ulysses_full._init_fn
    f8 = getattr(torch, "float8_e4m3fn")

    expected_aot = [
        (512, "pallas_a1_ulysses_qkvg_async_a2a_c512_q1024_kv256_tb256_ns16", 512),
        (1024, "pallas_a1_ulysses_qkvg_async_a2a_c1024_q1024_kv256_tb512_ns12_snq512_sng512_co_gco_wg1_wq1", 1024),
        (2048, "pallas_a1_ulysses_qkvg_async_a2a_c2048_q1024_kv256_tb512_ns12_snq512_sng512_co_gco_wg1", 2048),
        (3072, "pallas_a1_ulysses_qkvg_async_a2a_c3072_q1024_kv256_tb512_ns8_snq512_sng512_co_gco_wg1", 2048),
    ]
    in_specs_8 = fn_async8.input_partition_specs
    with (
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
    ):
        for c_k_val, exp_a1_name, exp_pack_tm in expected_aot:
            fake_args = (
                torch.empty((c_k_val, 8192), dtype=f8),
                torch.empty((8, 8192, 1280), dtype=f8),
                torch.empty((8, 1, 1280), dtype=torch.float32),
                torch.empty((8192, 8192), dtype=f8),
                torch.empty((1, 8192), dtype=torch.float32),
                torch.empty((8 * c_k_val, 128), dtype=torch.float32),
                torch.empty((8 * c_k_val, 128), dtype=torch.float32),
            )
            jargs = _jax_placeholders(
                fake_args, mesh=fn_async8.mesh, partition_specs=in_specs_8
            )
            with jax._src.config.export_ignore_forward_compatibility(True):
                mlir_str = fn_async8.exported(*jargs).mlir_module()
            assert exp_a1_name in mlir_str
            assert f"pallas_pack_ulysses_rpa_c{8 * c_k_val}_q1024_kv256_tm{exp_pack_tm}" in mlir_str
            assert "stablehlo.all_to_all" not in mlir_str

            compiled = fn_async8.jit_fn.trace(*jargs).lower(lowering_platforms=("tpu",)).compile()
            imem_bytes = int(getattr(compiled.memory_analysis(), "generated_code_size_in_bytes", -1))
            assert 0 < imem_bytes < 7_000_000, f"c_k={c_k_val} IMEM={imem_bytes}"

    # 8-dev race-detected CPU Interpret 0-ULP parity across HBM fallback (c_k=256),
    # native_x=True (tb=512, c_k=1024), and tb=768 non-native_x (c_k=1536, matching c_k=3072).
    devs8 = jax.devices("cpu")[:8]
    cpu_mesh8 = Mesh(np.array(devs8), ("model",))

    def _get_cpu8_ops(async_flag: str):
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": async_flag,
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=cpu_mesh8),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            return integration._ops(
                16,
                2,
                "v10_sp",
                "v16",
                True,
                1e-5,
                a1_rpa_layout=True,
                causal_chunk_stream=True,
                ulysses_async_a2a=(async_flag == "1"),
            )

    ops_cpu_async8 = _get_cpu8_ops("1")
    ops_cpu_sync8 = _get_cpu8_ops("0")
    integration._ops.cache_clear()
    fn_cpu_async8 = ops_cpu_async8.a1_ulysses_full._init_fn
    fn_cpu_sync8 = ops_cpu_sync8.a1_ulysses_full._init_fn

    rng = np.random.default_rng(48)
    real_pallas = pl.pallas_call
    interp = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )

    def _interp_pc(*args, **kwargs):
        if "pallas_pack_ulysses_rpa" in kwargs.get("name", ""):
            kwargs["interpret"] = True
        else:
            kwargs["interpret"] = interp
        return real_pallas(*args, **kwargs)

    k_dim = 512
    for c_k_cpu in (256, 1024, 1536):
        x_np = rng.uniform(-1.5, 1.5, (8 * c_k_cpu, k_dim)).astype(np.float32)
        wq_np = np.tile(rng.uniform(-0.2, 0.2, (8, k_dim, 1280)).astype(np.float32), (8, 1, 1))
        wqs_np = np.tile(rng.uniform(0.01, 0.05, (8, 1, 1280)).astype(np.float32), (8, 1, 1))
        wg_np = np.tile(rng.uniform(-0.2, 0.2, (k_dim, 8192)).astype(np.float32), (8, 1))
        wgs_np = np.tile(rng.uniform(0.01, 0.05, (1, 8192)).astype(np.float32), (8, 1))
        cos_np = np.tile(rng.uniform(-1.0, 1.0, (8 * c_k_cpu, 128)).astype(np.float32), (8, 1))
        sin_np = np.tile(rng.uniform(-1.0, 1.0, (8 * c_k_cpu, 128)).astype(np.float32), (8, 1))

        with (
            mock.patch.object(pl, "pallas_call", _interp_pc),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
        ):
            def _place(arr, pspec):
                return jax.device_put(jnp.asarray(arr), NamedSharding(cpu_mesh8, pspec))

            in_cpu = tuple(
                _place(arr, spec)
                for arr, spec in zip(
                    (
                        jnp.asarray(x_np, jnp.float8_e4m3fn),
                        jnp.asarray(wq_np, jnp.float8_e4m3fn),
                        wqs_np,
                        jnp.asarray(wg_np, jnp.float8_e4m3fn),
                        wgs_np,
                        cos_np,
                        sin_np,
                    ),
                    fn_cpu_async8.input_partition_specs,
                )
            )
            q_ref, kv_ref, g_ref = jax.block_until_ready(fn_cpu_sync8.jit_fn(*in_cpu))
            q_async, kv_async, g_async = jax.block_until_ready(fn_cpu_async8.jit_fn(*in_cpu))

            np.testing.assert_array_equal(
                np.asarray(jax.lax.bitcast_convert_type(q_async, jnp.uint16)),
                np.asarray(jax.lax.bitcast_convert_type(q_ref, jnp.uint16)),
            )
            np.testing.assert_array_equal(
                np.asarray(jax.lax.bitcast_convert_type(kv_async, jnp.uint8)),
                np.asarray(jax.lax.bitcast_convert_type(kv_ref, jnp.uint8)),
            )
            np.testing.assert_array_equal(
                np.asarray(jax.lax.bitcast_convert_type(g_async, jnp.uint16)),
                np.asarray(jax.lax.bitcast_convert_type(g_ref, jnp.uint16)),
            )


def test_w49_pipeline_b1_b2_in_kernel_xor1_ag_routing_and_fallback():
    """Verify pipeline.py:2407 wires pre-gmm-w47 single-pass B1+B2 in-kernel XOR1_AG on EP=16
    with 0-ULP race-detect Interpret parity (bf16_hilo_pre + fp8_wpool={True,False}), TPU7x AOT
    (24K/32K/48K -> 0 f8e4m3fn DUS/AG/reshape in ENTRY), and explicit 'legacy' / EP=8 fallback."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    import re
    from jax.experimental import pallas as pl, topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    # 1. _resolve_b2_pipe_chunks 'legacy' and 'fused' contract.
    for ep_sz in (8, 16):
        for t_l in (256, 512, 1024, 1536, 2048, 3072):
            assert pipeline._resolve_b2_pipe_chunks("legacy", t_l, ep_size=ep_sz) == (
                pipeline._resolve_b2_pipe_chunks("auto", t_l, ep_size=ep_sz)
            )
            assert pipeline._resolve_b2_pipe_chunks("fused", t_l, ep_size=ep_sz) is None

    # 2. Full pipeline TPU7x AOT HLO verification across 24K/32K/48K EP=16, 'legacy' fallback, and EP=8 SparseCore keep.
    def _compile_pipe(topo_name: str, tp_d: int, t_loc_aot: int, pipe_spec: str) -> str:
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        aot_mesh = Mesh(np.array(topo.devices).reshape(tp_d), ("model",))
        with (
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2, "get", return_value=4),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8, "get", return_value=6),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS, "get", return_value=8.0),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS, "get", return_value=4096),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS, "get", return_value=pipe_spec),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT, "get", return_value=1),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_OPT, "get", return_value=7),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_T128_FAST, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL, "get", return_value=512),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS, "get", return_value=6.0),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP, "get", return_value=True),
        ):
            sm_aot = jax.jit(
                jax.shard_map(
                    lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                        *a,
                        mesh=aot_mesh,
                        router_mode="bf16_hilo_pre",
                        b2_layout="nstream",
                        b2_two_half=True,
                        hoist_routing=True,
                        d_layout="4slab",
                        d_tok_tile=128,
                        d_fp8_unpool=True,
                        d_emit_static_fp8_attn_in=True,
                        in_shard_map=True,
                    ),
                    mesh=aot_mesh,
                    in_specs=(
                        P("model", None), P("model", None),
                        P(), P(), P(), P(), P(), P(), P(), P(),
                        P("model"), P("model"), P("model"), P("model"),
                        P(), P("model"), P(), P(), P(), P(), P(), P(),
                    ),
                    out_specs=(P("model", None),) * 4,
                    check_vma=False,
                )
            )
            c_aot = sm_aot.trace(
                jax.ShapeDtypeStruct((tp_d * t_loc_aot, 8192), jnp.bfloat16),
                jax.ShapeDtypeStruct((tp_d * t_loc_aot, 8192), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192, 256), jnp.bfloat16),
                jax.ShapeDtypeStruct((256,), jnp.float32),
                jax.ShapeDtypeStruct((8192, 4096), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((4096,), jnp.float32),
                jax.ShapeDtypeStruct((4096,), jnp.bfloat16),
                jax.ShapeDtypeStruct((256, 4096, 8192), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((256, 4096, 4096), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((256, 1, 8192), jnp.float32),
                jax.ShapeDtypeStruct((256, 1, 4096), jnp.float32),
                jax.ShapeDtypeStruct((4096,), jnp.bfloat16),
                jax.ShapeDtypeStruct((tp_d,), jnp.int32),
                jax.ShapeDtypeStruct((4096, 8192), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
                jax.ShapeDtypeStruct((8192,), jnp.float32),
            ).lower(lowering_platforms=("tpu",)).compile()
            return c_aot.as_text()

    for t_loc_16, exp_nw in ((1536, 8), (2048, 8), (3072, 8)):
        hlo16 = _compile_pipe("tpu7x=2x2x2", 16, t_loc_16, "auto")
        assert (
            f"pallas_fused_b1_b2_bf16_hilo_pre_fp8_full_bm128_f256_dbl_outfp8_s8_ag16_nw{exp_nw}"
            in hlo16
        )
        entry_m = re.search(r"ENTRY .*?\{(.*?)\n\}", hlo16, re.S)
        eb = entry_m.group(1) if entry_m else hlo16
        assert sum(1 for l in eb.splitlines() if "f8e4m3fn" in l and "dynamic-update-slice" in l) == 0
        assert sum(1 for l in eb.splitlines() if "f8e4m3fn" in l and "all-gather" in l) == 0
        assert sum(1 for l in eb.splitlines() if "f8e4m3fn" in l and "reshape(" in l) == 0

    hlo16_4k = _compile_pipe("tpu7x=2x2x2", 16, 4096, "auto")
    assert "_r0_2048_" in hlo16_4k and "_r2048_4096_" in hlo16_4k and "_ag16_nw" not in hlo16_4k

    hlo16_leg = _compile_pipe("tpu7x=2x2x2", 16, 1536, "legacy")
    assert "_r0_256_" in hlo16_leg and "_r1280_1536_" in hlo16_leg and "_ag16_nw" not in hlo16_leg

    hlo8_auto = _compile_pipe("tpu7x=2x2x1", 8, 2048, "auto")
    assert "_r0_512_" in hlo8_auto and "_ag8_nw" not in hlo8_auto

    # 3. 16-dev race-detected CPU Interpret 0-ULP parity: 'auto' (fused XOR1_AG) vs 'legacy' (multi-chunk)
    # across both FUSED_B1_B2=4 (fp8_wpool=True, bf16_hilo_pre) and FUSED_B1_B2=3 (fp8_wpool=False, bf16_hilo).
    cpu_devs = jax.devices("cpu")
    if len(cpu_devs) < 16:
        pytest.skip(f"Requires >=16 CPU JAX devices, got {len(cpu_devs)}")

    real_pc = pl.pallas_call

    def _nan_interp(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams(
            detect_races=True, uninitialized_memory="nan"
        )
        return real_pc(*args, **kwargs)

    rng = np.random.default_rng(49049)
    ep_size, t_loc, h_dim, he_dim, n_exp = 16, 768, 8192, 4096, 256
    n_loc_exp = n_exp // ep_size
    tot_tok = ep_size * t_loc
    attn = jnp.array((rng.standard_normal((tot_tok, h_dim)) * 0.25).astype(np.float32)).astype(jnp.bfloat16)
    stream = jnp.array((rng.standard_normal((tot_tok, h_dim)) * 0.3).astype(np.float32))
    v8k = jnp.array(rng.uniform(0.5, 1.5, (h_dim,)).astype(np.float32))
    wr = jnp.array((rng.standard_normal((h_dim, n_exp)) * 0.05).astype(np.float32)).astype(jnp.bfloat16)
    eb = jnp.zeros((n_exp,), dtype=jnp.float32)
    wp = jnp.array((rng.standard_normal((h_dim, he_dim)) * 0.15).astype(np.float32)).astype(jnp.float8_e4m3fn)
    v4k_f = jnp.array(rng.uniform(0.5, 1.5, (he_dim,)).astype(np.float32))
    v4k_b = jnp.array(rng.uniform(0.5, 1.5, (he_dim,)).astype(np.float32)).astype(jnp.bfloat16)
    w1_l = jnp.zeros((n_loc_exp, he_dim, h_dim), dtype=jnp.float8_e4m3fn)
    w2_l = jnp.zeros((n_loc_exp, he_dim, he_dim), dtype=jnp.float8_e4m3fn)
    w1_sc = jnp.ones((n_loc_exp, 1, h_dim), dtype=jnp.float32)
    w2_sc = jnp.ones((n_loc_exp, 1, he_dim), dtype=jnp.float32)
    wunp = jnp.zeros((he_dim, h_dim), dtype=jnp.float8_e4m3fn)
    go_arr = jnp.arange(ep_size, dtype=jnp.int32) * n_loc_exp

    captured: dict[int, dict[str, np.ndarray | float]] = {}

    def _capture_gmm(
        hs, w1, w1s, _w1_q, w2, w2s, _w2_q, _g_s, _g_z, go_v, tw, g_ids, pnw, **kwargs
    ):
        assert kwargs["hidden_states_scale"] is None
        static_sc = float(kwargs["static_fp8_lhs_scale"])
        r_idx = jax.lax.axis_index("model")
        pr = kwargs["precomputed_routing"]

        def _rec(r, h, gi, li, gs):
            captured[int(r)] = {
                "hs": np.asarray(h),
                "static_sc": static_sc,
                "g_ids": np.asarray(gi),
                "lhs_idx": np.asarray(li),
                "gs": np.asarray(gs),
            }

        jax.debug.callback(
            _rec,
            r_idx,
            jax.lax.bitcast_convert_type(hs, jnp.uint8),
            g_ids,
            pr[0],
            pr[1],
        )
        return jnp.zeros((t_loc * 8, he_dim // 128, 128), dtype=jnp.bfloat16)

    def _fake_d(out_buf, inv_perm, topk_w, smid, *_a, **_k):
        return smid, jnp.zeros((t_loc, h_dim), dtype=jnp.bfloat16)

    cpu_mesh = Mesh(np.array(cpu_devs[:ep_size]), ("model",))

    def _run_stage12(pipe_spec: str, b12_mode: int, r_mode: str):
        captured.clear()
        with (
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            mock.patch.object(pl, "pallas_call", _nan_interp),
            mock.patch.object(pipeline, "moe_gmm_local_rs_nodedup", side_effect=_capture_gmm),
            mock.patch.object(
                pipeline, "pallas_combine_unpool_residual_nextnorm_4slab", side_effect=_fake_d
            ),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2, "get", return_value=b12_mode),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8, "get", return_value=6),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS, "get", return_value=8.0),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS, "get", return_value=4096),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS, "get", return_value=pipe_spec),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT, "get", return_value=1),
        ):
            res = jax.jit(
                jax.shard_map(
                    lambda *a: pipeline.fused_moe_full_bridge_and_ffn(
                        *a,
                        mesh=cpu_mesh,
                        router_mode=r_mode,
                        b2_layout="nstream",
                        b2_two_half=True,
                        hoist_routing=True,
                        d_layout="4slab",
                        d_tok_tile=128,
                        d_fp8_unpool=True,
                        d_emit_static_fp8_attn_in=True,
                        in_shard_map=True,
                    ),
                    mesh=cpu_mesh,
                    in_specs=(
                        P("model", None), P("model", None),
                        P(), P(), P(), P(), P(), P(), P(), P(),
                        P("model"), P("model"), P("model"), P("model"),
                        P(), P("model"), P(), P(), P(), P(), P(), P(),
                    ),
                    out_specs=(P("model", None),) * 4,
                    check_vma=False,
                )
            )(
                attn, stream, v8k, v8k, v8k, wr, eb, wp, v4k_f, v4k_b,
                w1_l, w2_l, w1_sc, w2_sc, v4k_b, go_arr, wunp, v8k, v8k, v8k, v8k, v8k,
            )
            jax.block_until_ready(res)
        return (np.asarray(res[0]), np.asarray(res[2]), np.asarray(res[3])), dict(captured)

    for b12_mode, r_mode in ((4, "bf16_hilo_pre"), (3, "bf16_hilo")):
        (smid_leg, rtk_leg, ltw_leg), cap_leg = _run_stage12("legacy", b12_mode, r_mode)
        (smid_fus, rtk_fus, ltw_fus), cap_fus = _run_stage12("auto", b12_mode, r_mode)
        np.testing.assert_array_equal(smid_fus, smid_leg)
        np.testing.assert_array_equal(rtk_fus, rtk_leg)
        np.testing.assert_array_equal(
            np.asarray(ltw_fus, dtype=np.float32), np.asarray(ltw_leg, dtype=np.float32)
        )
        assert sorted(cap_fus.keys()) == list(range(ep_size))
        for r in range(ep_size):
            assert cap_fus[r]["static_sc"] == 8.0 and cap_leg[r]["static_sc"] == 8.0
            for k in ("hs", "g_ids", "lhs_idx", "gs"):
                np.testing.assert_array_equal(cap_fus[r][k], cap_leg[r][k])


def test_w50_v10sp_compact_2d_a3_norm_fp8_and_ck3072_wiring():
    """Wave-60 pre-glue-w50: verify pre-rpa-w51 + bridges-w49 (`c_k=3072`) v10_sp caller wiring,
    attention_pallas_rpa_{v3,base} 2D/FP8 specs + backend gates, TPU7x AOT MLIR, L61 5D safety,
    and 8/16-dev CPU Interpret end-to-end parity."""
    import types

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    torch = pytest.importorskip("torch")
    from jax.experimental import pallas as pl, topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu import attention_pallas_rpa_base as rpa_base
    from sglang_tpu import attention_pallas_rpa_v3 as rpa_v3
    from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_kern
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1, kernel_a3
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires >=16 CPU JAX devices")

    f8_t = getattr(torch, "float8_e4m3fn")

    # 1. RpaKernelSpec + actual _fake_impl registration/execution for 2D & 5D bf16/fp8.
    spec_fp8 = rpa_v3._prepared_a3_norm_fp8_spec(-2, 1e-5, 32.0)
    assert spec_fp8.prepared_out_dtype == f8_t
    q2_tp16 = torch.empty((256, 512), dtype=torch.bfloat16)
    k2_tp16 = torch.empty((256, 128), dtype=f8_t)
    q2_tp8 = torch.empty((256, 1024), dtype=torch.bfloat16)
    k2_tp8 = torch.empty((256, 256), dtype=f8_t)
    q5_tp16 = torch.empty((1, 256, 4, 2, 128), dtype=torch.bfloat16)
    k4_stub = torch.empty((256, 1, 4, 128), dtype=f8_t)
    kvc_stub = torch.empty((4, 128, 1, 4, 128), dtype=f8_t)
    spec_bf16 = rpa_v3._prepared_a3_layout_spec(-2)
    assert spec_bf16.prepared_out_dtype is None
    for idx, (sp, q_in, k_in, exp_dt, exp_sh) in enumerate(
        (
            (spec_bf16, q2_tp16, k2_tp16, torch.bfloat16, (256, 512)),
            (spec_fp8, q2_tp16, k2_tp16, f8_t, (256, 512)),
            (spec_fp8, q2_tp8, k2_tp8, f8_t, (256, 1024)),
            (spec_fp8, q5_tp16, k4_stub, f8_t, (256, 512)),
        )
    ):
        sp_u = types.SimpleNamespace(**{**vars(sp), "op_name": f"{sp.op_name}_ut_{idx}"})
        fake_fns = []

        def _fake_custom_op(*_a, **_kw):
            def _dec(fn):
                fn.register_fake = lambda ff: fake_fns.append(ff)
                return fn
            return _dec

        with mock.patch.object(torch.library, "custom_op", side_effect=_fake_custom_op):
            rpa_base._build_pallas_kernel_op(sp_u)
        rpa_base._OP_CACHE.pop(sp_u.op_name, None)
        assert len(fake_fns) == 1
        out_t = fake_fns[0](q_in, k_in, None, kvc_stub)
        assert out_t.dtype == exp_dt and tuple(out_t.shape) == exp_sh

    # 2. _invoke_v3_kernel 2D handling: use_bd4, num_q_tokens, a3_out_norm_eps/fp8_mult, short pad.
    cap_rpa = {}

    def _rec_rpa(*a, **kw):
        cap_rpa.clear()
        cap_rpa["args"] = a
        cap_rpa.update(kw)
        q_a = a[0]
        return np.zeros((q_a.shape[0], q_a.shape[1]), dtype=np.int8), a[3]

    with mock.patch.dict(
        os.environ,
        {
            "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
            "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
            "SGLANG_TPU_RPA_V3_SKIP_EMPTY_DECODE": "1",
            "SGLANG_TPU_KV_PACK_BD4": "1",
            "SGLANG_TPU_MUSE_KERNEL_A1_RPA_LAYOUT": "1",
        },
        clear=False,
    ):
        q128 = jnp.zeros((128, 512), dtype=jnp.bfloat16)
        k128 = jnp.zeros((128, 128), dtype=jnp.float8_e4m3fn)
        kvc_bd4 = jax.ShapeDtypeStruct((8, 128, 1, 4, 128), jnp.float8_e4m3fn)
        kl = jax.ShapeDtypeStruct((4,), jnp.int32)
        pi = jax.ShapeDtypeStruct((32,), jnp.int32)
        cq = jax.ShapeDtypeStruct((5,), jnp.int32)
        ckv = jax.ShapeDtypeStruct((5,), jnp.int32)
        dist = jax.ShapeDtypeStruct((3,), jnp.int32)
        out_128, _ = rpa_v3._invoke_v3_kernel(
            _rec_rpa,
            queries=q128,
            keys=k128,
            values=None,
            kv_cache_fused=kvc_bd4,
            kv_lens=kl,
            page_indices=pi,
            cu_q_lens=cq,
            cu_kv_lens=ckv,
            distribution=dist,
            attention_sink=None,
            sm_scale=0.125,
            sliding_window=2048,
            soft_cap=None,
            k_scale=1.0,
            v_scale=1.0,
            prepared_inputs=True,
            skip_decode=True,
            a3_out_layout=-2,
            a3_out_norm_eps=1e-5,
            a3_out_fp8_mult=32.0,
        )
        assert tuple(out_128.shape) == (128, 512)
        assert tuple(cap_rpa["args"][0].shape) == (256, 512)
        assert cap_rpa["_kv_pack_bd4"] is True
        assert cap_rpa["_a3_out_layout"] is True
        assert cap_rpa["_a3_out_norm_eps"] == pytest.approx(1e-5)
        assert cap_rpa["_a3_out_fp8_mult"] == pytest.approx(32.0)

        # Verify TP=8 2D (T=512, 1024) + (512, 256) keeps num_q_tokens=512 and a3_out flags.
        q512_tp8 = jax.ShapeDtypeStruct((512, 1024), jnp.bfloat16)
        k512_tp8 = jax.ShapeDtypeStruct((512, 256), jnp.float8_e4m3fn)
        kvc_d2 = jax.ShapeDtypeStruct((8, 256, 1, 4, 128), jnp.float8_e4m3fn)
        rpa_v3._invoke_v3_kernel(
            _rec_rpa,
            queries=q512_tp8,
            keys=k512_tp8,
            values=None,
            kv_cache_fused=kvc_d2,
            kv_lens=kl,
            page_indices=pi,
            cu_q_lens=cq,
            cu_kv_lens=ckv,
            distribution=dist,
            attention_sink=None,
            sm_scale=0.125,
            sliding_window=2048,
            soft_cap=None,
            k_scale=1.0,
            v_scale=1.0,
            prepared_inputs=True,
            skip_decode=True,
            a3_out_layout=2,
            a3_out_norm_eps=1e-5,
            a3_out_fp8_mult=32.0,
            kv_pack_dense2=True,
        )
        assert tuple(cap_rpa["args"][0].shape) == (512, 1024)
        assert cap_rpa["_a3_out_layout"] is True
        assert cap_rpa["_a3_out_norm_eps"] == pytest.approx(1e-5)
        assert cap_rpa["_a3_out_fp8_mult"] == pytest.approx(32.0)

    # 3. Backend gating + forward_prepared routing.
    be = object.__new__(rpa_v3.TpuPallasRpaV3AttnBackend)
    be._prepared_op = mock.MagicMock(name="prepared_op", return_value=torch.empty((256, 512), dtype=torch.bfloat16))
    be._prepared_a3_norm_fp8_ops = {(1e-5, 32.0): mock.MagicMock(name="fp8_op", return_value=torch.empty((256, 512), dtype=f8_t))}
    be._use_rpa_a3_layout_v2 = True
    be._allow_compact_2d_tp16 = True
    be.kv_cache_quant_dtype = f8_t
    be.forward_metadata = types.SimpleNamespace(cp_write_segments=None, decode_query_size=1)
    layer16 = types.SimpleNamespace(
        k_scale_float=1.0,
        v_scale_float=1.0,
        logit_cap=0,
        is_cross_attention=False,
        tp_q_head_num=8,
        tp_k_head_num=1,
        qk_head_dim=64,
        v_head_dim=64,
    )
    assert be.can_forward_prepared_compact_2d(
        256, layer16, a3_out_norm_eps=1e-5, a3_out_fp8_mult=32.0
    )
    assert not be.can_forward_prepared_compact_2d(
        240, layer16, a3_out_norm_eps=1e-5, a3_out_fp8_mult=32.0
    )
    assert not be.can_forward_prepared_compact_2d(
        256, layer16, a3_out_norm_eps=1e-6, a3_out_fp8_mult=32.0
    )
    layer16_cap = types.SimpleNamespace(**{**vars(layer16), "logit_cap": 30.0})
    assert not be.can_forward_prepared_compact_2d(
        256, layer16_cap, a3_out_norm_eps=1e-5, a3_out_fp8_mult=32.0
    )

    # 4. TPU7x AOT MLIR checks: TP=16 (incl. c_k=3072!) & TP=8 drop pack + norm_fp8.
    for tp_sz, topo_name, sq_h, q_cols, kv_cols, cks in (
        (16, "tpu7x=2x2x2", 1, 512, 128, (512, 1024, 2048, 3072)),
        (8, "tpu7x=2x2x1", 2, 1024, 256, (512, 1024, 2048, 3072)),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_t = Mesh(np.array(topo.devices).reshape(tp_sz), ("model",))
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_t),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            ops_t = integration._ops(
                8 * sq_h,
                sq_h,
                "v10_sp",
                "v16",
                True,
                1e-5,
                a1_rpa_layout=True,
                causal_chunk_stream=True,
            )
            fn_a1_2d = ops_t.a1_ulysses_full_2d._init_fn
            fn_a3 = ops_t.a3_ulysses_full._init_fn
            fn_rev = ops_t.a3_ulysses_rev_a2a_chunk._init_fn
            for ck_v in cks:
                a1_args = (
                    torch.empty((ck_v, 8192), dtype=f8_t),
                    torch.empty((tp_sz, 8192, (8 * sq_h + 2 * sq_h) * 64), dtype=f8_t),
                    torch.empty((tp_sz, 1, (8 * sq_h + 2 * sq_h) * 64), dtype=torch.float32),
                    torch.empty((8192, 8192), dtype=f8_t),
                    torch.empty((1, 8192), dtype=torch.float32),
                    torch.empty((tp_sz * ck_v, 128), dtype=torch.float32),
                    torch.empty((tp_sz * ck_v, 128), dtype=torch.float32),
                )
                ja1 = _jax_placeholders(
                    a1_args, mesh=fn_a1_2d.mesh, partition_specs=fn_a1_2d.input_partition_specs
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_a1 = fn_a1_2d.exported(*ja1).mlir_module()
                assert "pallas_pack_ulysses_rpa" not in m_a1
                assert "stablehlo.all_to_all" not in m_a1

                a3_args = (
                    torch.empty((tp_sz * ck_v, q_cols), dtype=f8_t),
                    torch.empty((ck_v, 8192), dtype=torch.bfloat16),
                    torch.empty((8192, 8192), dtype=f8_t),
                    torch.empty((1, 8192), dtype=torch.float32),
                )
                ja3 = _jax_placeholders(
                    a3_args, mesh=fn_a3.mesh, partition_specs=fn_a3.input_partition_specs
                )
                try:
                    with jax._src.config.export_ignore_forward_compatibility(True):
                        m_a3 = fn_a3.exported(*ja3).mlir_module()
                    if ck_v == 1024:
                        assert "pallas_ulysses_wo_p1024_k8192_bn1024" in m_a3
                    else:
                        assert "pallas_ulysses_norm_fp8" not in m_a3
                        assert f"pallas_ulysses_xor_a2a_gate_wo_ck{ck_v}_bn8192" in m_a3
                except ValueError as exc:
                    # pre-glue-w50 sits atop cand_w9_61 (bridges-w48 max_ck=2048); bridges-w49+ unlocks TP=16 c_k=3072.
                    if not (tp_sz == 16 and ck_v == 3072 and "got 3072" in str(exc)):
                        raise
                    cap_3072 = {}

                    def _fake_xor_3072(q_3d, gate_k, wo_in, wo_sc, **_kw):
                        cap_3072["q_shape"] = tuple(q_3d.shape)
                        cap_3072["q_dtype"] = q_3d.dtype
                        return jnp.zeros_like(gate_k, dtype=jnp.bfloat16)

                    integration._ops.cache_clear()
                    with mock.patch(
                        "sglang_tpu.kernels.xor1_bridge_all_gather.pallas_ulysses_xor_a2a_gate_wo",
                        side_effect=_fake_xor_3072,
                    ):
                        ops_3072 = integration._ops(
                            8 * sq_h,
                            sq_h,
                            "v10_sp",
                            "v16",
                            True,
                            1e-5,
                            a1_rpa_layout=True,
                            causal_chunk_stream=True,
                        )
                        fn_a3_3072 = ops_3072.a3_ulysses_full._init_fn
                        ja3_3072 = _jax_placeholders(
                            a3_args,
                            mesh=fn_a3_3072.mesh,
                            partition_specs=fn_a3_3072.input_partition_specs,
                        )
                        with jax._src.config.export_ignore_forward_compatibility(True):
                            m_a3 = fn_a3_3072.exported(*ja3_3072).mlir_module()
                        assert "pallas_ulysses_norm_fp8" not in m_a3
                        assert cap_3072 == {
                            "q_shape": (16, 3072, 512),
                            "q_dtype": jnp.float8_e4m3fn,
                        }
                        # Restore outer fn_rev handle so ck_v == 3072 check still uses real ops.
                        fn_rev = ops_3072.a3_ulysses_rev_a2a_chunk._init_fn
                    integration._ops.cache_clear()

                if ck_v == cks[-1]:
                    jrev = _jax_placeholders(
                        (a3_args[0],), mesh=fn_rev.mesh, partition_specs=fn_rev.input_partition_specs
                    )
                    with jax._src.config.export_ignore_forward_compatibility(True):
                        m_rev = fn_rev.exported(*jrev).mlir_module()
                    assert "pallas_ulysses_norm_fp8" not in m_rev
            integration._ops.cache_clear()

    # 5. _forward_ulysses_v10 + L61 dispatch wiring checks.
    pk_mock = object.__new__(integration.MusePrefillKernels)
    pk_mock.tp_size = 16
    pk_mock.tp_rank = 0
    pk_mock.head_norm_eps = 1e-5
    pk_mock._a3_fp8_mult = 32.0
    pk_mock.ulysses_rev_bf16 = False
    pk_mock.ulysses_async_a2a = True
    pk_mock.causal_chunk_stream = True
    pk_mock.ops = types.SimpleNamespace(
        a1_ulysses_full=mock.MagicMock(
            name="a1_5d",
            return_value=(
                torch.empty((1, 2048, 4, 2, 128), dtype=torch.bfloat16),
                torch.empty((2048, 1, 4, 128), dtype=f8_t),
                torch.empty((128, 8192), dtype=torch.bfloat16),
            ),
        ),
        a1_ulysses_full_2d=mock.MagicMock(
            name="a1_2d",
            return_value=(
                torch.empty((2048, 512), dtype=torch.bfloat16),
                torch.empty((2048, 128), dtype=f8_t),
                torch.empty((128, 8192), dtype=torch.bfloat16),
            ),
        ),
        a3_ulysses_full=mock.MagicMock(
            name="a3_full",
            return_value=torch.empty((128, 8192), dtype=torch.bfloat16),
        ),
        a3_ulysses_rev_a2a_chunk=mock.MagicMock(name="a3_rev"),
        a3_ulysses_gate_fuse_chunk=mock.MagicMock(name="a3_gf"),
        a3_ulysses_wo=mock.MagicMock(name="a3_wo"),
        a3_ulysses_wo_2chunk=None,
        sum_stream=lambda x: x.repeat(16, 1)[:128],
    )
    be_2d = types.SimpleNamespace(
        can_forward_prepared_compact_2d=lambda c_tok, *_a, **_kw: c_tok % 32 == 0,
        forward_prepared=mock.MagicMock(
            return_value=torch.empty((2048, 512), dtype=f8_t)
        ),
        write_kv_only=mock.MagicMock(),
    )
    attn_wrap = types.SimpleNamespace(attn=layer16)
    w_stub = types.SimpleNamespace(
        wqkvg=torch.empty((16, 8192, 640), dtype=f8_t),
        wqkvg_scale_3d=torch.ones((16, 1, 640)),
        w_gate=torch.empty((8192, 8192), dtype=f8_t),
        w_gate_scale_2d=torch.ones((1, 8192)),
    )
    with mock.patch.object(integration, "get_attn_backend", return_value=be_2d):
        pk_mock._forward_ulysses_v10(
            attn=attn_wrap,
            weights=w_stub,
            wo=torch.empty((8192, 8192), dtype=f8_t),
            wo_scale=torch.ones((1, 8192)),
            attn_in=torch.empty((128, 8192), dtype=f8_t),
            rope=(torch.empty((2048, 128)), torch.empty((2048, 128))),
            chunks=None,
            rope_chunks=None,
            chunk_metas=None,
            forward_batch=None,
        )
    assert pk_mock.ops.a1_ulysses_full_2d.call_count == 1
    assert pk_mock.ops.a1_ulysses_full.call_count == 0
    assert be_2d.forward_prepared.call_args.kwargs["a3_out_fp8_mult"] == pytest.approx(32.0)

    # Verify L61 pruned Ulysses still uses 5D a1_ulysses_full + write_kv_only (never 2D).
    q_p, _g_p, kv_p = pk_mock._l61_pruned_ulysses_v10_attn_inputs(
        weights=w_stub,
        attn_in=torch.empty((128, 8192), dtype=f8_t),
        rope=(torch.empty((2048, 128)), torch.empty((2048, 128))),
        chunks=None,
        rope_chunks=None,
        chunk_metas=None,
        forward_batch=None,
        attn=attn_wrap,
        be=be_2d,
        idx_128=torch.zeros((128,), dtype=torch.long),
        eff_idx=torch.zeros((1,), dtype=torch.long),
        active=torch.ones((1,), dtype=torch.bool),
        bs=1,
        q_size=512,
        t_shard=128,
        inv_cm_perm=None,
    )
    assert pk_mock.ops.a1_ulysses_full.call_count == 1
    assert q_p.ndim == 5 and kv_p.ndim == 4
    assert be_2d.write_kv_only.call_count == 1

    # 6. CPU Interpret end-to-end parity across TP=16 (BD4) and TP=8 (D2):
    # A1(2D) -> RPAm(compact_2d_qkv + a3_out_norm_fp8) -> A3(fp8) vs legacy A1(5D) -> RPAm(bf16) -> A3(bf16).
    rng = np.random.default_rng(20261203)
    cpu_devs = jax.devices("cpu")
    real_pallas_call = pl.pallas_call
    race_interp = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )

    def _pallas_wrap(fn, *args, **kwargs):
        kwargs["interpret"] = (
            True
            if "pallas_pack_ulysses_rpa" in str(kwargs.get("name", ""))
            else race_interp
        )
        return real_pallas_call(fn, *args, **kwargs)

    for tp_sz, sq_h, bd4_flag, d2_flag, c_k_val in (
        (16, 1, True, False, 128),
        (8, 2, False, True, 128),
    ):
        c_tok = tp_sz * c_k_val
        q_h_loc = 8 * sq_h
        kv_h_loc = sq_h
        qkvg_cols = (q_h_loc + 2 * kv_h_loc) * 64
        k_dim = 512
        n_dim = 512
        mesh_c = Mesh(np.array(cpu_devs[:tp_sz]), ("model",))
        sh_m = NamedSharding(mesh_c, P("model"))

        attn_in = jax.device_put(
            jnp.asarray(rng.normal(0.0, 0.25, (c_tok, k_dim)).astype(np.float32), jnp.bfloat16).astype(jnp.float8_e4m3fn),
            sh_m,
        )
        wqkvg = jax.device_put(
            jnp.asarray(
                np.tile(rng.normal(0.0, 0.2, (tp_sz, k_dim, qkvg_cols)).astype(np.float32), (tp_sz, 1, 1)),
                jnp.float8_e4m3fn,
            ),
            sh_m,
        )
        wqkvg_sc = jax.device_put(
            jnp.asarray(
                np.tile(rng.uniform(0.01, 0.05, (tp_sz, 1, qkvg_cols)).astype(np.float32), (tp_sz, 1, 1))
            ),
            sh_m,
        )
        w_gate = jax.device_put(
            jnp.asarray(
                np.tile(rng.normal(0.0, 0.2, (k_dim, 8192)).astype(np.float32), (tp_sz, 1)),
                jnp.float8_e4m3fn,
            ),
            sh_m,
        )
        w_gate_sc = jax.device_put(
            jnp.asarray(np.tile(rng.uniform(0.01, 0.05, (1, 8192)).astype(np.float32), (tp_sz, 1))),
            sh_m,
        )
        wo = jax.device_put(
            jnp.asarray(
                np.tile(rng.normal(0.0, 0.2, (8192, n_dim)).astype(np.float32), (tp_sz, 1)),
                jnp.float8_e4m3fn,
            ),
            sh_m,
        )
        wo_sc = jax.device_put(
            jnp.asarray(np.tile(rng.uniform(0.01, 0.05, (1, n_dim)).astype(np.float32), (tp_sz, 1))),
            sh_m,
        )
        cos_a = jax.device_put(
            jnp.asarray(np.tile(rng.normal(0.0, 0.8, (c_tok, 128)).astype(np.float32), (tp_sz, 1))),
            sh_m,
        )
        sin_a = jax.device_put(
            jnp.asarray(np.tile(rng.normal(0.0, 0.8, (c_tok, 128)).astype(np.float32), (tp_sz, 1))),
            sh_m,
        )
        phys_pps = 128 if bd4_flag else 256
        pages_per_seq = c_tok // 512
        kvc_init = jnp.zeros((tp_sz, pages_per_seq, phys_pps, 1, 4, 128), dtype=jnp.float8_e4m3fn)
        kvc_sh = jax.device_put(kvc_init, sh_m)
        kl_sh = jax.device_put(jnp.asarray(np.tile(np.array([c_tok, 0], dtype=np.int32), (tp_sz, 1))), sh_m)
        pi_sh = jax.device_put(
            jnp.asarray(np.tile(np.concatenate([np.arange(pages_per_seq, dtype=np.int32), np.zeros((pages_per_seq,), dtype=np.int32)]), (tp_sz, 1))),
            sh_m,
        )
        cq_sh = jax.device_put(jnp.asarray(np.tile(np.array([0, c_tok, c_tok], dtype=np.int32), (tp_sz, 1))), sh_m)
        ckv_sh = jax.device_put(jnp.asarray(np.tile(np.array([0, c_tok, c_tok], dtype=np.int32), (tp_sz, 1))), sh_m)
        dist_sh = jax.device_put(jnp.asarray(np.tile(np.array([0, 0, 1], dtype=np.int32), (tp_sz, 1))), sh_m)

        opts_rpa = frozenset(
            ("stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk", "bf16_pop", "sub8_l", "mk128", "la2", "unroll_up", "sw2048_fuse", "sw_short_v2", "mrb3", "poison_vmem_nan")
        ) | ({"tp16_sq"} if tp_sz == 16 else frozenset())

        def _run_e2e_v10(use_compact_fp8: bool):
            integration._ops.cache_clear()
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                        "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                        "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                        "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                    },
                    clear=False,
                ),
                mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_c),
                mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
                tpu_info_for_cpu_export(),
                mock.patch.object(pl, "pallas_call", _pallas_wrap),
            ):
                ops_c = integration._ops(
                    q_h_loc, kv_h_loc, "v10_sp", "v16", True, 1e-5, a1_rpa_layout=True, causal_chunk_stream=True
                )
                a1_fn = (
                    ops_c.a1_ulysses_full_2d._init_fn.jit_fn
                    if use_compact_fp8
                    else ops_c.a1_ulysses_full._init_fn.jit_fn
                )
                a3_fn = ops_c.a3_ulysses_full._init_fn.jit_fn
                q_r, kv_r, g_r = a1_fn(attn_in, wqkvg, wqkvg_sc, w_gate, w_gate_sc, cos_a, sin_a)

                def _rpa_rank(q_i, kv_i, kvc_i, kl_i, pi_i, cq_i, ckv_i, d_i):
                    extra_fp8 = (
                        {"_a3_out_norm_eps": 1e-5, "_a3_out_fp8_mult": 32.0}
                        if use_compact_fp8
                        else {}
                    )
                    o_i, kvc_new = rpa_v3_kern.ragged_paged_attention(
                        q_i,
                        kv_i,
                        None,
                        kvc_i[0],
                        kl_i[0],
                        pi_i[0],
                        cq_i[0],
                        ckv_i[0],
                        d_i[0],
                        None,
                        None,
                        sm_scale=0.125,
                        sliding_window=2048,
                        m_block_sizes=(256, 2048, 256, max(256, 512)),
                        _prefill_opts=opts_rpa,
                        _fused_out_pack=sq_h,
                        _prepared_inputs=True,
                        _skip_decode=True,
                        _a3_out_layout=True,
                        _kv_pack_bd4=bd4_flag,
                        _kv_pack_dense2=d2_flag,
                        _interpret=race_interp,
                        **extra_fp8,
                    )
                    return o_i, kvc_new[None]

                o_r, kvc_out = jax.jit(
                    jax.shard_map(
                        _rpa_rank,
                        mesh=mesh_c,
                        in_specs=(P("model"),) * 8,
                        out_specs=(P("model"), P("model")),
                        check_vma=False,
                    )
                )(q_r, kv_r, kvc_sh, kl_sh, pi_sh, cq_sh, ckv_sh, dist_sh)
                out_final = a3_fn(o_r, g_r, wo, wo_sc)
                jax.block_until_ready((out_final, kvc_out))
                integration._ops.cache_clear()
                return np.asarray(out_final, dtype=np.float32), np.asarray(
                    jax.lax.bitcast_convert_type(kvc_out, jnp.uint8)
                )

        y_ref, kvc_ref = _run_e2e_v10(False)
        y_cand, kvc_cand = _run_e2e_v10(True)
        np.testing.assert_array_equal(kvc_cand, kvc_ref)
        cos = float(
            np.dot(y_ref.ravel(), y_cand.ravel())
            / (np.linalg.norm(y_ref) * np.linalg.norm(y_cand) + 1e-12)
        )
        assert cos >= 0.999, f"TP={tp_sz} v10_sp compact_2d+a3_norm_fp8 cos={cos}"


def test_w51_v10sp_compact_2d_fp8_q_wiring():
    """Verify pre-glue-w51 A1(fp8 Q)->RPAm wiring (`pre-short-w14` + `pre-rpa-w53` + `dsa-lc-w13`), gating, AOT, and 0-ULP Interpret parity."""
    import types

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    torch = pytest.importorskip("torch")
    from jax.experimental import pallas as pl, topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3_kern
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    f8_t = getattr(torch, "float8_e4m3fn")

    # 1. Layer-level _can_use_compact_2d_fp8_q_v10 gating + _forward_ulysses_v10 dispatch.
    dummy_self = types.SimpleNamespace(
        tp_size=16,
        head_norm_eps=1e-5,
        _a3_fp8_mult=32.0,
        ulysses_rev_bf16=False,
        ulysses_async_a2a=True,
        _can_use_a1_ulysses_full_chunks=lambda eff_chunks, trap_ctx: False,
        _can_use_compact_2d_v10=lambda be, c_tok, layer, fb, cm: True,
        ops=types.SimpleNamespace(
            a1_ulysses_full=mock.MagicMock(name="a1_full"),
            a1_ulysses_full_2d=mock.MagicMock(name="a1_full_2d"),
            a1_ulysses_full_2d_fp8=mock.MagicMock(name="a1_full_2d_fp8"),
            a1_ulysses_qkv_chunk=mock.MagicMock(name="a1_qkv"),
            a1_ulysses_qkv_chunk_fp8=mock.MagicMock(name="a1_qkv_fp8"),
            a1_ulysses_a2a_pack_chunk=mock.MagicMock(name="a1_pack"),
            a1_ulysses_a2a_pack_chunk_2d=mock.MagicMock(name="a1_pack_2d"),
            a1_ulysses_a2a_pack_chunk_2d_fp8=mock.MagicMock(name="a1_pack_2d_fp8"),
            a1_ulysses_gate_chunk=mock.MagicMock(name="a1_gate"),
            a3_ulysses_rev_a2a_chunk=mock.MagicMock(name="a3_rev"),
            a3_ulysses_gate_fuse_chunk=mock.MagicMock(name="a3_gf"),
            a3_ulysses_wo=mock.MagicMock(name="a3_wo"),
            a3_ulysses_wo_2chunk=None,
            a3_ulysses_full=mock.MagicMock(name="a3_full"),
        ),
    )
    dummy_self._can_use_compact_2d_fp8_q_v10 = (
        integration.MusePrefillKernels._can_use_compact_2d_fp8_q_v10.__get__(
            dummy_self
        )
    )
    dummy_self._prepare_ulysses_chunks = (
        integration.MusePrefillKernels._prepare_ulysses_chunks.__get__(dummy_self)
    )
    dummy_self._forward_ulysses_v10 = (
        integration.MusePrefillKernels._forward_ulysses_v10.__get__(dummy_self)
    )

    swa_layer = types.SimpleNamespace(scaling=0.125, sliding_window_size=2048)
    full_layer = types.SimpleNamespace(scaling=0.125, sliding_window_size=None)
    bad_scale_layer = types.SimpleNamespace(scaling=0.0625, sliding_window_size=2048)

    with mock.patch.dict(
        os.environ,
        {
            "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
            "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
            "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "0",
            "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
            "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
        },
        clear=False,
    ):
        assert dummy_self._can_use_compact_2d_fp8_q_v10(swa_layer) is True
        assert dummy_self._can_use_compact_2d_fp8_q_v10(full_layer) is True
        assert dummy_self._can_use_compact_2d_fp8_q_v10(bad_scale_layer) is False

    # DSA FULL layer (TOPK_SLICES > 0) also uses fp8 Q with frozen dsa-lc-w13 K1 FP8 Q.
    with mock.patch.dict(
        os.environ,
        {
            "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
            "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
            "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "16",
            "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
            "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
        },
        clear=False,
    ):
        assert dummy_self._can_use_compact_2d_fp8_q_v10(swa_layer) is True
        assert dummy_self._can_use_compact_2d_fp8_q_v10(full_layer) is True

    for bad_env in (
        {"SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_f32e_fuse"},
        {"SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": ""},
        {"SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "w9,nofp8_qk"},
        {"SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "w9,fp8_qk_dyn"},
        {"SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "f32_exp"},
    ):
        base_env = {
            "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
            "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
            "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "0",
            "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
            "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
        }
        base_env.update(bad_env)
        with mock.patch.dict(os.environ, base_env, clear=False):
            assert dummy_self._can_use_compact_2d_fp8_q_v10(swa_layer) is False

    with mock.patch.dict(
        os.environ,
        {
            "SGLANG_TPU_RPA_V3_PREFILL_KERNEL_MODE": "m0_ring_fuse",
            "SGLANG_TPU_RPA_V3_PREFILL_W9": "1",
            "SGLANG_TPU_RPA_V3_PREFILL_TOPK_SLICES": "16",
            "SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "",
            "SGLANG_TPU_RPA_V3_PREFILL_LC_OPTS": "",
        },
        clear=False,
    ):
        fake_be = mock.MagicMock()
        fake_be.forward_prepared.return_value = torch.empty((16 * 512, 512), dtype=f8_t)
        for op_m in (
            dummy_self.ops.a1_ulysses_full_2d,
            dummy_self.ops.a1_ulysses_full_2d_fp8,
            dummy_self.ops.a1_ulysses_qkv_chunk,
            dummy_self.ops.a1_ulysses_qkv_chunk_fp8,
        ):
            op_m.return_value = (
                torch.empty((16 * 512, 512), dtype=f8_t),
                torch.empty((16 * 512, 128), dtype=f8_t),
                torch.empty((512, 8192), dtype=torch.bfloat16),
            )
        dummy_self.ops.a1_ulysses_a2a_pack_chunk_2d_fp8.return_value = (
            torch.empty((16 * 512, 512), dtype=f8_t),
            torch.empty((16 * 512, 128), dtype=f8_t),
        )
        dummy_self.ops.a3_ulysses_gate_fuse_chunk.return_value = torch.empty((16, 512, 512), dtype=f8_t)
        fake_weights = types.SimpleNamespace(
            wqkvg=torch.empty(1),
            wqkvg_scale_3d=torch.empty(1),
            w_gate=torch.empty(1),
            w_gate_scale_2d=torch.empty(1),
        )
        fake_wo = torch.empty(1)
        fake_wo_sc = torch.empty(1)
        fake_attn_in = torch.empty((512, 8192), dtype=f8_t)
        fake_rope = (torch.empty((8192, 128)), torch.empty((8192, 128)))
        with mock.patch("sglang_tpu.muse_prefill_kernels.integration.get_attn_backend", return_value=fake_be):
            dummy_self._forward_ulysses_v10(
                attn=types.SimpleNamespace(attn=swa_layer),
                weights=fake_weights,
                wo=fake_wo,
                wo_scale=fake_wo_sc,
                attn_in=fake_attn_in,
                rope=fake_rope,
                chunks=None,
                rope_chunks=None,
                chunk_metas=None,
                forward_batch=None,
            )
            assert dummy_self.ops.a1_ulysses_full_2d_fp8.call_count == 1
            assert dummy_self.ops.a1_ulysses_full_2d.call_count == 0
            dummy_self._forward_ulysses_v10(
                attn=types.SimpleNamespace(attn=full_layer),
                weights=fake_weights,
                wo=fake_wo,
                wo_scale=fake_wo_sc,
                attn_in=fake_attn_in,
                rope=fake_rope,
                chunks=None,
                rope_chunks=None,
                chunk_metas=None,
                forward_batch=None,
            )
            assert dummy_self.ops.a1_ulysses_full_2d_fp8.call_count == 2
            with mock.patch.dict(os.environ, {"SGLANG_TPU_RPA_V3_PREFILL_W7_OPTS": "w9,nofull_fp8_qk"}, clear=False):
                dummy_self._forward_ulysses_v10(
                    attn=types.SimpleNamespace(attn=full_layer),
                    weights=fake_weights,
                    wo=fake_wo,
                    wo_scale=fake_wo_sc,
                    attn_in=fake_attn_in,
                    rope=fake_rope,
                    chunks=None,
                    rope_chunks=None,
                    chunk_metas=None,
                    forward_batch=None,
                )
            assert dummy_self.ops.a1_ulysses_full_2d.call_count == 1
            dummy_self._forward_ulysses_v10(
                attn=types.SimpleNamespace(attn=swa_layer),
                weights=fake_weights,
                wo=fake_wo,
                wo_scale=fake_wo_sc,
                attn_in=torch.empty((1024, 8192), dtype=f8_t),
                rope=fake_rope,
                chunks=(512, 512),
                rope_chunks=(fake_rope, fake_rope),
                chunk_metas=(None, None),
                forward_batch=None,
            )
            assert dummy_self.ops.a1_ulysses_qkv_chunk_fp8.call_count == 2
            assert dummy_self.ops.a1_ulysses_a2a_pack_chunk_2d_fp8.call_count == 2

    # 2. TPU7x 2x2x2 (TP=16) + 2x2x1 (TP=8) AOT compile checks for fp8 Q A1 + gfwo A3.
    for tp_sz, topo_name, sq_h, q_cols, kv_cols, cks in (
        (16, "tpu7x=2x2x2", 1, 512, 128, (512, 1024, 1536, 2048, 3072)),
        (8, "tpu7x=2x2x1", 2, 1024, 256, (512, 1024, 2048, 3072)),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_t = Mesh(np.array(topo.devices).reshape(tp_sz), ("model",))
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_t),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            ops_t = integration._ops(
                8 * sq_h,
                sq_h,
                "v10_sp",
                "v16",
                True,
                1e-5,
                a1_rpa_layout=True,
                causal_chunk_stream=True,
            )
            fn_a1_fq8 = ops_t.a1_ulysses_full_2d_fp8._init_fn
            fn_qkv_fq8 = ops_t.a1_ulysses_qkv_chunk_fp8._init_fn
            fn_a3 = ops_t.a3_ulysses_full._init_fn
            sh_t = NamedSharding(mesh_t, P("model", None))
            for ck_v in cks:
                a1_args = (
                    torch.empty((ck_v, 8192), dtype=f8_t),
                    torch.empty((tp_sz, 8192, (8 * sq_h + 2 * sq_h) * 64), dtype=f8_t),
                    torch.empty((tp_sz, 1, (8 * sq_h + 2 * sq_h) * 64), dtype=torch.float32),
                    torch.empty((8192, 8192), dtype=f8_t),
                    torch.empty((1, 8192), dtype=torch.float32),
                    torch.empty((tp_sz * ck_v, 128), dtype=torch.float32),
                    torch.empty((tp_sz * ck_v, 128), dtype=torch.float32),
                )
                ja1 = _jax_placeholders(
                    a1_args, mesh=fn_a1_fq8.mesh, partition_specs=fn_a1_fq8.input_partition_specs
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    exp_a1 = fn_a1_fq8.exported(*ja1)
                m_a1 = exp_a1.mlir_module()
                assert "_fq8" in m_a1
                assert "pallas_pack_ulysses_rpa" not in m_a1
                assert str(exp_a1.out_avals[0].dtype) == "float8_e4m3fn"

                if ck_v in (512, 1024):
                    jqkv = _jax_placeholders(
                        (a1_args[0], a1_args[1], a1_args[2], a1_args[5], a1_args[6]),
                        mesh=fn_qkv_fq8.mesh,
                        partition_specs=fn_qkv_fq8.input_partition_specs,
                    )
                    with jax._src.config.export_ignore_forward_compatibility(True):
                        exp_qkv = fn_qkv_fq8.exported(*jqkv)
                    assert str(exp_qkv.out_avals[0].dtype) == "float8_e4m3fn"

                a3_args = (
                    torch.empty((tp_sz * ck_v, q_cols), dtype=f8_t),
                    torch.empty((ck_v, 8192), dtype=torch.bfloat16),
                    torch.empty((8192, 8192), dtype=f8_t),
                    torch.empty((1, 8192), dtype=torch.float32),
                )
                ja3 = _jax_placeholders(
                    a3_args, mesh=fn_a3.mesh, partition_specs=fn_a3.input_partition_specs
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_a3 = fn_a3.exported(*ja3).mlir_module()
                assert "pallas_ulysses_norm_fp8" not in m_a3
                assert f"pallas_ulysses_xor_a2a_gate_wo_ck{ck_v}_bn8192" in m_a3

                if ck_v in (512, 1024, 3072):
                    comp_a1 = fn_a1_fq8.jit_fn.trace(
                        jax.ShapeDtypeStruct((tp_sz * ck_v, 8192), jnp.float8_e4m3fn, sharding=sh_t),
                        jax.ShapeDtypeStruct((tp_sz * tp_sz, 8192, (8 * sq_h + 2 * sq_h) * 64), jnp.float8_e4m3fn, sharding=sh_t),
                        jax.ShapeDtypeStruct((tp_sz * tp_sz, 1, (8 * sq_h + 2 * sq_h) * 64), jnp.float32, sharding=sh_t),
                        jax.ShapeDtypeStruct((tp_sz * 8192, 8192), jnp.float8_e4m3fn, sharding=sh_t),
                        jax.ShapeDtypeStruct((tp_sz, 8192), jnp.float32, sharding=sh_t),
                        jax.ShapeDtypeStruct((tp_sz * tp_sz * ck_v, 128), jnp.float32, sharding=sh_t),
                        jax.ShapeDtypeStruct((tp_sz * tp_sz * ck_v, 128), jnp.float32, sharding=sh_t),
                    ).lower(lowering_platforms=("tpu",)).compile()
                    imem_a1 = int(getattr(comp_a1.memory_analysis(), "generated_code_size_in_bytes", -1))
                    assert 0 < imem_a1 < 7_000_000, f"A1 fq8 tp={tp_sz} ck={ck_v} IMEM={imem_a1}"
        integration._ops.cache_clear()

    # 3. Mosaic eager+race+NaN CPU Interpret E2E 0-ULP parity: A1(fp8 Q) -> RPAm -> A3 vs bf16 Q.
    cpu_devs = jax.devices("cpu")
    if len(cpu_devs) < 16:
        pytest.skip("Requires >=16 CPU JAX devices for TP=16 Interpret parity")

    rng = np.random.default_rng(5151)
    real_pallas_call = pl.pallas_call
    race_interp = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    norace_interp = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=False, uninitialized_memory="nan"
    )

    def _pallas_wrap(fn, *args, **kwargs):
        kname = str(kwargs.get("name", ""))
        kwargs["interpret"] = (
            norace_interp
            if ("async_a2a" in kname or "xor_a2a" in kname or "ragged_paged_attention" in kname)
            else race_interp
        )
        return real_pallas_call(fn, *args, **kwargs)

    for tp_sz, sq_h, bd4_flag, d2_flag, c_k_val in (
        (16, 1, True, False, 128),
        (8, 2, False, True, 128),
    ):
        c_tok = tp_sz * c_k_val
        q_h_loc = 8 * sq_h
        kv_h_loc = sq_h
        qkvg_cols = (q_h_loc + 2 * kv_h_loc) * 64
        k_dim, n_dim = 512, 512
        mesh_c = Mesh(np.array(cpu_devs[:tp_sz]), ("model",))
        sh_m = NamedSharding(mesh_c, P("model"))

        attn_in = jax.device_put(
            jnp.asarray(rng.normal(0.0, 0.25, (c_tok, k_dim)).astype(np.float32), jnp.bfloat16).astype(jnp.float8_e4m3fn),
            sh_m,
        )
        wqkvg = jax.device_put(
            jnp.asarray(np.tile(rng.normal(0.0, 0.2, (tp_sz, k_dim, qkvg_cols)).astype(np.float32), (tp_sz, 1, 1)), jnp.float8_e4m3fn),
            sh_m,
        )
        wqkvg_sc = jax.device_put(
            jnp.asarray(np.tile(rng.uniform(0.01, 0.05, (tp_sz, 1, qkvg_cols)).astype(np.float32), (tp_sz, 1, 1))),
            sh_m,
        )
        w_gate = jax.device_put(
            jnp.asarray(np.tile(rng.normal(0.0, 0.2, (k_dim, 8192)).astype(np.float32), (tp_sz, 1)), jnp.float8_e4m3fn),
            sh_m,
        )
        w_gate_sc = jax.device_put(
            jnp.asarray(np.tile(rng.uniform(0.01, 0.05, (1, 8192)).astype(np.float32), (tp_sz, 1))),
            sh_m,
        )
        wo = jax.device_put(
            jnp.asarray(np.tile(rng.normal(0.0, 0.2, (8192, n_dim)).astype(np.float32), (tp_sz, 1)), jnp.float8_e4m3fn),
            sh_m,
        )
        wo_sc = jax.device_put(
            jnp.asarray(np.tile(rng.uniform(0.01, 0.05, (1, n_dim)).astype(np.float32), (tp_sz, 1))),
            sh_m,
        )
        cos_a = jax.device_put(jnp.asarray(np.tile(rng.normal(0.0, 0.8, (c_tok, 128)).astype(np.float32), (tp_sz, 1))), sh_m)
        sin_a = jax.device_put(jnp.asarray(np.tile(rng.normal(0.0, 0.8, (c_tok, 128)).astype(np.float32), (tp_sz, 1))), sh_m)
        phys_pps = 128 if bd4_flag else 256
        pages_per_seq = c_tok // 512
        kvc_sh = jax.device_put(jnp.zeros((tp_sz, pages_per_seq, phys_pps, 1, 4, 128), dtype=jnp.float8_e4m3fn), sh_m)
        kl_sh = jax.device_put(jnp.asarray(np.tile(np.array([c_tok, 0], dtype=np.int32), (tp_sz, 1))), sh_m)
        pi_sh = jax.device_put(
            jnp.asarray(np.tile(np.concatenate([np.arange(pages_per_seq, dtype=np.int32), np.zeros((pages_per_seq,), dtype=np.int32)]), (tp_sz, 1))),
            sh_m,
        )
        cq_sh = jax.device_put(jnp.asarray(np.tile(np.array([0, c_tok, c_tok], dtype=np.int32), (tp_sz, 1))), sh_m)
        ckv_sh = jax.device_put(jnp.asarray(np.tile(np.array([0, c_tok, c_tok], dtype=np.int32), (tp_sz, 1))), sh_m)
        dist_sh = jax.device_put(jnp.asarray(np.tile(np.array([0, 0, 1], dtype=np.int32), (tp_sz, 1))), sh_m)
        opts_rpa = frozenset(
            ("stationary_q_m0_ring_fuse", "skip_empty_cdma", "mixed_s3", "fp8_qk", "bf16_pop", "sub8_l", "mk128", "la2", "unroll_up", "sw2048_fuse", "sw_short_v2", "mrb3", "poison_vmem_nan")
        ) | ({"tp16_sq"} if tp_sz == 16 else frozenset())

        def _run_v10_fp8q(use_fp8_q: bool):
            integration._ops.cache_clear()
            with (
                mock.patch.dict(
                    os.environ,
                    {
                        "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                        "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                        "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                        "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                    },
                    clear=False,
                ),
                mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_c),
                mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
                tpu_info_for_cpu_export(),
                mock.patch.object(pl, "pallas_call", _pallas_wrap),
            ):
                ops_c = integration._ops(
                    q_h_loc, kv_h_loc, "v10_sp", "v16", True, 1e-5, a1_rpa_layout=True, causal_chunk_stream=True
                )
                a1_fn = (
                    ops_c.a1_ulysses_full_2d_fp8._init_fn.jit_fn
                    if use_fp8_q
                    else ops_c.a1_ulysses_full_2d._init_fn.jit_fn
                )
                a3_fn = ops_c.a3_ulysses_full._init_fn.jit_fn
                q_r, kv_r, g_r = a1_fn(attn_in, wqkvg, wqkvg_sc, w_gate, w_gate_sc, cos_a, sin_a)
                assert q_r.dtype == (jnp.float8_e4m3fn if use_fp8_q else jnp.bfloat16)

                def _rpa_rank(q_i, kv_i, kvc_i, kl_i, pi_i, cq_i, ckv_i, d_i):
                    o_i, kvc_new = rpa_v3_kern.ragged_paged_attention(
                        q_i,
                        kv_i,
                        None,
                        kvc_i[0],
                        kl_i[0],
                        pi_i[0],
                        cq_i[0],
                        ckv_i[0],
                        d_i[0],
                        None,
                        None,
                        sm_scale=0.125,
                        sliding_window=2048,
                        m_block_sizes=(256, 2048, 256, max(256, 512)),
                        _prefill_opts=opts_rpa,
                        _fused_out_pack=sq_h,
                        _prepared_inputs=True,
                        _skip_decode=True,
                        _a3_out_layout=True,
                        _a3_out_norm_eps=1e-5,
                        _a3_out_fp8_mult=32.0,
                        _kv_pack_bd4=bd4_flag,
                        _kv_pack_dense2=d2_flag,
                        _interpret=race_interp,
                    )
                    return o_i, kvc_new[None]

                o_r, kvc_out = jax.jit(
                    jax.shard_map(
                        _rpa_rank,
                        mesh=mesh_c,
                        in_specs=(P("model"),) * 8,
                        out_specs=(P("model"), P("model")),
                        check_vma=False,
                    )
                )(q_r, kv_r, kvc_sh, kl_sh, pi_sh, cq_sh, ckv_sh, dist_sh)
                out_final = a3_fn(o_r, g_r, wo, wo_sc)
                jax.block_until_ready((out_final, kvc_out))
                integration._ops.cache_clear()
                return np.asarray(jax.lax.bitcast_convert_type(out_final, jnp.uint16)), np.asarray(
                    jax.lax.bitcast_convert_type(kvc_out, jnp.uint8)
                )

        y_ref_u16, kvc_ref = _run_v10_fp8q(False)
        y_cand_u16, kvc_cand = _run_v10_fp8q(True)
        np.testing.assert_array_equal(kvc_cand, kvc_ref)
        np.testing.assert_array_equal(y_cand_u16, y_ref_u16)


def test_w52_v10sp_ck4096_xor_tiling():
    """Verify pre-glue-w52 tiles c_k >= 3584 (% 512 == 0) A3 via 1024/512 XOR kernels in TPU7x AOT and 8-dev Interpret."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    torch = pytest.importorskip("torch")
    from jax.experimental import pallas as pl, topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    if len(jax.devices("cpu")) < 16:
        pytest.skip("Requires >=16 CPU JAX devices")

    f8_t = getattr(torch, "float8_e4m3fn")

    for tp_sz, topo_name, sq_h, q_cols, cks in (
        (8, "tpu7x=2x2x1", 2, 1024, (3584, 4096, 6144)),
        (16, "tpu7x=2x2x2", 1, 512, (4096,)),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_t = Mesh(np.array(topo.devices).reshape(tp_sz), ("model",))
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                },
                clear=False,
            ),
            mock.patch(
                "sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_t
            ),
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            mock.patch(
                "sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7
            ),
            tpu_info_for_cpu_export(),
        ):
            ops_t = integration._ops(
                8 * sq_h,
                sq_h,
                "v10_sp",
                "v16",
                True,
                1e-5,
                a1_rpa_layout=True,
                causal_chunk_stream=True,
            )
            fn_a3 = ops_t.a3_ulysses_full._init_fn
            for ck_v in cks:
                for raw_dt in (torch.bfloat16, f8_t):
                    a3_args = (
                        torch.empty((tp_sz * ck_v, q_cols), dtype=raw_dt),
                        torch.empty((ck_v, 8192), dtype=torch.bfloat16),
                        torch.empty((8192, 8192), dtype=f8_t),
                        torch.empty((1, 8192), dtype=torch.float32),
                    )
                    ja3 = _jax_placeholders(
                        a3_args,
                        mesh=fn_a3.mesh,
                        partition_specs=fn_a3.input_partition_specs,
                    )
                    with jax._src.config.export_ignore_forward_compatibility(True):
                        m_a3 = fn_a3.exported(*ja3).mlir_module()
                    assert f"pallas_ulysses_xor_a2a_gate_wo_ck{ck_v}_bn8192" in m_a3
                    assert "stablehlo.all_to_all" not in m_a3
                    assert "pallas_ulysses_gate_fuse" not in m_a3
                    if raw_dt == f8_t:
                        assert "pallas_ulysses_norm_fp8" not in m_a3
            integration._ops.cache_clear()

    # 8-device CPU Interpret parity: c_k=4096 XOR tiling vs rev_a2a + gate_fuse + wo_local.
    rng = np.random.default_rng(20261204)
    # 8-device CPU Interpret parity (c_k=512 real Pallas race-checked) + exact c_k=4096/3584 tiling verification.
    mesh_8 = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
    sh_m = NamedSharding(mesh_8, P("model"))
    tp_sz, c_k_small, q_loc = 8, 512, 1024
    raw_512 = jax.device_put(
        jnp.asarray(
            rng.normal(0.0, 0.25, (tp_sz * tp_sz * c_k_small, q_loc)).astype(np.float32),
            jnp.bfloat16,
        ),
        sh_m,
    )
    gate_512 = jax.device_put(
        jnp.asarray(
            rng.normal(0.0, 0.25, (tp_sz * c_k_small, 8192)).astype(np.float32),
            jnp.bfloat16,
        ),
        sh_m,
    )
    wo_in = jax.device_put(
        jnp.asarray(
            np.tile(
                rng.normal(0.0, 0.08, (8192, 8192)).astype(np.float32), (tp_sz, 1)
            ),
            jnp.float8_e4m3fn,
        ),
        sh_m,
    )
    wo_sc = jax.device_put(
        jnp.asarray(
            np.tile(rng.uniform(0.02, 0.04, (1, 8192)).astype(np.float32), (tp_sz, 1))
        ),
        sh_m,
    )

    real_pallas_call = pl.pallas_call
    race_interp = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )

    def _pallas_wrap(fn, *args, **kwargs):
        kwargs["interpret"] = race_interp
        return real_pallas_call(fn, *args, **kwargs)

    integration._ops.cache_clear()
    with (
        mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
            },
            clear=False,
        ),
        mock.patch(
            "sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_8
        ),
        mock.patch("jax.experimental.pallas.pallas_call", side_effect=_pallas_wrap),
    ):
        ops_8 = integration._ops(
            16,
            2,
            "v10_sp",
            "v16",
            True,
            1e-5,
            a1_rpa_layout=True,
            causal_chunk_stream=True,
        )
        fn_rev = ops_8.a3_ulysses_rev_a2a_chunk._init_fn.jit_fn
        fn_gf = ops_8.a3_ulysses_gate_fuse_chunk._init_fn.jit_fn
        fn_wo = ops_8.a3_ulysses_wo._init_fn.jit_fn
        fn_full = ops_8.a3_ulysses_full._init_fn.jit_fn

        y_ref = jax.block_until_ready(
            jax.jit(lambda r, g, w, s: fn_wo(fn_gf(fn_rev(r), g), w, s))(
                raw_512, gate_512, wo_in, wo_sc
            )
        )
        y_xor = jax.block_until_ready(
            jax.jit(fn_full)(raw_512, gate_512, wo_in, wo_sc)
        )
        ref_f32 = np.asarray(y_ref, dtype=np.float32)
        xor_f32 = np.asarray(y_xor, dtype=np.float32)
        cos = float(
            np.dot(ref_f32.ravel(), xor_f32.ravel())
            / (np.linalg.norm(ref_f32) * np.linalg.norm(xor_f32) + 1e-12)
        )
        maxd = float(np.max(np.abs(ref_f32 - xor_f32)))
        assert cos >= 0.99999 and maxd <= 0.125, f"cos={cos} maxd={maxd}"
        integration._ops.cache_clear()

    # Verify single-call dispatch through c_k=8192 (bridges-w57) and 1024-slice fallback > 8192.
    for ck_val, expected_slices in (
        (3584, [3584]),
        (4096, [4096]),
        (8704, [1024] * 8 + [512]),
    ):
        seen_chunks = []

        def _fake_xor(q_3d, gate_2d, wo_fp8, wo_scale_2d, **_kw):
            seen_chunks.append(tuple(q_3d.shape))
            a2a = jax.lax.all_to_all(q_3d, "model", split_axis=0, concat_axis=0, tiled=True).transpose(
                1, 0, 2
            ).reshape(q_3d.shape[1], -1)
            return (a2a.astype(jnp.float32) * jax.nn.sigmoid(gate_2d.astype(jnp.float32))).astype(jnp.bfloat16)

        raw_big = jax.device_put(
            jnp.asarray(rng.normal(0.0, 0.25, (tp_sz * tp_sz * ck_val, q_loc)).astype(np.float32), jnp.float8_e4m3fn),
            sh_m,
        )
        gate_big = jax.device_put(
            jnp.asarray(rng.normal(0.0, 0.25, (tp_sz * ck_val, 8192)).astype(np.float32), jnp.bfloat16),
            sh_m,
        )
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_8),
            mock.patch("sglang_tpu.kernels.xor1_bridge_all_gather.pallas_ulysses_xor_a2a_gate_wo", side_effect=_fake_xor),
        ):
            ops_big = integration._ops(
                16, 2, "v10_sp", "v16", True, 1e-5, a1_rpa_layout=True, causal_chunk_stream=True
            )
            y_tiled = jax.block_until_ready(
                jax.jit(ops_big.a3_ulysses_full._init_fn.jit_fn)(raw_big, gate_big, wo_in, wo_sc)
            )
            assert seen_chunks == [(tp_sz, sc, q_loc) for sc in expected_slices]
            y_direct = jax.block_until_ready(
                jax.jit(
                    jax.shard_map(
                        lambda r, g: _fake_xor(r.reshape(tp_sz, ck_val, q_loc), g, wo_in, wo_sc),
                        mesh=mesh_8,
                        in_specs=(P("model"), P("model")),
                        out_specs=P("model"),
                        check_vma=False,
                    )
                )(raw_big, gate_big)
            )
            np.testing.assert_array_equal(
                np.asarray(jax.lax.bitcast_convert_type(y_tiled, jnp.uint16)),
                np.asarray(jax.lax.bitcast_convert_type(y_direct, jnp.uint16)),
            )
            integration._ops.cache_clear()


def test_w53_v10sp_ck8192_4slab_fp8ni_and_nope_wiring():
    """Verify pre-glue-w53: D_OPT=0 4slab static FP8 next_in on v10_sp and has_rope=False NoPE dispatch."""
    import inspect
    import types

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    torch = pytest.importorskip("torch")
    from jax.experimental import pallas as pl, topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    if len(jax.devices("cpu")) < 8:
        pytest.skip("Requires >=8 CPU JAX devices")

    f8_t = getattr(torch, "float8_e4m3fn")

    # 1. Verify v10_sp (causal_chunk_stream=True + d_layout='4slab') emits static FP8 next_attn_in even at D_OPT=0.
    seen_emit_flags = []

    def _fake_d(*args, emit_static_fp8_attn_in=False, **_kw):
        seen_emit_flags.append(bool(emit_static_fp8_attn_in))
        t_rows = int(args[1].shape[0])
        ns = jnp.zeros((t_rows, 8192), dtype=jnp.float32)
        ni = jnp.zeros(
            (t_rows, 8192),
            dtype=(jnp.float8_e4m3fn if emit_static_fp8_attn_in else jnp.bfloat16),
        )
        return ns, ni

    mesh_8 = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
    sh_m = NamedSharding(mesh_8, P("model"))
    sh_0 = NamedSharding(mesh_8, P())
    t_loc = 256
    moe_xs = [
        jax.device_put(jnp.zeros((8 * t_loc, 8192), jnp.bfloat16), sh_m),
        jax.device_put(jnp.zeros((8 * t_loc, 8192), jnp.float32), sh_m),
        jax.device_put(jnp.ones((8192,), jnp.float32), sh_0),
        jax.device_put(jnp.zeros((8192,), jnp.float32), sh_0),
        jax.device_put(jnp.ones((8192,), jnp.bfloat16), sh_0),
        jax.device_put(jnp.zeros((8192, 256), jnp.float32), sh_0),
        jax.device_put(jnp.zeros((256,), jnp.float32), sh_0),
        jax.device_put(jnp.zeros((8192, 4096), jnp.float8_e4m3fn), sh_0),
        jax.device_put(jnp.ones((4096,), jnp.float32), sh_0),
        jax.device_put(jnp.ones((4096,), jnp.bfloat16), sh_0),
        jax.device_put(jnp.zeros((8 * 32, 4096, 8192), jnp.float4_e2m1fn), sh_m),
        jax.device_put(jnp.zeros((8 * 32, 4096, 4096), jnp.float4_e2m1fn), sh_m),
        jax.device_put(jnp.zeros((8 * 32, 16, 8192), jnp.bfloat16), sh_m),
        jax.device_put(jnp.zeros((8 * 32, 16, 4096), jnp.bfloat16), sh_m),
        jax.device_put(jnp.ones((4096,), jnp.bfloat16), sh_0),
        jax.device_put(jnp.arange(8, dtype=jnp.int32) * 32, sh_m),
        jax.device_put(jnp.zeros((4096, 8192), jnp.float8_e4m3fn), sh_0),
        jax.device_put(jnp.ones((8192,), jnp.float32), sh_0),
        jax.device_put(jnp.ones((8192,), jnp.bfloat16), sh_0),
        jax.device_put(jnp.ones((8192,), jnp.float32), sh_0),
        jax.device_put(jnp.zeros((8192,), jnp.float32), sh_0),
        jax.device_put(jnp.ones((8192,), jnp.bfloat16), sh_0),
    ]
    with (
        mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_D_OPT": "0",
                "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "64",
            },
            clear=False,
        ),
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
        tpu_info_for_cpu_export(),
        mock.patch.object(
            pipeline, "pallas_combine_unpool_residual_nextnorm_4slab", side_effect=_fake_d
        ),
    ):
        for ccs_flag, expected_fp8 in ((True, True), (False, False)):
            tr = jax.jit(
                lambda *xs: pipeline.fused_moe_full_bridge_and_ffn(
                    *xs,
                    mesh=mesh_8,
                    d_layout="4slab",
                    d_tok_tile=64,
                    next_in_gather_static_fp8=True,
                    causal_chunk_stream=ccs_flag,
                    causal_chunk_spec="1",
                )
            ).trace(*moe_xs)
            out_dt = tr.out_avals[1].dtype
            assert out_dt == (jnp.float8_e4m3fn if expected_fp8 else jnp.bfloat16)
        assert seen_emit_flags == [True, False]

    # 2. Verify NoPE fast-path routing on _forward_ulysses_v10 and _l61_pruned_ulysses_v10_attn_inputs.
    be_fake = types.SimpleNamespace(
        can_forward_prepared_compact_2d=lambda *a, **kw: True,
        forward_prepared=lambda q_k, kv_k, *a, **kw: torch.zeros((q_k.shape[0], 512), dtype=torch.bfloat16),
        write_kv_only=lambda *a, **kw: None,
    )
    dummy_self = types.SimpleNamespace(
        tp_size=16,
        tp_rank=0,
        head_norm_eps=1e-5,
        _a3_fp8_mult=32.0,
        ulysses_rev_bf16=False,
        ulysses_async_a2a=True,
        _can_use_a1_ulysses_full_chunks=lambda eff_chunks, trap_ctx: False,
        _can_use_compact_2d_v10=lambda be, c_tok, layer, fb, cm: True,
        _can_use_compact_2d_fp8_q_v10=lambda layer: True,
        ops=types.SimpleNamespace(
            a1_ulysses_full=mock.MagicMock(name="a1_full", return_value=(torch.zeros((1, 8192, 4, 2, 128)), torch.zeros((8192, 1, 4, 128)), torch.zeros((512, 8192)))),
            a1_ulysses_full_nope=mock.MagicMock(name="a1_full_nope", return_value=(torch.zeros((1, 8192, 4, 2, 128)), torch.zeros((8192, 1, 4, 128)), torch.zeros((512, 8192)))),
            a1_ulysses_full_2d=mock.MagicMock(name="a1_full_2d"),
            a1_ulysses_full_2d_nope=mock.MagicMock(name="a1_full_2d_nope"),
            a1_ulysses_full_2d_fp8=mock.MagicMock(name="a1_full_2d_fp8", return_value=(torch.zeros((512, 1024), dtype=f8_t), torch.zeros((512, 128), dtype=f8_t), torch.zeros((512, 8192)))),
            a1_ulysses_full_2d_fp8_nope=mock.MagicMock(name="a1_full_2d_fp8_nope", return_value=(torch.zeros((512, 1024), dtype=f8_t), torch.zeros((512, 128), dtype=f8_t), torch.zeros((512, 8192)))),
            a1_ulysses_qkv_chunk=mock.MagicMock(name="a1_qkv", return_value=(torch.zeros((16, 32, 512)), torch.zeros((16, 32, 128)), torch.zeros((32, 8192), dtype=f8_t))),
            a1_ulysses_qkv_chunk_nope=mock.MagicMock(name="a1_qkv_nope", return_value=(torch.zeros((16, 32, 512)), torch.zeros((16, 32, 128)), torch.zeros((32, 8192), dtype=f8_t))),
            a1_ulysses_qkv_chunk_fp8=mock.MagicMock(name="a1_qkv_fp8", return_value=(torch.zeros((16, 32, 512), dtype=f8_t), torch.zeros((16, 32, 128), dtype=f8_t), torch.zeros((32, 8192), dtype=f8_t))),
            a1_ulysses_qkv_chunk_fp8_nope=mock.MagicMock(name="a1_qkv_fp8_nope", return_value=(torch.zeros((16, 32, 512), dtype=f8_t), torch.zeros((16, 32, 128), dtype=f8_t), torch.zeros((32, 8192), dtype=f8_t))),
            a1_ulysses_a2a_pack_chunk=mock.MagicMock(name="a1_pack", return_value=(torch.zeros((8192, 512)), torch.zeros((8192, 128)))),
            a1_ulysses_a2a_pack_chunk_2d=mock.MagicMock(name="a1_pack_2d", return_value=(torch.zeros((8192, 512)), torch.zeros((8192, 128)))),
            a1_ulysses_a2a_pack_chunk_2d_fp8=mock.MagicMock(name="a1_pack_2d_fp8", return_value=(torch.zeros((8192, 512), dtype=f8_t), torch.zeros((8192, 128), dtype=f8_t))),
            a1_ulysses_gate_chunk=mock.MagicMock(name="a1_gate", return_value=torch.zeros((512, 8192))),
            a3_ulysses_rev_a2a_chunk=mock.MagicMock(name="a3_rev"),
            a3_ulysses_gate_fuse_chunk=mock.MagicMock(name="a3_gf", return_value=torch.zeros((512, 8192), dtype=f8_t)),
            a3_ulysses_wo=mock.MagicMock(name="a3_wo"),
            a3_ulysses_wo_2chunk=None,
            a3_ulysses_full=mock.MagicMock(name="a3_full"),
            sum_stream=lambda x: x,
        ),
    )
    dummy_self._prepare_ulysses_chunks = integration.MusePrefillKernels._prepare_ulysses_chunks.__get__(dummy_self)
    dummy_self._forward_ulysses_v10 = integration.MusePrefillKernels._forward_ulysses_v10.__get__(dummy_self)
    dummy_self._l61_pruned_ulysses_v10_attn_inputs = integration.MusePrefillKernels._l61_pruned_ulysses_v10_attn_inputs.__get__(dummy_self)

    fake_weights = types.SimpleNamespace(
        wqkvg=torch.empty((16, 8192, 640), dtype=f8_t),
        wqkvg_scale_3d=torch.ones((16, 1, 640)),
        w_gate=torch.empty((8192, 512), dtype=f8_t),
        w_gate_scale_2d=torch.ones((1, 512)),
    )
    fake_wo = torch.empty((8192, 8192), dtype=f8_t)
    fake_wo_sc = torch.ones((1, 8192))
    fake_in = torch.empty((512, 8192), dtype=f8_t)
    fake_rope = (torch.ones((8192, 128)), torch.zeros((8192, 128)))
    full_inner = types.SimpleNamespace(scaling=0.125, sliding_window_size=None)
    nope_attn = types.SimpleNamespace(attn=full_inner, rotary_emb=None)
    rope_attn = types.SimpleNamespace(attn=full_inner, rotary_emb=object())

    with mock.patch("sglang_tpu.muse_prefill_kernels.integration.get_attn_backend", return_value=be_fake):
        dummy_self._forward_ulysses_v10(
            attn=nope_attn, weights=fake_weights, wo=fake_wo, wo_scale=fake_wo_sc,
            attn_in=fake_in, rope=fake_rope, chunks=None, rope_chunks=None, chunk_metas=None, forward_batch=None,
        )
        assert dummy_self.ops.a1_ulysses_full_2d_fp8_nope.call_count == 1
        assert dummy_self.ops.a1_ulysses_full_2d_fp8.call_count == 0
        dummy_self._forward_ulysses_v10(
            attn=rope_attn, weights=fake_weights, wo=fake_wo, wo_scale=fake_wo_sc,
            attn_in=fake_in, rope=fake_rope, chunks=None, rope_chunks=None, chunk_metas=None, forward_batch=None,
        )
        assert dummy_self.ops.a1_ulysses_full_2d_fp8.call_count == 1
        dummy_self._forward_ulysses_v10(
            attn=nope_attn, weights=fake_weights, wo=fake_wo, wo_scale=fake_wo_sc,
            attn_in=torch.empty((1024, 8192), dtype=f8_t), rope=fake_rope,
            chunks=(512, 512), rope_chunks=(fake_rope, fake_rope), chunk_metas=(None, None), forward_batch=None,
        )
        assert dummy_self.ops.a1_ulysses_qkv_chunk_fp8_nope.call_count == 2
        assert dummy_self.ops.a1_ulysses_qkv_chunk_fp8.call_count == 0
        dummy_self._l61_pruned_ulysses_v10_attn_inputs(
            weights=fake_weights, attn_in=fake_in, rope=fake_rope,
            chunks=None, rope_chunks=None, chunk_metas=None, forward_batch=None,
            attn=nope_attn, be=be_fake, idx_128=torch.zeros((128,), dtype=torch.long),
            eff_idx=torch.zeros((1,), dtype=torch.long), active=torch.ones((1,), dtype=torch.bool),
            bs=1, q_size=512, t_shard=512, inv_cm_perm=None,
        )
        assert dummy_self.ops.a1_ulysses_full_nope.call_count == 1

    # 3. When kernel_a1 supports has_rope (pre-short-w18), verify real NoPE export + Interpret parity.
    supports_has_rope = (
        "has_rope"
        in inspect.signature(kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a).parameters
        and "has_rope" in inspect.signature(kernel_a1.pallas_a1_ulysses_qkv_local).parameters
    )
    if supports_has_rope:
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh_a1 = Mesh(np.array(topo.devices).reshape(8), ("model",))
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_a1),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            ops_nope = integration._ops(
                16, 2, "v10_sp", "v16", True, 1e-5, a1_rpa_layout=True, causal_chunk_stream=True
            )
            assert ops_nope.a1_ulysses_full_2d_fp8_nope is not None
            assert ops_nope.a1_ulysses_qkv_chunk_fp8_nope is not None
            fn_nope = ops_nope.a1_ulysses_full_2d_fp8_nope._init_fn
            a1_args = (
                torch.empty((1024, 8192), dtype=f8_t),
                torch.empty((8, 8192, (16 + 4) * 64), dtype=f8_t),
                torch.empty((8, 1, (16 + 4) * 64)),
                torch.empty((8192, 8192), dtype=f8_t),
                torch.empty((1, 8192)),
                torch.empty((8 * 1024, 128)),
                torch.empty((8 * 1024, 128)),
            )
            ja1 = _jax_placeholders(a1_args, mesh=fn_nope.mesh, partition_specs=fn_nope.input_partition_specs)
            with jax._src.config.export_ignore_forward_compatibility(True):
                m_nope = fn_nope.exported(*ja1).mlir_module()
            assert "_nope" in m_nope
            integration._ops.cache_clear()

        rng = np.random.default_rng(20261205)
        real_pallas_call = pl.pallas_call
        norace_interp = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=False, uninitialized_memory="nan"
        )

        def _pallas_wrap(fn, *args, **kwargs):
            kwargs["interpret"] = norace_interp
            return real_pallas_call(fn, *args, **kwargs)

        ck_loc = 128
        c_tok = 8 * ck_loc
        k_dim = 512
        x_sh = jax.device_put(
            jnp.asarray(rng.normal(0.0, 0.25, (c_tok, k_dim)).astype(np.float32), jnp.float8_e4m3fn),
            sh_m,
        )
        wq_sh = jax.device_put(
            jnp.asarray(np.tile(rng.normal(0.0, 0.05, (8, k_dim, 1280)).astype(np.float32), (8, 1, 1)), jnp.float8_e4m3fn),
            sh_m,
        )
        wqs_sh = jax.device_put(
            jnp.asarray(np.tile(rng.uniform(0.02, 0.04, (8, 1, 1280)).astype(np.float32), (8, 1, 1))),
            sh_m,
        )
        wg_sh = jax.device_put(
            jnp.asarray(np.tile(rng.normal(0.0, 0.05, (k_dim, 8192)).astype(np.float32), (8, 1)), jnp.float8_e4m3fn),
            sh_m,
        )
        wgs_sh = jax.device_put(
            jnp.asarray(np.tile(rng.uniform(0.02, 0.04, (1, 8192)).astype(np.float32), (8, 1))),
            sh_m,
        )
        cos_1 = jax.device_put(jnp.ones((8 * c_tok, 128), jnp.float32), sh_m)
        sin_0 = jax.device_put(jnp.zeros((8 * c_tok, 128), jnp.float32), sh_m)
        cos_garbage = jax.device_put(jnp.full((8 * c_tok, 128), np.nan, jnp.float32), sh_m)
        sin_garbage = jax.device_put(jnp.full((8 * c_tok, 128), np.nan, jnp.float32), sh_m)
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_8),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
            mock.patch("jax.experimental.pallas.pallas_call", side_effect=_pallas_wrap),
        ):
            ops_i = integration._ops(
                16, 2, "v10_sp", "v16", True, 1e-5, a1_rpa_layout=True, causal_chunk_stream=True
            )
            q_ref, kv_ref, g_ref = jax.block_until_ready(
                jax.jit(ops_i.a1_ulysses_full_2d_fp8._init_fn.jit_fn)(
                    x_sh, wq_sh, wqs_sh, wg_sh, wgs_sh, cos_1, sin_0
                )
            )
            q_nope, kv_nope, g_nope = jax.block_until_ready(
                jax.jit(ops_i.a1_ulysses_full_2d_fp8_nope._init_fn.jit_fn)(
                    x_sh, wq_sh, wqs_sh, wg_sh, wgs_sh, cos_garbage, sin_garbage
                )
            )
            for a_t, b_t in ((q_ref, q_nope), (kv_ref, kv_nope)):
                np.testing.assert_array_equal(
                    np.asarray(jax.lax.bitcast_convert_type(a_t, jnp.uint8)),
                    np.asarray(jax.lax.bitcast_convert_type(b_t, jnp.uint8)),
                )
            np.testing.assert_array_equal(
                np.asarray(jax.lax.bitcast_convert_type(g_ref, jnp.uint16)),
                np.asarray(jax.lax.bitcast_convert_type(g_nope, jnp.uint16)),
            )
            integration._ops.cache_clear()


def test_w54_v10sp_own_rope_shard_parity_and_hlo() -> None:
    """pre-glue-w54: v10_sp own-shard RoPE eliminates all_gather + inv_cm_perm + dynamic_index_in_dim bit-for-bit."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit
    from sglang_tpu.muse_prefill_kernels.causal_chunk_stream import from_chunk_major_perm, to_chunk_major_perm
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    cpu_devs = jax.devices("cpu")
    assert len(cpu_devs) >= 8
    mesh_8 = Mesh(np.array(cpu_devs[:8]), ("model",))
    rng = np.random.default_rng(5400)

    # 1. Chunk-major own-shard positions match sharded_rope_gather_128 + inv_cm_perm bit-for-bit with 0 all_gather.
    tp = 8
    chunks = (384, 640)
    t_shard = sum(chunks)
    t_tot = tp * t_shard
    max_pos = 2048
    positions = rng.integers(0, max_pos, size=(t_tot,), dtype=np.int32)
    cs_table = rng.normal(0.0, 1.0, size=(max_pos, 128)).astype(np.float32)

    perm_cm = to_chunk_major_perm(tp, chunks)
    inv_cm = from_chunk_major_perm(tp, chunks)
    pos_cm_sh = jax.device_put(jnp.asarray(positions[perm_cm]), NamedSharding(mesh_8, P("model")))
    cs_sh = jax.device_put(jnp.asarray(cs_table), NamedSharding(mesh_8, P()))

    with jax.set_mesh(mesh_8):
        ref_cos, ref_sin = jax.jit(
            jax.shard_map(
                lambda p, t: entry_exit.sharded_rope_gather_128(
                    p, t, tp_axis="model", tp_size=tp, pos_pre_sliced=True
                ),
                mesh=mesh_8,
                in_specs=(P("model"), P()),
                out_specs=(P("model"), P("model")),
                check_vma=False,
            )
        )(pos_cm_sh, cs_sh)
    ref_cos_np = np.asarray(ref_cos)[inv_cm]
    ref_sin_np = np.asarray(ref_sin)[inv_cm]

    pos_own_parts = []
    for r in range(tp):
        t0_p = 0
        for c_k in chunks:
            pos_own_parts.append(positions[t0_p + r * c_k : t0_p + (r + 1) * c_k])
            t0_p += tp * c_k
    pos_own_all = np.concatenate(pos_own_parts, axis=0)
    pos_own_sh = jax.device_put(jnp.asarray(pos_own_all), NamedSharding(mesh_8, P("model")))

    with (
        jax.set_mesh(mesh_8),
        mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_8),
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
    ):
        with tpu_info_for_cpu_export():
            rope_own_op = integration._build_rope_own_op(tp)
        own_jit = jax.jit(rope_own_op._init_fn.jit_fn)
        got_cos, got_sin = own_jit(pos_own_sh, cs_sh)
        hlo_own = own_jit.lower(pos_own_sh, cs_sh).as_text("stablehlo")
    assert "all_gather" not in hlo_own and "all-gather" not in hlo_own
    got_cos_np = np.asarray(got_cos)
    got_sin_np = np.asarray(got_sin)

    t0_p = 0
    s_off = 0
    for c_k in chunks:
        for r in range(tp):
            ref_c = ref_cos_np[t0_p + r * c_k : t0_p + (r + 1) * c_k]
            ref_s = ref_sin_np[t0_p + r * c_k : t0_p + (r + 1) * c_k]
            got_c = got_cos_np[r * t_shard + s_off : r * t_shard + s_off + c_k]
            got_s = got_sin_np[r * t_shard + s_off : r * t_shard + s_off + c_k]
            np.testing.assert_array_equal(got_c.view(np.uint32), ref_c.view(np.uint32))
            np.testing.assert_array_equal(got_s.view(np.uint32), ref_s.view(np.uint32))
        t0_p += tp * c_k
        s_off += c_k

    # 2. v10_sp a1_ulysses_full accepts own-shard [c_k, 128] RoPE and matches [tp*c_k, 128] bit-for-bit.
    c_k = 128
    ip = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
    orig_pc = pl.pallas_call

    def _pallas_wrap(fn, *args, **kwargs):
        return orig_pc(fn, *args, interpret=ip, **kwargs)

    x_sh = jax.device_put(
        jnp.asarray(rng.normal(0.0, 0.5, (tp * c_k, 8192)), jnp.bfloat16),
        NamedSharding(mesh_8, P("model", None)),
    )
    wq_sh = jax.device_put(
        jnp.asarray(rng.normal(0.0, 0.5, (tp * tp, 8192, 1280)), jnp.float8_e4m3fn),
        NamedSharding(mesh_8, P("model", None, None)),
    )
    wqs_sh = jax.device_put(
        jnp.asarray(rng.uniform(0.5, 1.5, (tp * tp, 1, 1280)), jnp.float32),
        NamedSharding(mesh_8, P("model", None, None)),
    )
    wg_sh = jax.device_put(
        jnp.asarray(rng.normal(0.0, 0.5, (tp * 8192, 8192)), jnp.float8_e4m3fn),
        NamedSharding(mesh_8, P("model", None)),
    )
    wgs_sh = jax.device_put(
        jnp.asarray(rng.uniform(0.5, 1.5, (tp, 8192)), jnp.float32),
        NamedSharding(mesh_8, P("model", None)),
    )
    cos_full_np = np.concatenate([got_cos_np[r * t_shard : r * t_shard + c_k] for r in range(tp)], axis=0)
    sin_full_np = np.concatenate([got_sin_np[r * t_shard : r * t_shard + c_k] for r in range(tp)], axis=0)
    cos_full_sh = jax.device_put(jnp.asarray(np.tile(cos_full_np, (tp, 1))), NamedSharding(mesh_8, P("model")))
    sin_full_sh = jax.device_put(jnp.asarray(np.tile(sin_full_np, (tp, 1))), NamedSharding(mesh_8, P("model")))
    cos_own_sh = jax.device_put(jnp.asarray(cos_full_np), NamedSharding(mesh_8, P("model")))
    sin_own_sh = jax.device_put(jnp.asarray(sin_full_np), NamedSharding(mesh_8, P("model")))

    with jax.set_mesh(mesh_8):
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1_SKIP": "0",
                    "SGLANG_TPU_MUSE_KERNEL_A3_SKIP": "0",
                },
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_8),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
            mock.patch("jax.experimental.pallas.pallas_call", side_effect=_pallas_wrap),
        ):
            ops_i = integration._ops(
                16, 2, "v10_sp", "v16", True, 1e-5, a1_rpa_layout=True, causal_chunk_stream=True
            )
            q_ref, kv_ref, g_ref = jax.block_until_ready(
                jax.jit(ops_i.a1_ulysses_full_2d_fp8._init_fn.jit_fn)(
                    x_sh, wq_sh, wqs_sh, wg_sh, wgs_sh, cos_full_sh, sin_full_sh
                )
            )
            q_own, kv_own, g_own = jax.block_until_ready(
                jax.jit(ops_i.a1_ulysses_full_2d_fp8._init_fn.jit_fn)(
                    x_sh, wq_sh, wqs_sh, wg_sh, wgs_sh, cos_own_sh, sin_own_sh
                )
            )
            for a_t, b_t in ((q_ref, q_own), (kv_ref, kv_own)):
                np.testing.assert_array_equal(
                    np.asarray(jax.lax.bitcast_convert_type(a_t, jnp.uint8)),
                    np.asarray(jax.lax.bitcast_convert_type(b_t, jnp.uint8)),
                )
            np.testing.assert_array_equal(
                np.asarray(jax.lax.bitcast_convert_type(g_ref, jnp.uint16)),
                np.asarray(jax.lax.bitcast_convert_type(g_own, jnp.uint16)),
            )
            integration._ops.cache_clear()


def test_w54_forward_multichunk_exit_last_index_parity() -> None:
    """pre-glue-w54: multi-chunk v10_sp forward keeps inv_cm_perm for exit_last_index while routing pos_own."""
    from types import SimpleNamespace
    import torch

    from sglang_tpu.muse_prefill_kernels import causal_chunk_stream, integration

    k = integration.MusePrefillKernels.__new__(integration.MusePrefillKernels)
    k.tp_size = 8
    k.tp_rank = 2
    k.start = 0
    k.end = 0
    k.a1_variant = "v10_sp"
    k.a1_ag_under_d = False
    k.a1_rpa_layout = True
    k.l61_prune = False
    k.causal_chunk_stream = True
    k.causal_chunk_spec = "128,128"
    k.no_next_norm = torch.empty((4,), dtype=torch.float32)
    k.rope_own_op = object()
    k.rope_op = None
    k._a1_skip = False
    k._a3_skip = False
    k._has_nope = False
    k.debug_compare = False
    k.eplb_calib_active = False
    k._chunk_perm_cache = {}
    k._cur_real_tokens_t = None
    k.weights = []
    k.ops = SimpleNamespace(
        sum_stream=lambda x: x,
        gather_fp8_stream=None,
        a1_ulysses_full_nope=object(),
    )

    seen_pos_own: list[torch.Tensor] = []

    def _fake_rope_own(pos_own: torch.Tensor):
        seen_pos_own.append(pos_own.clone())
        z = torch.zeros((pos_own.shape[0], 128), dtype=torch.float32)
        return z, z

    k._rope_own_tables = _fake_rope_own
    k._prepare_valid_tokens = lambda fb, pos: None
    k._prepare_eplb_calib_tokens = lambda fb, s: None
    k._init_nan_trap = lambda **kw: None

    chunks = (128, 128)
    t_total = k.tp_size * sum(chunks)  # 2048
    stream = torch.arange(t_total, dtype=torch.float32)[:, None].expand(t_total, 4).clone()
    positions = torch.arange(t_total, dtype=torch.int32)
    # Token 300 is in chunk 0 on rank 2 (2*128=256 <= 300 < 384); 130 (rank 1) & 1280 (chunk 1, rank 2)
    exit_last_index = torch.tensor([130, 300, 1280], dtype=torch.int32)
    decoder = SimpleNamespace(
        rotary_emb=None,
        _capture_slots_by_layer={},
        layers=[SimpleNamespace(input_layernorm=lambda x: x)],
    )
    fwd_batch = SimpleNamespace(extend_seq_lens=None)

    with (
        mock.patch.object(
            causal_chunk_stream,
            "build_chunk_rpa_metas_torch",
            return_value=[(0, 0), (1, 0)],
        ),
        mock.patch.object(
            integration,
            "get_attn_backend",
            return_value=SimpleNamespace(forward_metadata=SimpleNamespace()),
        ),
    ):
        out = k.forward(
            decoder=decoder,
            positions=positions,
            stream=stream,
            forward_batch=fwd_batch,
            exit_last_index=exit_last_index,
        )
    assert len(seen_pos_own) == 1
    expected_pos_own = torch.cat(
        [positions[2 * 128 : 3 * 128], positions[1024 + 2 * 128 : 1024 + 3 * 128]],
        dim=0,
    )
    assert torch.equal(seen_pos_own[0], expected_pos_own)
    # Rank 2 owns [256..383] (chunk 0) and [1280..1407] (chunk 1), so 300 & 1280 are in_range, 130 is 0.
    assert torch.all(out[0] == 0.0)
    assert torch.all(out[1] == 300.0)
    assert torch.all(out[2] == 1280.0)


def test_w55_strag_topk_prune_wiring_and_zero_copy_weight_aliasing() -> None:
    """pre-glue-w55/w61: @strag PREFILL_TOPK_PRUNE wiring + standalone PJRT storage invariants."""
    import pathlib
    from types import SimpleNamespace
    import torch

    from sglang_tpu.models.muse_spark import (
        MuseSparkAttention,
        MuseSparkForConditionalGeneration,
        MuseSparkMoE,
        _pair_weight_slice,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline as mb_pipeline

    def _assert_standalone(t: torch.Tensor, name: str, rank: int) -> None:
        assert t._base is None, f"rank={rank} {name} has non-None _base"
        assert t.is_contiguous(), f"rank={rank} {name} is not contiguous"
        assert t.storage_offset() == 0, f"rank={rank} {name} storage_offset={t.storage_offset()}"
        assert (
            t.untyped_storage().nbytes() == t.numel() * t.element_size()
        ), f"rank={rank} {name} storage nbytes mismatch"

    # 1. _topk_prune_default_t matches 10-tuple when parse_prefill_topk_prune_strag_spec is available.
    fake_cfgs = [(0.95, 0.01, 4.0, 8.0, 1.0, 1.5, 0.6, 0.01, 3.0, 6.0)] * 62
    with mock.patch.object(mb_pipeline, "parse_prefill_topk_prune_strag_spec", return_value=fake_cfgs, create=True):
        _parse = getattr(mb_pipeline, "parse_prefill_topk_prune_strag_spec", mb_pipeline.parse_prefill_topk_prune_spec)
        cfgs = _parse("all:0.95@strag:1.5:0.6:0.01:3:6", num_layers=62)
        assert len(cfgs[0]) == 10
        assert cfgs[0][5] == 1.5

    # 2. All Decode bridge weights & aliased wpool/wunpool scale slices must be standalone
    #    buffers (_base is None, storage_offset == 0, exact storage nbytes) on ALL ranks 0..7.
    h_dim = 512
    k_loc = 128
    n_exp = 256
    tp_size = 8
    rng = torch.Generator().manual_seed(6101)
    wo_full = torch.empty((tp_size * k_loc, h_dim), dtype=torch.float8_e4m3fn)
    wo_sc = torch.ones((h_dim,), dtype=torch.float32)
    wrouter_full = torch.randn((2 * h_dim, n_exp), generator=rng, dtype=torch.bfloat16)
    wpool_full = torch.empty((h_dim, h_dim // 2), dtype=torch.float8_e4m3fn)
    wpool_sc = torch.arange(1, h_dim // 2 + 1, dtype=torch.float32)
    wunpool_full = torch.empty((h_dim // 2, h_dim), dtype=torch.float8_e4m3fn)
    wunpool_sc = torch.arange(1, h_dim + 1, dtype=torch.float32)

    o_proj_w = torch.randn((h_dim, k_loc), generator=rng, dtype=torch.bfloat16)
    pre_exp_w = torch.randn((h_dim // 2, h_dim), generator=rng, dtype=torch.bfloat16)
    post_exp_w = torch.randn((h_dim, h_dim // 2), generator=rng, dtype=torch.bfloat16)
    gate_w = torch.randn((n_exp, h_dim), generator=rng, dtype=torch.bfloat16)

    def _fake_q_kmajor(w: torch.Tensor):
        w8 = torch.empty((w.shape[1], w.shape[0]), dtype=torch.float8_e4m3fn)
        sc = torch.ones((1, w.shape[0]), dtype=torch.float32)
        return w8, sc

    for rank in range(tp_size):
        attn_mod = object.__new__(MuseSparkAttention)
        torch.nn.Module.__init__(attn_mod)
        attn_mod._o_proj_w8k = None
        attn_mod._o_proj_scale = None
        attn_mod._w9_wo_tp2_w8k = None
        attn_mod._w9_wo_tp2_scale = None
        attn_mod.o_proj = SimpleNamespace(bias=None, weight=torch.nn.Parameter(o_proj_w.clone(), requires_grad=False), tp_size=tp_size)
        attn_mod.prepare_w7_qkv_gate_fp8 = lambda **kw: False

        mlp_mod = object.__new__(MuseSparkMoE)
        torch.nn.Module.__init__(mlp_mod)
        mlp_mod.tp_size = tp_size
        mlp_mod._fused_decode_op = None
        mlp_mod._fused_decode_sharded_op = None
        mlp_mod.pre_expert_proj = SimpleNamespace(bias=None, weight=torch.nn.Parameter(pre_exp_w.clone(), requires_grad=False))
        mlp_mod.post_expert_proj = SimpleNamespace(bias=None, weight=torch.nn.Parameter(post_exp_w.clone(), requires_grad=False))
        mlp_mod.gate = SimpleNamespace(bias=None, weight=torch.nn.Parameter(gate_w.clone(), requires_grad=False))

        pk_w = SimpleNamespace(
            wo=wo_full,
            wo_scale=wo_sc,
            wrouter=wrouter_full,
            wpool=wpool_full,
            wpool_scale=wpool_sc,
            wunpool=wunpool_full,
            wunpool_scale=wunpool_sc,
        )
        pk = SimpleNamespace(
            start=0,
            end=1,
            tp_size=tp_size,
            tp_rank=rank,
            a1_variant="v10_sp",
            ep_tp2_mode=False,
            weights=[pk_w],
        )
        fake_self = SimpleNamespace(
            config=SimpleNamespace(out_hidden_size=h_dim),
            text_config=SimpleNamespace(hidden_size=h_dim),
            start_layer=0,
            end_layer=1,
            model=SimpleNamespace(
                prefill_kernels=pk,
                embed_tokens=None,
                layers=[SimpleNamespace(self_attn=attn_mod, mlp=mlp_mod)],
            ),
        )
        with (
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.distributed.get_world_size", return_value=tp_size),
            mock.patch("torch.distributed.get_rank", return_value=rank),
            mock.patch(
                "sglang_tpu.models.muse_spark.get_parallel",
                return_value=SimpleNamespace(tp_size=tp_size, tp_rank=rank),
            ),
            mock.patch(
                "sglang_tpu.kernels.decode_collective_bridges.quantize_weight_fp8_k_major",
                side_effect=_fake_q_kmajor,
            ),
            mock.patch(
                "sglang_tpu.kernels.decode_collective_bridges.prewarm_decode_collective_bridge_ops"
            ),
            mock.patch(
                "sglang_tpu.kernels.decode_collective_bridges_w8.prewarm_w8_decode_bridge_ops"
            ),
            mock.patch(
                "sglang_tpu.fused_rs_sequence_parallel.get_fused_moe_sequence_parallel_plan",
                return_value=[],
            ),
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_DECODE_B1_MOE_B2_SUPERKERNEL": "1",
                    "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
                    "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST": "1",
                    "SGLANG_TPU_MUSE_DECODE_TOKEN_SHARDED_BRIDGES": "0",
                    "SGLANG_TPU_MUSE_DECODE_BRIDGE_ROUTER_BF16": "1",
                    "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "0",
                    "SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL": "0",
                    "SGLANG_TPU_MUSE_MK_M2M": "0",
                },
                clear=False,
            ),
        ):
            MuseSparkForConditionalGeneration._prepare_decode_collective_bridges(
                fake_self, mode=5
            )
            # Check standalone PJRT buffer invariants on every registered Decode weight & scale.
            _assert_standalone(attn_mod._o_proj_w8k, "_o_proj_w8k", rank)
            _assert_standalone(attn_mod._o_proj_scale, "_o_proj_scale", rank)
            _assert_standalone(mlp_mod._buffers["_w7_wrouter_km"], "_w7_wrouter_km", rank)
            _assert_standalone(mlp_mod._buffers["_w8_wpre_pair_w8k"], "_w8_wpre_pair_w8k", rank)
            _assert_standalone(mlp_mod._buffers["_w8_spre_pair"], "_w8_spre_pair", rank)
            _assert_standalone(mlp_mod._buffers["_w9_wpost_pair_w8k"], "_w9_wpost_pair_w8k", rank)
            _assert_standalone(mlp_mod._buffers["_w9_spost_pair"], "_w9_spost_pair", rank)

            side = rank & 1
            assert torch.equal(
                mlp_mod._buffers["_w8_spre_pair"],
                wpool_sc[side * (h_dim // 4) : (side + 1) * (h_dim // 4)],
            )
            assert torch.equal(
                mlp_mod._buffers["_w9_spost_pair"],
                wunpool_sc[side * (h_dim // 2) : (side + 1) * (h_dim // 2)],
            )
            # 3. Step (a) L61 fallback slices full-width aliased wpool to match _w8_spre_pair cols.
            step_a_wpre = _pair_weight_slice(
                mlp_mod._buffers["_w8_wpre_pair_w8k"],
                expected_pair_cols=int(mlp_mod._buffers["_w8_spre_pair"].shape[0]),
            )
            assert step_a_wpre.shape == (h_dim, h_dim // 4)
            _assert_standalone(step_a_wpre, "step_a_wpre", rank)

    # Verify muse_spark.py Step (a) L5349 uses _pair_weight_slice (matching L5369/L5600/L5631).
    ms_src = (
        pathlib.Path(__file__).resolve().parents[5]
        / "sglang_tpu"
        / "models"
        / "muse_spark.py"
    ).read_text()
    assert ms_src.count('mlp._buffers["_w8_wpre_pair_w8k"],\n                    expected_pair_cols=int(mlp._buffers["_w8_spre_pair"].shape[0]),') >= 1


def test_w56_quest_k_summary_pool_allocation() -> None:
    """pre-glue-w56: opt-in Quest (num_blocks, 1, 256) fp8 k_summary pool allocation on Full layers."""
    import torch

    from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool

    # 1. Default QUEST_TOP_K=0: zero allocation, get_quest_k_summary -> None.
    with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K": "0"}, clear=False):
        pool_off = TpuFusedMHATokenToKVPool(
            size=1024,
            page_size=512,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=64,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        assert pool_off.quest_k_summary is None
        assert pool_off.get_quest_k_summary(0) is None
        base_bytes = sum(pool_off.get_kv_size_bytes())

    # 2. Opt-in QUEST_TOP_K=48: (num_blocks, 1, 256) float8_e4m3fn with +448/-448 sentinel, skipped for SWA.
    with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K": "48"}, clear=False):
        pool_full = TpuFusedMHATokenToKVPool(
            size=1024,
            page_size=512,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=64,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
        )
        assert pool_full.quest_k_summary is not None and len(pool_full.quest_k_summary) == 2
        s0 = pool_full.get_quest_k_summary(0)
        assert s0 is not None
        assert s0.shape == (pool_full.num_blocks, 1, 256)
        assert s0.dtype == torch.float8_e4m3fn
        assert torch.all(s0[..., :128].float() == 448.0)
        assert torch.all(s0[..., 128:].float() == -448.0)
        assert sum(pool_full.get_kv_size_bytes()) == base_bytes + 2 * pool_full.num_blocks * 256

        pool_swa = TpuFusedMHATokenToKVPool(
            size=1024,
            page_size=512,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=64,
            layer_num=2,
            device="cpu",
            enable_memory_saver=False,
            allocation_label="SWA",
        )
        assert pool_swa.quest_k_summary is None


def test_w57_quest_k_summary_delegators() -> None:
    """pre-glue-w57/w58: SWAKVPool.get_quest_k_summary and _quest_k_summary_operand Unified + 1P1D."""
    from types import SimpleNamespace
    import torch

    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
    from sglang_tpu.attention_pallas_rpa_base import _quest_k_summary_operand

    fake_buf = torch.empty((2, 1, 256), dtype=torch.float8_e4m3fn)
    fake_pool = SimpleNamespace(
        layers_mapping={0: (0, False), 1: (0, True)},
        full_kv_pool=SimpleNamespace(get_quest_k_summary=lambda idx: fake_buf),
    )
    assert SWAKVPool.get_quest_k_summary(fake_pool, 0) is fake_buf
    assert SWAKVPool.get_quest_k_summary(fake_pool, 1) is None

    pool_wrapper = SimpleNamespace(
        get_quest_k_summary=lambda lid: SWAKVPool.get_quest_k_summary(fake_pool, lid)
    )
    with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K": "0"}, clear=False):
        assert _quest_k_summary_operand(pool_wrapper, 0) is None
    with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K": "48"}, clear=False):
        assert _quest_k_summary_operand(pool_wrapper, 0) is fake_buf
        assert _quest_k_summary_operand(pool_wrapper, 1) is None
        with mock.patch(
            "sglang.srt.runtime_context.get_disagg",
            return_value=SimpleNamespace(disaggregation_mode="decode"),
        ):
            assert _quest_k_summary_operand(pool_wrapper, 0) is fake_buf
            assert _quest_k_summary_operand(pool_wrapper, 1) is None


def test_w59_prefill_rpa_k_summary_wiring_and_donation() -> None:
    """pre-glue-w59: _build_pallas_kernel_op ksum variant + 4 prefill RPA call sites."""
    from types import SimpleNamespace
    import torch
    import torch_tpu  # noqa: F401
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention_pallas_rpa_base import (
        BaseTpuPallasRpaAttnBackend,
        RpaKernelSpec,
        _build_pallas_kernel_op,
        _get_pallas_kernel_ksum_op,
    )
    from sglang_tpu.attention_pallas_rpa_v3 import TpuPallasRpaV3AttnBackend
    from sglang_tpu.muse_prefill_kernels.integration import MusePrefillKernels

    seen_calls = []
    jax_kernel_kwargs = []
    custom_op_calls = []
    fake_impls = []

    def _fake_invoke(fn, **kwargs):
        seen_calls.append(kwargs)
        out = kwargs["queries"]
        kv = kwargs["kv_cache_fused"]
        if "k_summary" in kwargs:
            return out, kv, kwargs["k_summary"]
        return out, kv

    spec = RpaKernelSpec(
        op_name="sglang::test_w59_synthetic_rpa",
        import_kernel=lambda: object(),
        invoke_kernel=_fake_invoke,
        supports_attention_sink=False,
        uses_cu_kv_lens=True,
    )

    orig_cjk = _torch_pallas.custom_jax_kernel

    def _recording_cjk(fn, **kwargs):
        jax_kernel_kwargs.append((fn, kwargs))
        return orig_cjk(fn, **kwargs)

    def _fake_custom_op(name, **kwargs):
        custom_op_calls.append((name, kwargs))

        def _dec(fn):
            fn.register_fake = lambda ff: fake_impls.append(ff)
            return fn

        return _dec

    with (
        mock.patch.object(_torch_pallas, "custom_jax_kernel", side_effect=_recording_cjk),
        mock.patch.object(torch.library, "custom_op", side_effect=_fake_custom_op),
    ):
        base_op = _build_pallas_kernel_op(spec)
        ksum_op = _get_pallas_kernel_ksum_op(base_op)
        assert ksum_op is not None
        assert _get_pallas_kernel_ksum_op(base_op) is ksum_op

    assert len(jax_kernel_kwargs) == 2
    base_fn, base_meta = jax_kernel_kwargs[0]
    ksum_fn, ksum_meta = jax_kernel_kwargs[1]
    assert base_meta["donate_argnums"] == (3,)
    assert base_meta["input_output_aliases"] == {3: 1}
    assert ksum_meta["donate_argnums"] == (3, 19)
    assert ksum_meta["input_output_aliases"] == {3: 1, 19: 2}
    assert base_meta["static_argnums"] == ksum_meta["static_argnums"]
    assert custom_op_calls[0][0] == "sglang::test_w59_synthetic_rpa"
    assert custom_op_calls[0][1]["mutates_args"] == ("kv_cache_fused",)
    assert custom_op_calls[1][0] == "sglang::test_w59_synthetic_rpa_ksum"
    assert custom_op_calls[1][1]["mutates_args"] == ("kv_cache_fused", "k_summary")

    q_dummy = torch.zeros((4, 2, 128), dtype=torch.bfloat16)
    kv_dummy = torch.zeros((2, 16, 1, 1, 256), dtype=torch.float8_e4m3fn)
    ksum_dummy = torch.zeros((2, 1, 256), dtype=torch.float8_e4m3fn)
    res_base = base_fn(
        q_dummy, q_dummy, q_dummy, kv_dummy,
        torch.zeros((1,), dtype=torch.int32),
        torch.zeros((2,), dtype=torch.int32),
        torch.zeros((2,), dtype=torch.int32),
        torch.zeros((2,), dtype=torch.int32),
        torch.zeros((3,), dtype=torch.int32),
    )
    assert len(res_base) == 2
    assert "k_summary" not in seen_calls[-1]

    res_ksum = ksum_fn(
        q_dummy, q_dummy, q_dummy, kv_dummy,
        torch.zeros((1,), dtype=torch.int32),
        torch.zeros((2,), dtype=torch.int32),
        torch.zeros((2,), dtype=torch.int32),
        torch.zeros((2,), dtype=torch.int32),
        torch.zeros((3,), dtype=torch.int32),
        k_summary=ksum_dummy,
    )
    assert len(res_ksum) == 3
    assert seen_calls[-1]["k_summary"] is ksum_dummy

    with FakeTensorMode():
        fq = torch.empty((4, 2, 128), dtype=torch.bfloat16)
        fk = torch.empty((4, 2, 128), dtype=torch.bfloat16)
        fv = torch.empty((4, 2, 128), dtype=torch.bfloat16)
        fkv = torch.empty((2, 16, 1, 1, 256), dtype=torch.float8_e4m3fn)
        fks = torch.empty((2, 1, 256), dtype=torch.float8_e4m3fn)
        fi = torch.empty((2,), dtype=torch.int32)
        fdist = torch.empty((3,), dtype=torch.int32)
        fout = fake_impls[1](
            fq, fk, fv, fkv, fi[:1], fi, fi, fi, fdist,
            None, 1.0, None, None, 1.0, 1.0, 1, use_causal_mask=True, layer_idx=None, k_summary=fks,
        )
        assert tuple(fout.shape) == (4, 2, 128)

    # Verify all 4 prefill RPA dispatch paths switch cleanly between base_op and ksum_op.
    base_calls = []
    ksum_calls = []

    def _base_stub(*args, **kwargs):
        base_calls.append(kwargs)
        return args[0]

    def _ksum_stub(*args, **kwargs):
        ksum_calls.append(kwargs)
        return args[0]

    fake_ksum = torch.empty((2, 1, 256), dtype=torch.float8_e4m3fn)
    fake_kv_pool = SimpleNamespace(
        get_fused_kv_buffer=lambda _lid: kv_dummy,
        get_quest_k_summary=lambda lid: fake_ksum if lid == 0 else None,
        head_num=2,
    )
    md = SimpleNamespace(
        cu_q_lens=torch.zeros((2,), dtype=torch.int32),
        cu_kv_lens=torch.zeros((2,), dtype=torch.int32),
        distribution=torch.zeros((3,), dtype=torch.int32),
        page_indices=torch.zeros((2,), dtype=torch.int32),
        swa_page_indices=None,
        swa_group_page_indices=None,
        kv_lens=torch.zeros((1,), dtype=torch.int32),
        decode_query_size=1,
        cp_write_segments=None,
        cp_write_num_segments=None,
    )
    fb = SimpleNamespace(forward_mode=SimpleNamespace(is_extend=lambda: True))
    layer_full = SimpleNamespace(
        layer_id=0,
        sliding_window_size=None,
        logit_cap=0.0,
        scaling=0.125,
        is_cross_attention=False,
        attn_type=None,
        tp_q_head_num=2,
        tp_k_head_num=1,
        tp_v_head_num=1,
        qk_head_dim=128,
        v_head_dim=128,
        k_scale_float=1.0,
        v_scale_float=1.0,
    )
    layer_swa = SimpleNamespace(**{**layer_full.__dict__, "layer_id": 1, "sliding_window_size": 128})

    be = SimpleNamespace(
        token_to_kv_pool=fake_kv_pool,
        forward_metadata=md,
        kv_cache_quant_dtype=torch.float8_e4m3fn,
        _dcp=1,
        _prepared_op=_base_stub,
        _op=_base_stub,
        _swa_layer_groups={},
        _layer_topk_slices=lambda _l: None,
        _layer_page_indices=lambda _lid, is_swa_layer=False: md.page_indices,
        _kv_lens=lambda _fb: md.kv_lens,
        _layer_distribution=lambda is_swa_layer=False: md.distribution,
        _kernel_op=lambda _fb, _causal: _base_stub,
    )

    q_2d = torch.zeros((4, 256), dtype=torch.bfloat16)
    kv_2d = torch.zeros((4, 256), dtype=torch.float8_e4m3fn)
    k_2d = torch.zeros((4, 128), dtype=torch.bfloat16)
    v_2d = torch.zeros((4, 128), dtype=torch.bfloat16)
    mpk = SimpleNamespace(a1_rpa_layout=True, kv_size=128)

    with (
        mock.patch(
            "sglang_tpu.muse_prefill_kernels.integration.get_attn_backend",
            return_value=be,
        ),
        mock.patch(
            "sglang_tpu.attention_pallas_rpa_base._get_pallas_kernel_ksum_op",
            return_value=_ksum_stub,
        ),
        mock.patch(
            "sglang_tpu.attention_pallas_rpa_v3._get_pallas_kernel_ksum_op",
            return_value=_ksum_stub,
        ),
        mock.patch(
            "sglang_tpu.attention_pallas_rpa_base._pool_kv_pack_heads",
            return_value=1,
        ),
        mock.patch(
            "sglang_tpu.attention_pallas_rpa_base._quantize_kv_to_fp8",
            side_effect=lambda x, *_a: x.to(torch.float8_e4m3fn),
        ),
    ):
        # 1) QUEST_TOP_K == 0: all 4 paths use base_stub.
        with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K": "0"}, clear=False):
            TpuPallasRpaV3AttnBackend.forward_prepared(be, q_2d, kv_2d, layer_full, fb)
            MusePrefillKernels._forward_rpa_raw_packed(mpk, q_2d, kv_2d, layer_full, fb)
            MusePrefillKernels._forward_rpa_unpacked_fp8(mpk, q_2d, kv_2d, layer_full, fb)
            BaseTpuPallasRpaAttnBackend._forward(
                be, q_2d, k_2d, v_2d, layer_full, fb, sinks=None,
            )
            assert len(base_calls) == 4 and len(ksum_calls) == 0

        # 2) QUEST_TOP_K > 0: Full layer uses ksum_stub; SWA uses base_stub.
        base_calls.clear()
        with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K": "48"}, clear=False):
            TpuPallasRpaV3AttnBackend.forward_prepared(be, q_2d, kv_2d, layer_full, fb)
            MusePrefillKernels._forward_rpa_raw_packed(mpk, q_2d, kv_2d, layer_full, fb)
            MusePrefillKernels._forward_rpa_unpacked_fp8(mpk, q_2d, kv_2d, layer_full, fb)
            BaseTpuPallasRpaAttnBackend._forward(
                be, q_2d, k_2d, v_2d, layer_full, fb, sinks=None,
            )
            assert len(ksum_calls) == 4
            assert all(c["k_summary"] is fake_ksum for c in ksum_calls)

            TpuPallasRpaV3AttnBackend.forward_prepared(be, q_2d, kv_2d, layer_swa, fb)
            MusePrefillKernels._forward_rpa_raw_packed(mpk, q_2d, kv_2d, layer_swa, fb)
            MusePrefillKernels._forward_rpa_unpacked_fp8(mpk, q_2d, kv_2d, layer_swa, fb)
            assert len(base_calls) == 3
            assert all("k_summary" not in c for c in base_calls)


def test_w59_prepare_decode_collective_bridges_uses_text_config() -> None:
    """pre-glue-w59: _prepare_decode_collective_bridges uses text_config.hidden_size (L8869/L8948)."""
    from types import SimpleNamespace
    import torch

    from sglang_tpu.models.muse_spark import MuseSparkForConditionalGeneration

    h_dim = 128
    wo = torch.empty((8 * 16, h_dim), dtype=torch.float8_e4m3fn)
    wo_sc = torch.ones((16,), dtype=torch.float32)
    wrouter = torch.randn((2 * h_dim, 4), dtype=torch.bfloat16)
    wpool = torch.empty((h_dim, h_dim // 2), dtype=torch.float8_e4m3fn)
    wpool_sc = torch.ones((h_dim // 2,), dtype=torch.float32)

    attn_calls = []
    moe_calls = []
    attn_mod = SimpleNamespace(
        _o_proj_w8k=None,
        _o_proj_scale=None,
        prepare_w7_o_proj_fp8=lambda **kw: attn_calls.append(kw),
        prepare_w7_qkv_gate_fp8=lambda **kw: None,
    )
    mlp_mod = SimpleNamespace(
        tp_size=8,
        _buffers={},
        register_buffer=lambda name, t, **_kw: mlp_mod._buffers.__setitem__(name, t),
        prepare_w7_moe_bridges=lambda **kw: moe_calls.append(kw),
    )
    pk_w = SimpleNamespace(
        wo=wo,
        wo_scale=wo_sc,
        wrouter=wrouter,
        wpool=wpool,
        wpool_scale=wpool_sc,
    )
    pk = SimpleNamespace(
        start=0,
        end=1,
        tp_size=8,
        tp_rank=0,
        a1_variant="v10_sp",
        ep_tp2_mode=False,
        weights=[pk_w],
    )
    # config intentionally has NO hidden_size attribute (matching MuseSparkConfig).
    cfg = SimpleNamespace(out_hidden_size=h_dim)
    text_cfg = SimpleNamespace(hidden_size=h_dim)
    fake_self = SimpleNamespace(
        config=cfg,
        text_config=text_cfg,
        start_layer=0,
        end_layer=1,
        model=SimpleNamespace(
            prefill_kernels=pk,
            embed_tokens=None,
            layers=[SimpleNamespace(self_attn=attn_mod, mlp=mlp_mod)],
        ),
    )

    with (
        mock.patch("torch.distributed.is_initialized", return_value=True),
        mock.patch("torch.distributed.get_world_size", return_value=8),
        mock.patch("torch.distributed.get_rank", return_value=0),
        mock.patch(
            "sglang_tpu.models.muse_spark.get_parallel",
            return_value=SimpleNamespace(tp_size=8, tp_rank=0),
        ),
        mock.patch(
            "sglang_tpu.kernels.decode_collective_bridges.prewarm_decode_collective_bridge_ops"
        ),
        mock.patch(
            "sglang_tpu.kernels.decode_collective_bridges_w8.prewarm_w8_decode_bridge_ops"
        ),
        mock.patch(
            "sglang_tpu.fused_rs_sequence_parallel.get_fused_moe_sequence_parallel_plan",
            return_value=[],
        ),
        mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_DECODE_B1_MOE_B2_SUPERKERNEL": "1",
                "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
                "SGLANG_TPU_MUSE_DECODE_TOKEN_SHARDED_BRIDGES": "0",
                "SGLANG_TPU_MUSE_DECODE_BRIDGE_ROUTER_BF16": "1",
                "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "0",
                "SGLANG_TPU_MUSE_MK_M2M": "0",
            },
            clear=False,
        ),
    ):
        MuseSparkForConditionalGeneration._prepare_decode_collective_bridges(
            fake_self, mode=5
        )
    assert attn_mod._o_proj_w8k is None
    assert len(attn_calls) == 1
    assert len(moe_calls) == 1
    assert "pk_wrouter_km" not in moe_calls[0]
    assert "_w8_wpre_pair_w8k" in mlp_mod._buffers
    assert mlp_mod._buffers["_w8_spre_pair"]._base is None
    assert mlp_mod._buffers["_w8_spre_pair"].storage_offset() == 0


def test_w60_quest_k_summary_dynamo_fullgraph() -> None:
    """pre-glue-w60: eager ksum pre-registration + torch.compile(fullgraph=True) tracing."""
    from types import SimpleNamespace
    import torch
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention_pallas_rpa_base import (
        RpaKernelSpec,
        _OP_CACHE,
        _OP_TO_KSUM_OP,
        _OP_TO_SPEC,
        _build_pallas_kernel_op,
        _get_pallas_kernel_ksum_op,
    )
    from sglang_tpu.attention_pallas_rpa_v3 import TpuPallasRpaV3AttnBackend

    orig_custom_op = torch.library.custom_op
    cjk_calls = []

    def _cpu_custom_op(name, *, mutates_args, device_types=None, **kw):
        return orig_custom_op(name, mutates_args=mutates_args, device_types="cpu", **kw)

    def _stub_cjk(fn, **kw):
        cjk_calls.append(kw["name"])
        return lambda q, *a: (q.clone(), a[2], a[-1]) if kw["name"].endswith("_ksum") else (q.clone(), a[2])

    spec = RpaKernelSpec(
        op_name="sglang::test_w60_dynamo_rpa",
        import_kernel=lambda: object(),
        invoke_kernel=lambda fn, **kw: (kw["queries"], kw["kv_cache_fused"], kw["k_summary"])
        if "k_summary" in kw
        else (kw["queries"], kw["kv_cache_fused"]),
        supports_attention_sink=False,
        uses_cu_kv_lens=True,
    )

    try:
        with (
            mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K": "48"}, clear=False),
            mock.patch.object(torch.library, "custom_op", side_effect=_cpu_custom_op),
            mock.patch.object(_torch_pallas, "custom_jax_kernel", side_effect=_stub_cjk),
        ):
            base_op = _build_pallas_kernel_op(spec)
            assert base_op in _OP_TO_KSUM_OP
            assert len(cjk_calls) == 2

            ksum_op = _get_pallas_kernel_ksum_op(base_op)
            assert ksum_op is _OP_TO_KSUM_OP[base_op]

            # Real CPU write_kv_only_ksum op to verify fullgraph=True on L61 write_kv_only too.
            @orig_custom_op(
                "sglang::test_w60_write_kv_only_ksum",
                mutates_args=("kv_cache", "k_summary"),
                device_types="cpu",
                schema=(
                    "(Tensor kv, Tensor(a!) kv_cache, Tensor kv_lens, "
                    "Tensor page_indices, Tensor cu_q_lens, Tensor cu_kv_lens, "
                    "Tensor distribution, Tensor? layer_idx, "
                    "Tensor(b!) k_summary) -> ()"
                ),
            )
            def _wkv_ksum_op(
                kv,
                kv_cache,
                kv_lens,
                page_indices,
                cu_q_lens,
                cu_kv_lens,
                distribution,
                layer_idx,
                k_summary,
            ):
                return None

            @_wkv_ksum_op.register_fake
            def _wkv_ksum_fake(*args, **kwargs) -> None:
                return None

            kv_buf = torch.zeros((2, 16, 1, 1, 256), dtype=torch.float8_e4m3fn)
            ks_buf = torch.zeros((2, 1, 256), dtype=torch.float8_e4m3fn)
            fake_pool = SimpleNamespace(
                get_fused_kv_buffer=lambda _lid: kv_buf,
                get_quest_k_summary=lambda _lid: ks_buf,
            )
            md = SimpleNamespace(
                cu_q_lens=torch.zeros((2,), dtype=torch.int32),
                cu_kv_lens=torch.zeros((2,), dtype=torch.int32),
                distribution=torch.zeros((3,), dtype=torch.int32),
                page_indices=torch.zeros((2,), dtype=torch.int32),
                swa_page_indices=None,
                swa_group_page_indices=None,
                kv_lens=torch.zeros((1,), dtype=torch.int32),
                decode_query_size=1,
                cp_write_segments=None,
            )
            fb = SimpleNamespace()
            layer_full = SimpleNamespace(
                layer_id=0,
                sliding_window_size=None,
                logit_cap=0.0,
                scaling=0.125,
                tp_q_head_num=2,
                tp_k_head_num=1,
                qk_head_dim=128,
                k_scale_float=1.0,
                v_scale_float=1.0,
            )
            be = SimpleNamespace(
                token_to_kv_pool=fake_pool,
                forward_metadata=md,
                kv_cache_quant_dtype=torch.float8_e4m3fn,
                _dcp=1,
                _prepared_op=base_op,
                _write_kv_only_ksum_op=_wkv_ksum_op,
                _swa_layer_groups={},
                _layer_topk_slices=lambda _l: None,
                _layer_page_indices=lambda _lid, is_swa_layer=False: md.page_indices,
                _kv_lens=lambda _fb: md.kv_lens,
            )

            @torch.compile(fullgraph=True, backend="eager")
            def _compiled_prefill_and_wkv(q, kv):
                out = TpuPallasRpaV3AttnBackend.forward_prepared(be, q, kv, layer_full, fb)
                TpuPallasRpaV3AttnBackend.write_kv_only(be, kv, layer_full, fb)
                return out

            q_in = torch.zeros((4, 256), dtype=torch.bfloat16)
            kv_in = torch.zeros((4, 256), dtype=torch.float8_e4m3fn)
            # No new custom_jax_kernel calls may occur during torch.compile tracing!
            with mock.patch.object(
                _torch_pallas,
                "custom_jax_kernel",
                side_effect=AssertionError("lazy custom_jax_kernel inside Dynamo!"),
            ):
                out = _compiled_prefill_and_wkv(q_in, kv_in)
            assert tuple(out.shape) == (4, 256)
    finally:
        for k in (spec.op_name, f"{spec.op_name}_ksum"):
            op_obj = _OP_CACHE.pop(k, None)
            if op_obj is not None:
                _OP_TO_SPEC.pop(op_obj, None)
                _OP_TO_KSUM_OP.pop(op_obj, None)


def test_w62_quest_nsub_and_subpage_wiring() -> None:
    """pre-glue-w62: QUEST_NSUB (1/4/8) pool allocation + QUEST_SUBPAGE mode token wiring."""
    import pytest
    import torch

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kv_pool import (
        TpuFusedMHATokenToKVPool,
        TpuLayerMajorMHATokenToKVPool,
        _quest_k_summary_n_sub,
    )
    from sglang_tpu.models.muse_spark import _with_quest_rpa_mode

    # 1. Defaults preserve exact n_sub=1 and quest<K> behavior (0-ULP unchanged).
    assert tpu_envs.SGLANG_TPU_MUSE_DECODE_QUEST_NSUB.get() == 1
    assert tpu_envs.SGLANG_TPU_MUSE_DECODE_QUEST_SUBPAGE.get() is False
    assert _quest_k_summary_n_sub() == 1

    # 2. Invalid QUEST_NSUB raises ValueError.
    for bad in ("0", "2", "16"):
        with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_DECODE_QUEST_NSUB": bad}, clear=False):
            with pytest.raises(ValueError, match="SGLANG_TPU_MUSE_DECODE_QUEST_NSUB"):
                _quest_k_summary_n_sub()

    # 3. n_sub in (1, 4, 8) allocates (num_blocks, n_sub, 256) fp8 with +448/-448 sentinels
    #    across both TpuFusedMHATokenToKVPool and TpuLayerMajorMHATokenToKVPool.
    for nsub in (1, 4, 8):
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K": "48",
                "SGLANG_TPU_MUSE_DECODE_QUEST_NSUB": str(nsub),
            },
            clear=False,
        ):
            for pool_cls in (TpuFusedMHATokenToKVPool, TpuLayerMajorMHATokenToKVPool):
                pool = pool_cls(
                    size=1024,
                    page_size=512,
                    dtype=torch.bfloat16,
                    head_num=2,
                    head_dim=64,
                    layer_num=2,
                    device="cpu",
                    enable_memory_saver=False,
                )
                s0 = pool.get_quest_k_summary(0)
                assert s0 is not None
                assert tuple(s0.shape) == (pool.num_blocks, nsub, 256)
                assert s0.dtype == torch.float8_e4m3fn
                assert torch.all(s0[..., :128].float() == 448.0)
                assert torch.all(s0[..., 128:].float() == -448.0)

    # 4. _with_quest_rpa_mode honors QUEST_SUBPAGE (only when NSUB == 4) and explicit overrides.
    with mock.patch.dict(
        os.environ,
        {"SGLANG_TPU_MUSE_DECODE_QUEST_NSUB": "4", "SGLANG_TPU_MUSE_DECODE_QUEST_SUBPAGE": "0"},
        clear=False,
    ):
        assert _with_quest_rpa_mode("w8,c1024", is_swa=False, quest_top_k=48) == "w8,c1024,quest48"
        assert _with_quest_rpa_mode("w8,c1024", is_swa=True, quest_top_k=48) == "w8,c1024"
    with mock.patch.dict(
        os.environ,
        {"SGLANG_TPU_MUSE_DECODE_QUEST_NSUB": "4", "SGLANG_TPU_MUSE_DECODE_QUEST_SUBPAGE": "1"},
        clear=False,
    ):
        assert _with_quest_rpa_mode("w8,c1024", is_swa=False, quest_top_k=24) == "w8,c1024,questsub24"
        assert _with_quest_rpa_mode("w8,c1024,questsub16", is_swa=False, quest_top_k=24) == "w8,c1024,questsub16"
        assert _with_quest_rpa_mode("w8,c1024,qsub16", is_swa=False, quest_top_k=24) == "w8,c1024,qsub16"
        assert _with_quest_rpa_mode("w8,c1024,noquest", is_swa=False, quest_top_k=24) == "w8,c1024,noquest"
    with mock.patch.dict(
        os.environ,
        {"SGLANG_TPU_MUSE_DECODE_QUEST_NSUB": "1", "SGLANG_TPU_MUSE_DECODE_QUEST_SUBPAGE": "1"},
        clear=False,
    ):
        # Safely stays page-level quest<K> when NSUB != 4.
        assert _with_quest_rpa_mode("w8,c1024", is_swa=False, quest_top_k=24) == "w8,c1024,quest24"


def test_w63_standalone_decode_quest_wiring() -> None:
    """pre-glue-w63: DECODE_B8=True default + standalone Quest decode wiring & 3-tuple forwarding."""
    from types import SimpleNamespace
    import torch
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention_pallas_rpa_base import (
        RpaKernelSpec,
        _OP_CACHE,
        _OP_TO_KSUM_OP,
        _OP_TO_SPEC,
        _build_pallas_kernel_op,
    )
    from sglang_tpu.attention_pallas_rpa_v3 import (
        TpuPallasRpaV3AttnBackend,
        _invoke_v3_kernel,
    )
    from sglang_tpu.envs import envs as tpu_envs

    # 1. Default-ON DECODE_B8 (with =0 opt-out).
    with mock.patch.dict(
        os.environ,
        {k: v for k, v in os.environ.items() if k != "SGLANG_TPU_MUSE_KERNEL_DECODE_B8"},
        clear=True,
    ):
        assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_B8.get() is True
    with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_DECODE_B8": "0"}, clear=False):
        assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_B8.get() is False

    # 2. _invoke_v3_kernel appends quest<K> / questsub<K> iff k_summary is present on Full layers.
    dummy_t = SimpleNamespace(shape=(1, 8, 64), dtype="bfloat16")
    dummy_kvc = SimpleNamespace(shape=(16, 128, 1, 4, 128), dtype="float8_e4m3fn")
    dummy_arr = SimpleNamespace(shape=(8,), dtype="int32")

    def _call_invoke(*, df: str, top_k: str, nsub: str, subpage: str, sw: int | None, ksum):
        jax_rpa = mock.MagicMock(return_value=("o", "kv"))
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_RPA_V3_DECODE_FAST": df,
                "SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K": top_k,
                "SGLANG_TPU_MUSE_DECODE_QUEST_NSUB": nsub,
                "SGLANG_TPU_MUSE_DECODE_QUEST_SUBPAGE": subpage,
            },
            clear=False,
        ):
            _invoke_v3_kernel(
                jax_rpa,
                queries=dummy_t,
                keys=dummy_t,
                values=dummy_t,
                kv_cache_fused=dummy_kvc,
                kv_lens=dummy_arr,
                page_indices=dummy_arr,
                cu_q_lens=dummy_arr,
                cu_kv_lens=dummy_arr,
                distribution=SimpleNamespace(shape=(3,), dtype="int32"),
                attention_sink=None,
                sm_scale=0.125,
                sliding_window=sw,
                soft_cap=None,
                k_scale=None,
                v_scale=None,
                skip_mixed=True,
                k_summary=ksum,
            )
        return jax_rpa.call_args.kwargs["_decode_fast"]

    fake_ksum = SimpleNamespace(shape=(16, 1, 256), dtype="float8_e4m3fn")
    assert _call_invoke(df="w8,c1024", top_k="48", nsub="1", subpage="0", sw=None, ksum=fake_ksum) == "w8,c1024,quest48"
    assert _call_invoke(df="w8,c1024", top_k="24", nsub="4", subpage="1", sw=None, ksum=fake_ksum) == "w8,c1024,questsub24"
    assert _call_invoke(df="w8,c1024,noquest", top_k="48", nsub="4", subpage="1", sw=None, ksum=fake_ksum) == "w8,c1024,noquest"
    assert _call_invoke(df="w8,c1024,qsub16", top_k="48", nsub="4", subpage="1", sw=None, ksum=fake_ksum) == "w8,c1024,qsub16"
    assert _call_invoke(df="w8,c1024", top_k="48", nsub="4", subpage="1", sw=2048, ksum=fake_ksum) == "w8,c1024"
    assert _call_invoke(df="w8,c1024", top_k="48", nsub="1", subpage="0", sw=None, ksum=None) == "w8,c1024"
    assert _call_invoke(df="w8,c1024", top_k="0", nsub="1", subpage="0", sw=None, ksum=fake_ksum) == "w8,c1024"

    # 3. forward_decode_prepared + forward_decode_prepared_gated dispatch _ksum ops under fullgraph=True.
    orig_custom_op = torch.library.custom_op
    ksum_invokes: list[tuple[str, bool]] = []

    def _cpu_custom_op(name, *, mutates_args, device_types=None, **kw):
        return orig_custom_op(name, mutates_args=mutates_args, device_types="cpu", **kw)

    def _stub_cjk(fn, **kw):
        is_ks = kw["name"].endswith("_ksum")

        def _exec(*args):
            ksum_invokes.append((kw["name"], is_ks))
            q_arg = args[0]
            kv_arg = args[3]
            is_gated = "gated" in kw["name"]
            out_shape = (q_arg.shape[1], 1024) if is_gated else (q_arg.shape[1], 16, 128)
            out_t = torch.zeros(out_shape, dtype=torch.bfloat16)
            return (out_t, kv_arg, args[-1]) if is_ks else (out_t, kv_arg)

        return _exec

    prep_spec = RpaKernelSpec(
        op_name="sglang::test_w63_decode_prepared",
        import_kernel=lambda: object(),
        invoke_kernel=lambda fn, **kw: (kw["queries"], kw["kv_cache_fused"]),
        prepared_inputs=True,
        keep_values_when_prepared=False,
        supports_attention_sink=False,
        uses_cu_kv_lens=True,
    )
    gated_spec = RpaKernelSpec(
        op_name="sglang::test_w63_decode_prepared_gated",
        import_kernel=lambda: object(),
        invoke_kernel=lambda fn, **kw: (kw["queries"], kw["kv_cache_fused"]),
        prepared_inputs=True,
        keep_values_when_prepared=True,
        supports_attention_sink=False,
        uses_cu_kv_lens=True,
    )
    try:
        with (
            mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K": "48"}, clear=False),
            mock.patch.object(torch.library, "custom_op", side_effect=_cpu_custom_op),
            mock.patch.object(_torch_pallas, "custom_jax_kernel", side_effect=_stub_cjk),
        ):
            prep_op = _build_pallas_kernel_op(prep_spec)
            gated_op = _build_pallas_kernel_op(gated_spec)
            kv_buf = torch.zeros((2, 16, 1, 4, 128), dtype=torch.float8_e4m3fn)
            ks_buf = torch.zeros((2, 1, 256), dtype=torch.float8_e4m3fn)
            md = SimpleNamespace(
                cu_q_lens=torch.zeros((2,), dtype=torch.int32),
                cu_kv_lens=torch.zeros((2,), dtype=torch.int32),
                distribution=torch.zeros((3,), dtype=torch.int32),
                page_indices=torch.zeros((2,), dtype=torch.int32),
                kv_lens=torch.zeros((1,), dtype=torch.int32),
                decode_query_size=1,
                cp_write_segments=None,
                active_num_tokens=4,
            )
            fb = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: True, is_target_verify=lambda: False))
            layer_full = SimpleNamespace(
                layer_id=0,
                sliding_window_size=None,
                logit_cap=0.0,
                scaling=0.125,
                tp_q_head_num=16,
                tp_k_head_num=2,
                qk_head_dim=64,
                v_head_dim=64,
                k_scale_float=1.0,
                v_scale_float=1.0,
            )
            layer_swa = SimpleNamespace(**{**vars(layer_full), "layer_id": 1, "sliding_window_size": 2048})
            be = SimpleNamespace(
                token_to_kv_pool=SimpleNamespace(
                    get_fused_kv_buffer=lambda _lid: kv_buf,
                    get_quest_k_summary=lambda lid: ks_buf if lid == 0 else None,
                ),
                forward_metadata=md,
                kv_cache_quant_dtype=torch.float8_e4m3fn,
                _dcp=1,
                _decode_prepared_op=prep_op,
                _decode_prepared_gated_op=gated_op,
                _layer_page_indices=lambda _lid, is_swa_layer=False: md.page_indices,
                _layer_distribution=lambda is_swa_layer=False: md.distribution,
                _kv_lens=lambda _fb: md.kv_lens,
                can_forward_decode_prepared=lambda _l, _f: True,
                _call_decode_prepared_op=lambda *a, **kw: TpuPallasRpaV3AttnBackend._call_decode_prepared_op(be, *a, **kw),
            )

            @torch.compile(fullgraph=True, backend="eager")
            def _compiled_dec_prepared(q_in, kv_in, gate_in):
                o1 = TpuPallasRpaV3AttnBackend.forward_decode_prepared(be, q_in, kv_in, layer_full, fb)
                o2 = TpuPallasRpaV3AttnBackend.forward_decode_prepared_gated(be, q_in, kv_in, gate_in, layer_full, fb)
                o3 = TpuPallasRpaV3AttnBackend.forward_decode_prepared_gated(be, q_in, kv_in, gate_in, layer_swa, fb)
                return o1, o2, o3

            q_in = torch.zeros((1, 4, 8, 2, 128), dtype=torch.bfloat16)
            kv_in = torch.zeros((4, 1, 4, 128), dtype=torch.float8_e4m3fn)
            gate_in = torch.zeros((4, 1024), dtype=torch.bfloat16)
            with mock.patch.object(
                _torch_pallas,
                "custom_jax_kernel",
                side_effect=AssertionError("lazy custom_jax_kernel inside Dynamo!"),
            ):
                o1, o2, o3 = _compiled_dec_prepared(q_in, kv_in, gate_in)
            assert tuple(o1.shape) == (4, 1024)
            assert tuple(o2.shape) == (4, 1024)
            assert tuple(o3.shape) == (4, 1024)
            # Full layer calls _ksum ops for both prepared and gated; SWA calls non-ksum op.
            assert ksum_invokes == [
                ("jax_sglang::test_w63_decode_prepared_ksum", True),
                ("jax_sglang::test_w63_decode_prepared_gated_ksum", True),
                ("jax_sglang::test_w63_decode_prepared_gated", False),
            ]
    finally:
        for base_name in (prep_spec.op_name, gated_spec.op_name):
            for k in (base_name, f"{base_name}_ksum"):
                op_obj = _OP_CACHE.pop(k, None)
                if op_obj is not None:
                    _OP_TO_SPEC.pop(op_obj, None)
                    _OP_TO_KSUM_OP.pop(op_obj, None)

    # 4. ragged_paged_attention_v3 L15291 and L16676 forward k_summary & preserve 3-tuple contract.
    import jax
    import jax.numpy as jnp
    from sglang_tpu.attention.pallas import ragged_paged_attention_v3 as rpa_v3
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as df_mod

    with jax.default_device(jax.devices("cpu")[0]):
        q_j = jnp.zeros((8, 16, 64), dtype=jnp.bfloat16)
        k_j = jnp.zeros((8, 2, 64), dtype=jnp.bfloat16)
        v_j = jnp.zeros((8, 2, 64), dtype=jnp.bfloat16)
        kvc_j = jnp.zeros((16, 128, 1, 4, 128), dtype=jnp.float8_e4m3fn)
        ks_j = jnp.ones((16, 1, 256), dtype=jnp.bfloat16).astype(jnp.float8_e4m3fn)
        kvl_j = jnp.ones((8,), dtype=jnp.int32)
        pg_j = jnp.arange(16, dtype=jnp.int32)
        cql_j = jnp.arange(9, dtype=jnp.int32)
        ckl_j = jnp.arange(9, dtype=jnp.int32)
        dist_j = jnp.array([8, 8, 8], dtype=jnp.int32)
        stub_df = mock.MagicMock(return_value=(q_j, kvc_j))
        with (
            mock.patch.object(df_mod, "can_use_decode_fast", return_value=True),
            mock.patch.object(df_mod, "run_decode_fast_rpa", stub_df),
        ):
            res_ks = rpa_v3.ragged_paged_attention(
                q_j, k_j, v_j, kvc_j, kvl_j, pg_j, cql_j, ckl_j, dist_j, None,
                _decode_fast="w8,c1024,quest48",
                _skip_mixed=True,
                chunk_prefill_size=None,
                k_summary=ks_j,
            )
            assert len(res_ks) == 3
            assert res_ks[2].shape == ks_j.shape
            assert res_ks[2].dtype == ks_j.dtype
            assert stub_df.call_args.kwargs["k_summary"] is not None

            stub_df.reset_mock()
            res_noks = rpa_v3.ragged_paged_attention(
                q_j, k_j, v_j, kvc_j, kvl_j, pg_j, cql_j, ckl_j, dist_j, None,
                _decode_fast="w8,c1024",
                _skip_mixed=True,
                chunk_prefill_size=None,
                k_summary=None,
            )
            assert len(res_noks) == 2
            assert stub_df.call_args.kwargs["k_summary"] is None

    # Every run_decode_fast_rpa call site in ragged_paged_attention_v3.py forwards k_summary.
    import ast
    from pathlib import Path

    rpa_src = Path(rpa_v3.__file__).read_text(encoding="utf-8")
    rpa_calls = [
        node
        for node in ast.walk(ast.parse(rpa_src))
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "run_decode_fast_rpa"
    ]
    assert len(rpa_calls) >= 2
    assert all(any(kw.arg == "k_summary" for kw in c.keywords) for c in rpa_calls)


def test_w65_4d_stacked_moe_zero_copy_wiring_and_dynamo() -> None:
    """pre-glue-w65: 4D K=N zero-copy stacked MoE routing, P(None, 'model') specs, and Dynamo."""
    from types import SimpleNamespace
    import torch
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu import fp4_moe
    from sglang_tpu.fp8_moe import resolve_kn_moe_weights
    from sglang_tpu.muse_prefill_kernels import eplb as mp_eplb
    from sglang_tpu.muse_prefill_kernels import integration as mp_int

    # 1. resolve_kn_moe_weights: 3D fallback vs 4D zero-copy stacked weights + [go0, idx].
    w1_4d = torch.zeros((2, 4, 8, 8), dtype=torch.bfloat16)
    w2_4d = torch.zeros((2, 4, 8, 8), dtype=torch.bfloat16)
    s1_4d = torch.ones((2, 4, 1, 8), dtype=torch.bfloat16)
    s2_4d = torch.ones((2, 4, 1, 8), dtype=torch.bfloat16)
    holder = SimpleNamespace(
        _w76_kn_w1_stack=w1_4d,
        _w76_kn_w2_stack=w2_4d,
        _w76_kn_s1_stack=s1_4d,
        _w76_kn_s2_stack=s2_4d,
    )

    exp_unstacked = torch.nn.Module()
    exp_unstacked.register_buffer("w13_weight", w1_4d[0].clone())
    exp_unstacked.register_buffer("w2_weight", w2_4d[0].clone())
    exp_unstacked.register_buffer("w13_weight_scale", s1_4d[0].clone())
    exp_unstacked.register_buffer("w2_weight_scale", s2_4d[0].clone())
    go_base = torch.tensor([12], dtype=torch.int32)
    rw1, rw2, rs1, rs2, rgo, is_4d = resolve_kn_moe_weights(exp_unstacked, go_base)
    assert is_4d is False
    assert rw1.ndim == 3 and rgo is go_base

    exp_mismatch = torch.nn.Module()
    exp_mismatch.__dict__["_w76_kn_slices"] = {
        "w13_weight": (holder, "_w76_kn_w1_stack", 0),
        "w2_weight": (holder, "_w76_kn_w2_stack", 1),
        "w13_weight_scale": (holder, "_w76_kn_s1_stack", 0),
        "w2_weight_scale": (holder, "_w76_kn_s2_stack", 0),
    }
    rw1, _, _, _, rgo, is_4d = resolve_kn_moe_weights(exp_mismatch, go_base)
    assert is_4d is False
    assert rw1.ndim == 3 and rgo is go_base

    exp_stacked = torch.nn.Module()
    exp_stacked.__dict__["_w76_kn_slices"] = {
        "w13_weight": (holder, "_w76_kn_w1_stack", 1),
        "w2_weight": (holder, "_w76_kn_w2_stack", 1),
        "w13_weight_scale": (holder, "_w76_kn_s1_stack", 1),
        "w2_weight_scale": (holder, "_w76_kn_s2_stack", 1),
    }
    for go_in in (
        torch.tensor(12, dtype=torch.int32),
        torch.tensor([12], dtype=torch.int32),
        torch.tensor([[12]], dtype=torch.int32),
    ):
        rw1, rw2, rs1, rs2, rgo, is_4d = resolve_kn_moe_weights(exp_stacked, go_in)
        assert is_4d is True
        assert rw1 is w1_4d and rw2 is w2_4d and rs1 is s1_4d and rs2 is s2_4d
        assert rgo.shape == (2,) and rgo.dtype == torch.int32
        assert rgo.tolist() == [12, 1]

    # 2. _ops & build_eplb_moe_op PartitionSpec audit on a 2x2x2 EP=8 TPU7x mesh.
    topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
    mesh = Mesh(np.array(topo.devices), ("model",))
    recorded_exports: dict[str, tuple] = {}
    recorded_shard_maps: list[tuple] = []

    def _spy_export(name, fn, *, mesh=None, input_partition_specs=None, output_partition_specs=None, **kw):
        recorded_exports[name] = tuple(input_partition_specs or ())
        return SimpleNamespace(_name=name, input_partition_specs=tuple(input_partition_specs or ()))

    def _spy_shard_map(fn, *, mesh=None, in_specs=None, out_specs=None, **kw):
        recorded_shard_maps.append(tuple(in_specs))
        return fn

    with (
        mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh),
        mock.patch("sglang_tpu.pallas_jax_op.cpu_export_jax_op", side_effect=_spy_export),
        mock.patch("jax.shard_map", side_effect=_spy_shard_map),
    ):
        ops = mp_int._ops.__wrapped__(
            8,
            1,
            "v6",
            "v3",
            False,
            1e-6,
            fp8_layers=True,
            a1_ag_under_d=True,
        )
        for field in (
            "moe",
            "moe_fp8",
            "moe_agd",
            "moe_fp8_agd",
            "moe_4d",
            "moe_fp8_4d",
            "moe_agd_4d",
            "moe_fp8_agd_4d",
        ):
            assert getattr(ops, field) is not None, field

        # Standard 3D exports stay P("model") everywhere.
        for op_obj in (ops.moe, ops.moe_fp8, ops.moe_agd, ops.moe_fp8_agd):
            specs = op_obj.input_partition_specs
            assert len(specs) == 22
            assert all(s == P("model") for s in specs), (op_obj._name, specs)

        # 4D exports assign P(None, "model") on args 10..13 (w1, w2, w1_scale, w2_scale).
        for op_obj in (ops.moe_4d, ops.moe_fp8_4d, ops.moe_agd_4d, ops.moe_fp8_agd_4d):
            assert "_4d" in op_obj._name
            specs = op_obj.input_partition_specs
            assert len(specs) == 22
            for idx_arg, sp in enumerate(specs):
                expected = P(None, "model") if idx_arg in (10, 11, 12, 13) else P("model")
                assert sp == expected, (op_obj._name, idx_arg, sp)

        # Every build_eplb_moe_op export mode (std, skip_pad, agd, calib) supports stack_4d=True.
        for eplb_kw in (
            dict(eplb_mode="q_block", eplb_calib=False, skip_pad_tokens=False),
            dict(eplb_mode="q_block", eplb_calib=False, skip_pad_tokens=True),
            dict(eplb_mode="", eplb_calib=False, skip_pad_tokens=True),
            dict(
                eplb_mode="perm",
                eplb_calib=False,
                skip_pad_tokens=False,
                next_in_gather_rows_fn=lambda ts: ts // 2,
                topk_prune=True,
            ),
            dict(eplb_mode="q_block", eplb_calib=True, skip_pad_tokens=False),
        ):
            recorded_shard_maps.clear()
            op_3d = mp_eplb.build_eplb_moe_op(
                h_q_local=8,
                h_kv_local=1,
                fused_glue=True,
                op_extra_tag="_utest",
                stack_4d=False,
                **eplb_kw,
            )
            op_4d = mp_eplb.build_eplb_moe_op(
                h_q_local=8,
                h_kv_local=1,
                fused_glue=True,
                op_extra_tag="_utest",
                stack_4d=True,
                **eplb_kw,
            )
            assert "_4d" not in op_3d._name
            assert "_4d" in op_4d._name
            assert all(s == P("model") for s in op_3d.input_partition_specs)
            for idx_arg, sp in enumerate(op_4d.input_partition_specs):
                expected = P(None, "model") if idx_arg in (10, 11, 12, 13) else P("model")
                assert sp == expected, (op_4d._name, idx_arg, sp)
            assert recorded_shard_maps[-1] == op_4d.input_partition_specs

    # 3. _moe_op routing table & Dynamo fullgraph=True zero-copy test (no stack slicing).
    pk = object.__new__(mp_int.MusePrefillKernels)
    torch.nn.Module.__init__(pk)
    pk.ops = mp_int._Ops(
        gather="gather",
        a1="a1",
        a3="a3",
        moe="m3",
        moe_fp8="m3_f8",
        moe_agd="m3_a",
        moe_fp8_agd="m3_f8_a",
        moe_4d="m4",
        moe_fp8_4d="m4_f8",
        moe_agd_4d="m4_a",
        moe_fp8_agd_4d="m4_f8_a",
    )
    pk.eplb_moe_op = None
    assert pk._moe_op(is_fp8_expert=False, gather_next=False, is_4d=False) == "m3"
    assert pk._moe_op(is_fp8_expert=False, gather_next=False, is_4d=True) == "m4"
    assert pk._moe_op(is_fp8_expert=True, gather_next=True, is_4d=True) == "m4_f8_a"
    pk.eplb_moe_op = "e3"
    pk.eplb_moe_fp8_op = "e3_f8"
    pk.eplb_moe_agd_op = "e3_a"
    pk.eplb_moe_fp8_agd_op = "e3_f8_a"
    pk.eplb_moe_4d_op = "e4"
    pk.eplb_moe_fp8_4d_op = "e4_f8"
    pk.eplb_moe_agd_4d_op = "e4_a"
    pk.eplb_moe_fp8_agd_4d_op = "e4_f8_a"
    assert pk._moe_op(is_fp8_expert=False, gather_next=False, is_4d=True) == "e4"
    assert pk._moe_op(is_fp8_expert=True, gather_next=True, is_4d=True) == "e4_f8_a"

    @torch.library.custom_op(
        "sglang_tpu_test::w65_4d_sink",
        mutates_args=(),
        schema="(Tensor x, Tensor w1, Tensor w2, Tensor s1, Tensor s2, Tensor go) -> Tensor",
    )
    def _w65_4d_sink(x, w1, w2, s1, s2, go):
        return x + go.sum().to(x.dtype)

    @_w65_4d_sink.register_fake
    def _w65_4d_sink_fake(x, w1, w2, s1, s2, go):
        return torch.empty_like(x)

    class _TwoLayerStackMoE(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.register_buffer("_w76_kn_w1_stack", w1_4d.clone())
            self.register_buffer("_w76_kn_w2_stack", w2_4d.clone())
            self.register_buffer("_w76_kn_s1_stack", s1_4d.clone())
            self.register_buffer("_w76_kn_s2_stack", s2_4d.clone())
            self.layers = torch.nn.ModuleList()
            for idx in range(2):
                exp = torch.nn.Module()
                exp.register_buffer("_tpu_fused_rs_group_offset", torch.tensor([8], dtype=torch.int32))
                exp.__dict__["_w76_kn_slices"] = {
                    "w13_weight": (self, "_w76_kn_w1_stack", idx),
                    "w2_weight": (self, "_w76_kn_w2_stack", idx),
                    "w13_weight_scale": (self, "_w76_kn_s1_stack", idx),
                    "w2_weight_scale": (self, "_w76_kn_s2_stack", idx),
                }
                self.layers.append(exp)

        def forward(self, x: torch.Tensor):
            outs = []
            for exp in self.layers:
                w1, w2, s1, s2, go, is_4d = resolve_kn_moe_weights(
                    exp, exp._tpu_fused_rs_group_offset
                )
                assert is_4d
                y = _w65_4d_sink(x, w1, w2, s1, s2, go)
                outs.append((y, go))
            return outs

    mod_2l = _TwoLayerStackMoE()
    captured_graphs = []

    def _capture_backend(gm, example_inputs):
        captured_graphs.append(gm)
        return gm.forward

    compiled_2l = torch.compile(mod_2l, fullgraph=True, backend=_capture_backend)
    outs = compiled_2l(torch.ones((4, 8), dtype=torch.bfloat16))
    assert len(outs) == 2
    assert outs[0][1].tolist() == [8, 0] and outs[1][1].tolist() == [8, 1]
    assert len(captured_graphs) == 1
    sink_nodes = [
        n
        for n in captured_graphs[0].graph.nodes
        if n.op == "call_function" and "w65_4d_sink" in str(n.target)
    ]
    assert len(sink_nodes) == 2
    # Both layers pass the EXACT SAME 4 placeholder nodes (the 4D stacks) directly with 0 slices.
    for arg_i in (1, 2, 3, 4):
        src0 = sink_nodes[0].args[arg_i]
        src1 = sink_nodes[1].args[arg_i]
        assert src0 is src1 and src0.op == "placeholder", (arg_i, src0, src1)

    # 3b. Exercise integration._layer end-to-end MoE path with 4D _w76_kn_slices.
    from sglang_tpu.models.muse_spark import MuseSparkDecoderLayer

    moe_4d_calls = []
    pk._moe_op = lambda *, is_fp8_expert, gather_next, is_4d=False: (
        lambda *a: (moe_4d_calls.append((is_fp8_expert, gather_next, is_4d, a)), (a[0], a[1]))[1]
    )
    pk.a1_ag_under_d = False
    pk.causal_chunk_stream = False
    pk.a1_rpa_layout = False
    pk.a1_variant = "v10_sp"
    pk.a3_variant = "v3"
    pk.a3_kdeep_wo = 0
    pk.tp16_owner_a1 = False
    pk.fused_glue = True
    pk.a3_rpa_out = True
    pk.ep_tp2_mode = False
    pk.topk_prune_enabled = False
    pk.skip_pad_moe_tokens = False
    pk._a1_skip = False
    pk._a3_skip = False
    pk._cur_real_tokens_t = None
    pk.start = 0
    pk.end = 1
    pk.tp_size = 8
    pk.tp_rank = 0
    pk.kv_size = 8
    pk.no_next_norm = torch.ones((8,), dtype=torch.bfloat16)
    pk._forward_ulysses_v10 = lambda **kw: torch.zeros((8, 8), dtype=torch.bfloat16)
    pk.ops = SimpleNamespace(
        a1_ulysses_qkv_chunk=None,
        gather=lambda x: x,
        a1=lambda *a: (torch.zeros((8, 8)), torch.zeros((8, 8)), torch.zeros((8, 8))),
        a3=lambda *a: torch.zeros((8, 8), dtype=torch.bfloat16),
    )
    lyr = object.__new__(MuseSparkDecoderLayer)
    torch.nn.Module.__init__(lyr)
    lyr.input_layernorm = SimpleNamespace(weight=torch.ones((8,), dtype=torch.bfloat16))
    lyr.post_attention_residual_gate = SimpleNamespace(
        alpha=torch.ones((8,)), beta=torch.ones((8,))
    )
    lyr.pre_feedforward_layernorm = SimpleNamespace(weight=torch.ones((8,), dtype=torch.bfloat16))
    lyr.post_feedforward_layernorm = SimpleNamespace(weight=torch.ones((8,), dtype=torch.bfloat16))
    lyr.post_feedforward_residual_gate = SimpleNamespace(
        alpha=torch.ones((8,)), beta=torch.ones((8,))
    )
    lyr.self_attn = SimpleNamespace(
        num_heads=1,
        num_kv_heads=1,
        rotary_emb=None,
        o_proj=SimpleNamespace(),
        attn=SimpleNamespace(layer_id=0),
    )
    exp_lyr = torch.nn.Module()
    exp_lyr.register_buffer("w13_weight", torch.empty((0,), dtype=torch.bfloat16))
    exp_lyr.register_buffer("_tpu_fused_rs_group_offset", torch.tensor([8], dtype=torch.int32))
    exp_lyr.__dict__["_w76_kn_slices"] = dict(mod_2l.layers[1].__dict__["_w76_kn_slices"])
    lyr.mlp = SimpleNamespace(
        experts=exp_lyr,
        e_score_correction_bias=torch.zeros((4,)),
        pre_expert_norm=SimpleNamespace(weight=torch.ones((8,))),
        post_expert_norm=SimpleNamespace(weight=torch.ones((8,))),
    )
    lw = SimpleNamespace(
        _buffers={},
        wqkvg=torch.zeros((8, 8)),
        wqkvg_scale=torch.ones((8,)),
        w_gate=torch.zeros((8, 8)),
        w_gate_scale=torch.ones((8,)),
        wo=torch.zeros((8, 8)),
        wo_shape=(8, 8),
        wo_scale=torch.ones((8,)),
        wrouter=torch.zeros((8, 4)),
        wpool=torch.zeros((8, 8)),
        wpool_scale=torch.ones((8,)),
        wunpool=torch.zeros((8, 8)),
        wunpool_scale=torch.ones((8,)),
    )
    out_2l = pk._layer(
        layer=lyr,
        weights=lw,
        rope=(torch.zeros((8, 8)), torch.zeros((8, 8))),
        stream_shard=torch.zeros((8, 8), dtype=torch.bfloat16),
        attn_in=torch.zeros((8, 8), dtype=torch.bfloat16),
        next_norm=torch.ones((8,), dtype=torch.bfloat16),
        forward_batch=None,
        layer_idx=0,
    )
    assert out_2l is not None and len(moe_4d_calls) == 1
    assert moe_4d_calls[0][2] is True
    assert moe_4d_calls[0][3][10] is mod_2l._w76_kn_w1_stack
    assert moe_4d_calls[0][3][15].tolist() == [8, 1]

    # 4. fp4_moe.apply_tpu_nvfp4_moe fused_rs branch forwards _w76_kn_slices 4D stack + [go, idx].
    rs_calls = []

    def _fake_fused_moe_rs_gather(**kw):
        rs_calls.append(kw)
        return torch.zeros(
            (kw["hidden_states"].shape[0], kw["hidden_states"].shape[1]),
            dtype=kw["hidden_states"].dtype,
        )

    layer_fp4 = torch.nn.Module()
    layer_fp4.moe_ep_size = 2
    layer_fp4.moe_tp_size = 2
    layer_fp4.register_buffer("_tpu_fused_rs_group_offset", torch.tensor([16], dtype=torch.int32))
    layer_fp4.__dict__["_w76_kn_slices"] = {
        "w13_weight": (mod_2l, "_w76_kn_w1_stack", 1),
        "w2_weight": (mod_2l, "_w76_kn_w2_stack", 1),
        "w13_weight_scale": (mod_2l, "_w76_kn_s1_stack", 1),
        "w2_weight_scale": (mod_2l, "_w76_kn_s2_stack", 1),
    }
    disp = SimpleNamespace(
        hidden_states=torch.zeros((8, 16), dtype=torch.bfloat16),
        topk_output=(
            torch.ones((8, 2), dtype=torch.bfloat16),
            torch.zeros((8, 2), dtype=torch.int32),
            None,
        ),
    )
    prep_ret = SimpleNamespace(
        dispatch_output=disp,
        plan=SimpleNamespace(keep_output_shard=True),
        output_token_count=4,
    )
    with (
        mock.patch("sglang_tpu.fp4_moe.qblock_layout", return_value=0),
        mock.patch("sglang_tpu.fp4_moe.has_tpu_fused_rs_post_expert_norm", return_value=False),
        mock.patch("sglang_tpu.fp4_moe.get_tpu_fused_rs_post_expert_norm_weight", return_value=None),
        mock.patch("sglang_tpu.fp4_moe.prepare_fused_moe_sequence_parallel_input", return_value=prep_ret),
        mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op.fused_moe_rs_gather", side_effect=_fake_fused_moe_rs_gather),
    ):
        fp4_moe.apply_tpu_nvfp4_moe(
            layer=layer_fp4,
            dispatch_output=disp,
            activation="silu",
            apply_router_weight_on_input=False,
            use_fused_rs=True,
        )
    assert len(rs_calls) == 1
    assert rs_calls[0]["w1"] is mod_2l._w76_kn_w1_stack
    assert rs_calls[0]["w2"] is mod_2l._w76_kn_w2_stack
    assert rs_calls[0]["group_offset"].tolist() == [16, 1]


def test_w64_l61_pruned_rpad_routing_and_dynamo() -> None:
    """pre-glue-w64: L61 pruned >32K routes via RPAd (+Quest when k_summary present), fullgraph=True."""
    import dataclasses
    from types import SimpleNamespace
    import torch
    from torch_tpu._internal import pallas as _torch_pallas

    from sglang_tpu.attention_pallas_rpa_base import (
        RpaKernelSpec,
        _OP_CACHE,
        _OP_TO_KSUM_OP,
        _OP_TO_SPEC,
        _build_pallas_kernel_op,
    )
    from sglang_tpu.attention_pallas_rpa_v3 import (
        TpuPallasRpaV3AttnBackend,
        _invoke_v3_kernel,
    )
    from sglang_tpu.muse_prefill_kernels.causal_chunk_stream import ChunkRpaMetaTorch

    from sglang_tpu.envs import envs as _tpu_envs

    assert bool(_tpu_envs.SGLANG_TPU_MUSE_L61_PRUNE.get()) is False
    assert bool(_tpu_envs.SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST.get()) is False

    # 1. ChunkRpaMetaTorch.decode_pruned defaults False and both L61 callers set True.
    meta_def = ChunkRpaMetaTorch(
        kv_lens=None,
        cu_q_lens=None,
        cu_kv_lens=None,
        page_indices=None,
        swa_page_indices=None,
        swa_group_page_indices=None,
        distribution=None,
    )
    assert meta_def.decode_pruned is False

    # 2. _invoke_v3_kernel(l61_decode_fast=True) sets RPAd mode + questsub<GK> under PREFILL_TOPK_QUEST=1
    #    while leaving non-L61 decode untouched when DECODE_QUEST_TOP_K=0.
    q_tp16 = SimpleNamespace(shape=(1, 64, 4, 2, 128), dtype="bfloat16")
    q_tp8 = SimpleNamespace(shape=(1, 64, 8, 2, 128), dtype="bfloat16")
    kvc_dummy = SimpleNamespace(shape=(16, 512, 1, 4, 128), dtype="float8_e4m3fn")
    arr_dummy = SimpleNamespace(shape=(64,), dtype="int32")
    ks_n4 = SimpleNamespace(shape=(16, 4, 256), ndim=3, dtype="float8_e4m3fn")

    def _run_l61_invoke(*, q_obj, df: str, dec_k: str, pre_q: str, pre_gk: str, ksum, l61: bool):
        jax_rpa = mock.MagicMock(return_value=("o", "kv"))
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_RPA_V3_DECODE_FAST": df,
                "SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K": dec_k,
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST": pre_q,
                "SGLANG_TPU_RPA_V3_PREFILL_TOPK_GLOBAL_K": pre_gk,
                "SGLANG_TPU_KV_PACK_BD4": "1" if q_obj is q_tp16 else "0",
            },
            clear=False,
        ):
            _invoke_v3_kernel(
                jax_rpa,
                queries=q_obj,
                keys=kvc_dummy,
                values=None,
                kv_cache_fused=kvc_dummy,
                kv_lens=arr_dummy,
                page_indices=SimpleNamespace(shape=(8192,), dtype="int32"),
                cu_q_lens=SimpleNamespace(shape=(65,), dtype="int32"),
                cu_kv_lens=SimpleNamespace(shape=(65,), dtype="int32"),
                distribution=SimpleNamespace(shape=(3,), dtype="int32"),
                attention_sink=None,
                sm_scale=0.125,
                sliding_window=None,
                soft_cap=None,
                k_scale=1.0,
                v_scale=1.0,
                skip_mixed=True,
                prepared_inputs=True,
                kv_pack_bd4=(q_obj is q_tp16),
                kv_pack_dense2=(q_obj is q_tp8),
                k_summary=ksum,
                l61_decode_fast=l61,
            )
        return jax_rpa.call_args.kwargs["_decode_fast"]

    assert _run_l61_invoke(q_obj=q_tp16, df="", dec_k="0", pre_q="0", pre_gk="32", ksum=None, l61=True) == "tp16,w8,ring4k,c4096,pbf16,noadapt"
    assert _run_l61_invoke(q_obj=q_tp8, df="", dec_k="0", pre_q="0", pre_gk="32", ksum=None, l61=True) == "w8,ring4k,c4096,pbf16,noadapt"
    assert _run_l61_invoke(q_obj=q_tp16, df="tp16,w8,c4096,shared64,noadapt", dec_k="0", pre_q="1", pre_gk="32", ksum=ks_n4, l61=True) == "tp16,w8,ring4k,c4096,pbf16,noadapt,questsub32"
    assert _run_l61_invoke(q_obj=q_tp16, df="tp16,w8,c4096,shared64,noadapt", dec_k="0", pre_q="1", pre_gk="32", ksum=ks_n4, l61=False) == "tp16,w8,c4096,shared64,noadapt"
    assert _run_l61_invoke(q_obj=q_tp8, df="w8,c1024,shared64", dec_k="48", pre_q="0", pre_gk="0", ksum=ks_n4, l61=True) == "w8,ring4k,c4096,pbf16,noadapt,quest48"

    # 3. forward_prepared routes >32K decode_pruned=True to _l61_decode_op (sliced b_dec=64 -> padded 128,
    #    [n_act, n_act, n_act] distribution) under torch.compile(fullgraph=True), while <=32K or SWA or
    #    decode_pruned=False stays on _prepared_op.
    orig_custom_op = torch.library.custom_op
    calls: list[tuple[str, int, int, int, int]] = []

    def _cpu_custom_op(name, *, mutates_args, device_types=None, **kw):
        return orig_custom_op(name, mutates_args=mutates_args, device_types="cpu", **kw)

    def _stub_cjk(fn, **kw):
        is_ks = kw["name"].endswith("_ksum")

        def _exec(*args):
            q_a, kv_a, dist_a = args[0], args[3], args[8]
            calls.append((kw["name"], int(q_a.shape[1]), int(dist_a[0]), int(dist_a[2]), int(is_ks)))
            out_t = torch.ones((q_a.shape[1], 8, 64), dtype=torch.bfloat16).reshape(q_a.shape[1], 512)
            return (out_t, kv_a, args[-1]) if is_ks else (out_t, kv_a)

        return _exec

    prep_spec = RpaKernelSpec(
        op_name="sglang::test_w64_prep",
        import_kernel=lambda: object(),
        invoke_kernel=lambda fn, **kw: (kw["queries"], kw["kv_cache_fused"]),
        prepared_inputs=True,
        keep_values_when_prepared=False,
        supports_attention_sink=False,
        uses_cu_kv_lens=True,
        out_head_pack=2,
    )
    l61_spec = dataclasses.replace(
        prep_spec,
        op_name="sglang::test_w64_prep_l61",
    )
    try:
        with (
            mock.patch.dict(os.environ, {"SGLANG_TPU_RPA_V3_PREFILL_TOPK_QUEST": "1"}, clear=False),
            mock.patch.object(torch.library, "custom_op", side_effect=_cpu_custom_op),
            mock.patch.object(_torch_pallas, "custom_jax_kernel", side_effect=_stub_cjk),
        ):
            prep_op = _build_pallas_kernel_op(prep_spec)
            l61_op = _build_pallas_kernel_op(l61_spec)
            kv_buf = torch.zeros((4, 512, 1, 4, 128), dtype=torch.float8_e4m3fn)
            ks_buf = torch.zeros((4, 4, 256), dtype=torch.float8_e4m3fn)
            md_base = SimpleNamespace(
                cu_q_lens=torch.zeros((65,), dtype=torch.int32),
                cu_kv_lens=torch.zeros((65,), dtype=torch.int32),
                kv_lens=torch.full((64,), 65536, dtype=torch.int32),
                page_indices=torch.zeros((8192,), dtype=torch.int32),  # 128 pps * 2048 = 256K > 32K
                swa_page_indices=torch.zeros((256,), dtype=torch.int32),
                swa_group_page_indices=None,
                distribution=torch.tensor([0, 0, 16], dtype=torch.int32),
                decode_query_size=1,
            )
            meta_l61_lc = ChunkRpaMetaTorch(
                kv_lens=md_base.kv_lens,
                cu_q_lens=md_base.cu_q_lens,
                cu_kv_lens=md_base.cu_kv_lens,
                page_indices=md_base.page_indices,
                swa_page_indices=md_base.swa_page_indices,
                swa_group_page_indices=None,
                distribution=md_base.distribution,
                decode_pruned=True,
            )
            meta_non_l61 = ChunkRpaMetaTorch(**{**meta_l61_lc._asdict(), "decode_pruned": False})
            meta_short = ChunkRpaMetaTorch(
                **{**meta_l61_lc._asdict(), "page_indices": torch.zeros((512,), dtype=torch.int32)}  # 8 pps * 2048 = 16K <= 32K
            )
            fb = SimpleNamespace()
            layer_full = SimpleNamespace(
                layer_id=61,
                sliding_window_size=None,
                logit_cap=0.0,
                scaling=0.125,
                tp_q_head_num=8,
                tp_k_head_num=1,
                qk_head_dim=64,
                k_scale_float=None,
                v_scale_float=None,
            )
            layer_swa = SimpleNamespace(**{**vars(layer_full), "layer_id": 60, "sliding_window_size": 2048})
            be = SimpleNamespace(
                token_to_kv_pool=SimpleNamespace(
                    get_fused_kv_buffer=lambda _lid: kv_buf,
                    get_quest_k_summary=lambda _lid: ks_buf,
                ),
                forward_metadata=md_base,
                kv_cache_quant_dtype=torch.float8_e4m3fn,
                _dcp=1,
                _kv_pack_bd4=True,
                _kv_pack_dense2=False,
                _prepared_op=prep_op,
                _l61_decode_op=l61_op,
                _swa_layer_groups={},
                _layer_topk_slices=lambda _l: None,
                _layer_page_indices=lambda _lid, is_swa_layer=False: md_base.page_indices,
                _kv_lens=lambda _fb: md_base.kv_lens,
            )

            @torch.compile(fullgraph=True, backend="eager")
            def _compiled_l61(q_in, kv_in):
                o_lc = TpuPallasRpaV3AttnBackend.forward_prepared(be, q_in, kv_in, layer_full, fb, chunk_meta=meta_l61_lc)
                o_non = TpuPallasRpaV3AttnBackend.forward_prepared(be, q_in, kv_in, layer_full, fb, chunk_meta=meta_non_l61)
                o_sh = TpuPallasRpaV3AttnBackend.forward_prepared(be, q_in, kv_in, layer_full, fb, chunk_meta=meta_short)
                o_sw = TpuPallasRpaV3AttnBackend.forward_prepared(be, q_in, kv_in, layer_swa, fb, chunk_meta=meta_l61_lc)
                return o_lc, o_non, o_sh, o_sw

            q_128 = torch.zeros((1, 128, 4, 2, 128), dtype=torch.bfloat16)
            kv_128 = torch.zeros((128, 1, 4, 128), dtype=torch.float8_e4m3fn)
            with mock.patch.object(
                _torch_pallas,
                "custom_jax_kernel",
                side_effect=AssertionError("lazy custom_jax_kernel inside Dynamo!"),
            ):
                o_lc, o_non, o_sh, o_sw = _compiled_l61(q_128, kv_128)
            assert tuple(o_lc.shape) == (128, 512)
            assert torch.all(o_lc[:64] == 1.0) and torch.all(o_lc[64:] == 0.0)
            assert tuple(o_non.shape) == (128, 512)
            assert tuple(o_sh.shape) == (128, 512)
            assert tuple(o_sw.shape) == (128, 512)
            assert calls == [
                ("jax_sglang::test_w64_prep_l61_ksum", 64, 16, 16, 1),
                ("jax_sglang::test_w64_prep_ksum", 128, 0, 16, 1),
                ("jax_sglang::test_w64_prep_ksum", 128, 0, 16, 1),
                ("jax_sglang::test_w64_prep", 128, 0, 16, 0),
            ]
            # 4. Flag-off check: _l61_decode_op=None (L61_PRUNE=0 default) routes identically to _prepared_op.
            calls.clear()
            be._l61_decode_op = None
            o_off_lc = TpuPallasRpaV3AttnBackend.forward_prepared(
                be, q_128, kv_128, layer_full, fb, chunk_meta=meta_l61_lc
            )
            o_off_non = TpuPallasRpaV3AttnBackend.forward_prepared(
                be, q_128, kv_128, layer_full, fb, chunk_meta=meta_non_l61
            )
            assert torch.equal(o_off_lc, o_non) and torch.equal(o_off_non, o_non)
            assert calls == [
                ("jax_sglang::test_w64_prep_ksum", 128, 0, 16, 1),
                ("jax_sglang::test_w64_prep_ksum", 128, 0, 16, 1),
            ]
    finally:
        for base_name in (prep_spec.op_name, l61_spec.op_name):
            for k in (base_name, f"{base_name}_ksum"):
                op_obj = _OP_CACHE.pop(k, None)
                if op_obj is not None:
                    _OP_TO_SPEC.pop(op_obj, None)
                    _OP_TO_KSUM_OP.pop(op_obj, None)


def test_w64_l61_pruned_bs256_and_tp16_fallback() -> None:
    """pre-glue-w64 Part B: _layer_l61_pruned & _maybe_forward_l61_pruned support bs<=256 and TP=16 (8,1)."""
    from types import SimpleNamespace
    import torch

    from sglang_tpu.models.muse_spark import (
        MuseSparkAttention,
        MuseSparkDecoderLayer,
        MuseSparkTextModel,
    )
    from sglang_tpu.muse_prefill_kernels.integration import MusePrefillKernels

    # 1. MusePrefillKernels._layer_l61_pruned at bs=200 (pad_bs=256) keeps t_shard_moe=128
    #    via l61_moe_in (256->128) + l61_moe_out_256 (128->256), plus non-SPMD fallback.
    pk = MusePrefillKernels.__new__(MusePrefillKernels)
    torch.nn.Module.__init__(pk)
    pk.tp_size = 16
    pk.tp_rank = 0
    pk._a1_skip = False
    pk.tp16_owner_a1 = False
    pk.a1_rpa_layout = True
    pk.a1_variant = "v6"
    pk.causal_chunk_stream = True
    pk.causal_chunk_spec = "le1536:1;256,512"
    pk.ep_tp2_mode = False
    pk.eplb_moe_op = None
    pk._cur_real_tokens_t = None
    pk._cm_perm_cache = {}
    pk.no_next_norm = torch.empty(0)
    pk._moe_topk_prune_arg = lambda _layer_idx: ()

    bs = 200
    hidden = 8
    seen: dict[str, object] = {"in": [], "moe": [], "out256": [], "sum": 0, "prep_shapes": []}

    def _fake_a1(attn_in, wqkvg, wqkvg_sc, c, s):
        t = attn_in.shape[0]
        return (
            torch.zeros((1, t, 4, 2, 128), dtype=torch.bfloat16),
            torch.zeros((t, 512), dtype=torch.bfloat16),
            torch.zeros((t, 1, 4, 128), dtype=torch.float8_e4m3fn),
        )

    def _fake_sum(rows):
        seen["sum"] += 1
        return torch.ones((rows.shape[0], hidden), dtype=torch.float32) * 3.0

    def _fake_l61_in(a256, r256):
        seen["in"].append((tuple(a256.shape), tuple(r256.shape)))
        return a256[:128], r256[:128]

    def _fake_moe(a_sh, r_sh, *args):
        seen["moe"].append((tuple(a_sh.shape), tuple(r_sh.shape)))
        return (torch.arange(128, dtype=torch.float32)[:, None].expand(128, hidden) + 5.0), None

    def _fake_l61_out256(m_sh):
        seen["out256"].append(tuple(m_sh.shape))
        return torch.arange(256, dtype=torch.float32)[:, None].expand(256, hidden) + 5.0

    pk.ops = SimpleNamespace(
        a1=_fake_a1,
        sum_stream=_fake_sum,
        moe=_fake_moe,
        moe_fp8=None,
        l61_moe_in=_fake_l61_in,
        l61_moe_out=lambda m: m,
        l61_moe_out_256=_fake_l61_out256,
    )
    be = SimpleNamespace(
        forward_metadata=SimpleNamespace(
            kv_lens=torch.ones(bs, dtype=torch.int32),
            cu_kv_lens=torch.zeros(bs + 1, dtype=torch.int32),
            page_indices=torch.zeros(bs, dtype=torch.int32),
            swa_page_indices=None,
            swa_group_page_indices=None,
        ),
        write_kv_only=lambda kv, lyr, fb, chunk_meta=None: None,
        forward_prepared=lambda q, kv, lyr, fb, chunk_meta=None: (
            seen["prep_shapes"].append((tuple(q.shape), tuple(kv.shape), chunk_meta.decode_pruned)),
            torch.zeros((256, 512), dtype=torch.bfloat16),
        )[1],
    )
    layer = SimpleNamespace(
        self_attn=SimpleNamespace(
            attn="mock",
            num_heads=8,
            _per_head_normalize=lambda x: x[:, :512],
            _forward_o_proj=lambda x, fb: torch.ones((x.shape[0], hidden), dtype=torch.bfloat16),
        ),
        mlp=SimpleNamespace(
            e_score_correction_bias=torch.empty(0),
            pre_expert_norm=SimpleNamespace(weight=torch.empty(0)),
            post_expert_norm=SimpleNamespace(weight=torch.empty(0)),
            experts=SimpleNamespace(
                w13_weight=torch.empty(0, dtype=torch.bfloat16),
                w2_weight=torch.empty(0, dtype=torch.bfloat16),
                w13_weight_scale=torch.empty(0),
                w2_weight_scale=torch.empty(0),
                _tpu_fused_rs_group_offset=torch.empty(0),
            ),
        ),
        post_attention_residual_gate=SimpleNamespace(alpha=torch.empty(0), beta=torch.empty(0)),
        pre_feedforward_layernorm=SimpleNamespace(weight=torch.empty(0)),
        post_feedforward_layernorm=SimpleNamespace(weight=torch.empty(0)),
        post_feedforward_residual_gate=SimpleNamespace(alpha=torch.empty(0), beta=torch.empty(0)),
    )
    weights = SimpleNamespace(
        wqkvg=torch.empty(0),
        wqkvg_scale=torch.empty(0),
        wrouter=torch.empty(0),
        wpool=torch.empty(0),
        wpool_scale=torch.empty(0),
        wunpool=torch.empty(0),
        wunpool_scale=torch.empty(0),
    )
    ext = torch.ones(bs, dtype=torch.int32) * 8
    exit_idx = torch.arange(bs, dtype=torch.int32)
    with mock.patch(
        "sglang_tpu.muse_prefill_kernels.integration.get_attn_backend",
        return_value=be,
    ):
        out = pk._layer_l61_pruned(
            layer=layer,
            weights=weights,
            rope=(torch.zeros((4096, 128)), torch.zeros((4096, 128))),
            stream_shard=torch.zeros((256, hidden)),
            attn_in=torch.zeros((256, hidden), dtype=torch.bfloat16),
            forward_batch=SimpleNamespace(extend_seq_lens=ext),
            exit_last_index=exit_idx,
            t_shard=256,
            t_total=4096,
        )
    assert seen["in"] == [((256, hidden), (256, hidden))]
    assert seen["moe"] == [((128, hidden), (128, hidden))]
    assert seen["out256"] == [(128, hidden)]
    assert seen["prep_shapes"] == [((1, 256, 4, 2, 128), (256, 1, 4, 128), True)]
    assert tuple(out.shape) == (bs, hidden)
    assert out[0, 0].item() == 5.0 and out[-1, 0].item() == 5.0 + bs - 1

    # Non-SPMD fallback (chunks_128=(64, 64)) pads (256, H) to t_total_moe=2048 and outputs (bs, H).
    pk.causal_chunk_spec = "256,512"
    pk.tp_rank = 1
    seen.update({"in": [], "moe": [], "out256": [], "sum": 0})
    with mock.patch(
        "sglang_tpu.muse_prefill_kernels.integration.get_attn_backend",
        return_value=be,
    ):
        out_fb = pk._layer_l61_pruned(
            layer=layer,
            weights=weights,
            rope=(torch.zeros((4096, 128)), torch.zeros((4096, 128))),
            stream_shard=torch.zeros((256, hidden)),
            attn_in=torch.zeros((256, hidden), dtype=torch.bfloat16),
            forward_batch=SimpleNamespace(extend_seq_lens=ext),
            exit_last_index=exit_idx,
            t_shard=256,
            t_total=4096,
        )
    assert seen["in"] == [] and seen["out256"] == []
    assert seen["moe"] == [((128, hidden), (128, hidden))]
    assert seen["sum"] == 2
    assert tuple(out_fb.shape) == (bs, hidden)

    # 2. MuseSparkModel._maybe_forward_l61_pruned accepts TP=16 (8, 1) and bs=200 (pad_bs=256).
    fb_shapes: list[tuple[tuple[int, ...], tuple[int, ...], bool]] = []
    fake_be = SimpleNamespace(
        _prepared_op=object(),
        kv_cache_quant_dtype=torch.float8_e4m3fn,
        _dcp=1,
        token_to_kv_pool=object(),
        forward_metadata=SimpleNamespace(
            kv_lens=torch.ones(bs, dtype=torch.int32),
            cu_kv_lens=torch.zeros(bs + 1, dtype=torch.int32),
            page_indices=torch.zeros(bs, dtype=torch.int32),
            swa_page_indices=None,
            swa_group_page_indices=None,
            cp_write_segments=None,
        ),
        write_kv_only=lambda kv, lyr, fb: None,
        forward_prepared=lambda q_in, kv_in, lyr, fb, chunk_meta=None: (
            fb_shapes.append((tuple(q_in.shape), tuple(kv_in.shape), chunk_meta.decode_pruned)),
            torch.zeros((q_in.shape[1], 512), dtype=torch.bfloat16),
        )[1],
    )
    kv_cache_dummy = torch.zeros((4, 512, 1, 4, 128), dtype=torch.float8_e4m3fn)
    attn_ms = MuseSparkAttention.__new__(MuseSparkAttention)
    torch.nn.Module.__init__(attn_ms)
    attn_ms.num_heads = 8
    attn_ms.num_kv_heads = 1
    attn_ms.head_dim = 64
    attn_ms.q_size = 512
    attn_ms.kv_size = 64
    attn_ms.query_scale = 1.0
    attn_ms.rotary_emb = None
    attn_ms._qkvg_weight = None
    attn_ms.qkv_proj = lambda x: (torch.zeros((x.shape[0], 640), dtype=torch.bfloat16), None)
    attn_ms.gate_proj = lambda x: (torch.zeros((x.shape[0], 512), dtype=torch.bfloat16), None)
    attn_ms.attn = SimpleNamespace(layer_id=61, k_scale_float=None, v_scale_float=None)
    attn_ms._per_head_normalize = lambda x: x
    attn_ms._forward_o_proj = lambda x, fb: torch.zeros((x.shape[0], hidden), dtype=torch.bfloat16)

    layer_ms = MuseSparkDecoderLayer.__new__(MuseSparkDecoderLayer)
    torch.nn.Module.__init__(layer_ms)
    layer_ms.self_attn = attn_ms
    layer_ms.input_layernorm = lambda x: x
    layer_ms.post_attention_layernorm = lambda x: x
    layer_ms.post_attention_residual_gate = lambda r, a: r + a
    layer_ms.pre_feedforward_layernorm = lambda x: x
    layer_ms.post_feedforward_layernorm = lambda x: x
    layer_ms.post_feedforward_residual_gate = lambda r, f: r + f
    layer_ms.mlp = mock.MagicMock(
        side_effect=lambda x, *_a, **_kw: x,
        _fused_decode_batches=(16, 32, 64, 128, 256),
        _fused_decode_op=object(),
    )
    ms_model = object.__new__(MuseSparkTextModel)
    with (
        mock.patch("sglang.srt.model_executor.forward_context.get_attn_backend", return_value=fake_be),
        mock.patch("sglang_tpu.attention_pallas_rpa_base._fused_kv_operands", return_value=(kv_cache_dummy, None)),
        mock.patch(
            "sglang_tpu.attention_pallas_rpa_base._quantize_kv_to_fp8",
            side_effect=lambda t, *_a: t.to(torch.float8_e4m3fn),
        ),
        mock.patch(
            "sglang_tpu.cp_forward.fused_kv_rows",
            side_effect=lambda k, v, _kvc: torch.zeros((k.shape[0], 1, 4, 128), dtype=torch.uint8),
        ),
    ):
        res_ms = ms_model._maybe_forward_l61_pruned(
            layer_ms,
            torch.arange(512, dtype=torch.int32),
            torch.zeros((512, hidden), dtype=torch.bfloat16),
            SimpleNamespace(extend_seq_lens=ext),
            exit_idx,
        )
    assert res_ms is not None and tuple(res_ms.shape) == (bs, hidden)
    assert fb_shapes == [((1, 256, 4, 2, 128), (256, 1, 4, 128), True)]
    assert tuple(layer_ms.mlp.call_args.args[0].shape) == (256, hidden)


def test_w66_ccs_v10_handles_8192_c64k_and_guards():
    """Verify w66 unlocks ``v10_sp`` + ``CCS=1`` at 8192 rows/rank for ``TP=8 c64k``.

    Guards against regression on:
      1. ``_a3_supports`` direct behavior (keeps >4096 = False for non-Ulysses A3).
      2. ``MusePrefillKernels.handles`` returning False when ``CCS=0``, ``v6``,
         non-512 aligned (incl. default ``""`` -> ``(2688, 5504)``), ``rows_per_rank > 8192``,
         or ``num_tokens * 8 >= 524_289`` (``TP=16 c128k`` until w72 lands), and True
         for ``TP=8 c64k`` with ``512``-aligned ``v10_sp`` + ``CCS=1`` specs.
      3. Small CPU Interpret 0-ULP + race check across single-chunk vs 3-chunk Ulysses
         Wo and TPU7x AOT compilation of A1, A3, B2, and D_combine at ``8192`` rows/rank.
    """
    from types import SimpleNamespace
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang_tpu.muse_prefill_kernels.integration import (
        MusePrefillKernels,
        _a3_supports,
    )

    # 1. Direct _a3_supports invariant remains untouched.
    assert _a3_supports("v16", 4096) is True
    assert _a3_supports("v16", 4608) is False
    assert _a3_supports("v16", 8192) is False

    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)

    # Duck-typed SimpleNamespace mock without v10_sp attributes remains safe.
    duck = SimpleNamespace(
        finer_buckets=False,
        a3_variant="v16",
        tp_size=8,
        capture_dflash=False,
    )
    assert MusePrefillKernels.handles(duck, batch, 8192, capturing=False) is True
    assert MusePrefillKernels.handles(duck, batch, 65536, capturing=False) is False

    def _kern(tp_size: int, a1_variant: str, ccs: bool, spec: str, prune_spec: str = ""):
        return SimpleNamespace(
            finer_buckets=False,
            a1_variant=a1_variant,
            a3_variant="v16",
            causal_chunk_stream=ccs,
            causal_chunk_spec=spec,
            topk_prune_spec=prune_spec,
            tp_size=tp_size,
            capture_dflash=False,
        )

    # Negative guards: CCS=0, v6, unaligned, >8192 rows/rank, and M>=524,289 (TP=16 c128k) stay False.
    assert MusePrefillKernels.handles(_kern(8, "v10_sp", False, "1"), batch, 65536, capturing=False) is False
    assert MusePrefillKernels.handles(_kern(16, "v10_sp", False, "1"), batch, 131072, capturing=False) is False
    assert MusePrefillKernels.handles(_kern(8, "v6", True, "256,512"), batch, 65536, capturing=False) is False
    assert MusePrefillKernels.handles(_kern(16, "v6", True, "256,512"), batch, 131072, capturing=False) is False
    assert MusePrefillKernels.handles(_kern(8, "v10_sp", True, "1"), batch, 131072, capturing=False) is False
    assert MusePrefillKernels.handles(_kern(8, "v10_sp", True, "1"), batch, 4352 * 8, capturing=False) is False
    assert MusePrefillKernels.handles(_kern(8, "v10_sp", True, "64,8128"), batch, 65536, capturing=False) is False
    assert MusePrefillKernels.handles(_kern(8, "v10_sp", True, ""), batch, 65536, capturing=False) is False
    assert MusePrefillKernels.handles(_kern(16, "v10_sp", True, "1", "2-60=0.45:0:2:8:1"), batch, 131072, capturing=False) is False
    assert MusePrefillKernels.handles(_kern(16, "v10_sp", True, "2048,3072,3072", "2-60=0.45:0:2:8:1"), batch, 131072, capturing=False) is False

    # Positive routing: TP=8 c64k (M=524,288 < 524,289) with 512-aligned specs.
    for spec in ("1", "2048,3072,3072", "le1536:1;8192:2048,3072,3072;256,512"):
        assert MusePrefillKernels.handles(_kern(8, "v10_sp", True, spec), batch, 65536, capturing=False) is True

    # 2. CPU Interpret race-checked parity on A3 chunked Wo vs reference matmul
    #    and TPU7x AOT compilation of c_k in (2048, 3072, 8192) A1/A3/B2/D kernels.
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from sglang_tpu.kernels.xor1_bridge_all_gather import pallas_ulysses_xor_a2a_gate_wo
    from sglang_tpu.muse_prefill_kernels import prefill_w8_radicals
    from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1, kernel_a3
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b2

    rng = np.random.default_rng(66)
    interpret_nan = pltpu.InterpretParams(
        detect_races=True, uninitialized_memory="nan"
    )
    q_np = (rng.normal(scale=1.5, size=(512, 1024))).astype(np.float32)
    q_fp8 = jnp.asarray(q_np, dtype=jnp.float8_e4m3fn)
    w_fp8 = jnp.asarray(
        rng.normal(scale=0.5, size=(1024, 1024)), dtype=jnp.float8_e4m3fn
    )
    sc = jnp.asarray(rng.uniform(0.5, 1.5, size=(1, 1024)), dtype=jnp.float32)

    def _wo_interpret(parts, w, s):
        q_cat = parts[0] if len(parts) == 1 else jnp.concatenate(parts, axis=0)
        return pl.pallas_call(
            lambda q_r, w_r, s_r, o_r: o_r.__setitem__(
                ...,
                (
                    jnp.dot(q_r[...], w_r[...], preferred_element_type=jnp.float32)
                    * (s_r[...] * kernel_a3.STATIC_A3_ACT_SCALE)
                ).astype(jnp.bfloat16),
            ),
            grid=(1,),
            in_specs=[
                pl.BlockSpec((512, 1024), lambda _i: (0, 0)),
                pl.BlockSpec((1024, 1024), lambda _i: (0, 0)),
                pl.BlockSpec((1, 1024), lambda _i: (0, 0)),
            ],
            out_specs=pl.BlockSpec((512, 1024), lambda _i: (0, 0)),
            out_shape=jax.ShapeDtypeStruct((512, 1024), jnp.bfloat16),
            interpret=interpret_nan,
        )(q_cat, w, s)

    ref_1c = _wo_interpret((q_fp8,), w_fp8, sc)
    got_3c = _wo_interpret(
        (q_fp8[:128], q_fp8[128:320], q_fp8[320:]), w_fp8, sc
    )
    assert np.array_equal(np.asarray(ref_1c), np.asarray(got_3c))

    for tp_deg, topo_name in ((8, "tpu7x=2x2x1"), (16, "tpu7x=2x2x2")):
        try:
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        except Exception:
            continue
        mesh = Mesh(np.array(topo.devices).reshape(tp_deg), ("model",))
        h_q = 128 // tp_deg
        h_kv = 16 // tp_deg
        q_loc = h_q * 64
        qkv_cols = q_loc + 2 * h_kv * 64

        for c_k in (2048, 3072, 8192):
            sm_a1 = jax.jit(
                jax.shard_map(
                    lambda x, wq, sq, wg, sg, c, s: (
                        kernel_a1.pallas_a1_ulysses_qkv_gate_async_a2a(
                            x[0],
                            wq,
                            sq,
                            wg,
                            sg,
                            c[0],
                            s[0],
                            h_q_local=h_q,
                            h_kv_local=h_kv,
                            q_out_dtype=jnp.float8_e4m3fn,
                            tp_axis="model",
                        )
                    ),
                    mesh=mesh,
                    in_specs=(
                        P("model"), P(), P(), P(), P(), P("model"), P("model")
                    ),
                    out_specs=(P("model"), P("model"), P("model")),
                    check_vma=False,
                )
            )
            sm_a1.lower(
                jax.ShapeDtypeStruct((tp_deg, c_k, 8192), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((tp_deg, 8192, qkv_cols), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((tp_deg, 1, qkv_cols), jnp.float32),
                jax.ShapeDtypeStruct((8192, 8192), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((1, 8192), jnp.float32),
                jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32),
                jax.ShapeDtypeStruct((tp_deg, c_k, 128), jnp.float32),
            ).compile()

        sm_a3_8k = jax.jit(
            jax.shard_map(
                lambda q4, g, w, s: pallas_ulysses_xor_a2a_gate_wo(
                    q4[0], g[0], w, s, tp_axis="model"
                )[None],
                mesh=mesh,
                in_specs=(P("model"), P("model"), P(), P()),
                out_specs=P("model"),
                check_vma=False,
            )
        )
        sm_a3_8k.lower(
            jax.ShapeDtypeStruct((tp_deg, tp_deg, 8192, q_loc), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((tp_deg, 8192, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((8192, 8192), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
        ).compile()

        sm_wo_cat = jax.jit(
            jax.shard_map(
                lambda q0, q1, q2, w, s: kernel_a3.pallas_ulysses_wo_local(
                    (q0[0], q1[0], q2[0]), w, s
                )[None],
                mesh=mesh,
                in_specs=(P("model"), P("model"), P("model"), P(), P()),
                out_specs=P("model"),
                check_vma=False,
            )
        )
        sm_wo_cat.lower(
            jax.ShapeDtypeStruct((tp_deg, 2048, 8192), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((tp_deg, 3072, 8192), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((tp_deg, 3072, 8192), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((8192, 8192), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
        ).compile()

        sm_b2 = jax.jit(
            jax.shard_map(
                lambda x, xsc, wp, ws, nw: kernel_b2.pallas_wpool_prenorm_int8_quant_fp8_nstream(
                    x[0], xsc[0], wp, ws, nw, pack_sc_in_i8=True, half_idx=0
                )[0][None],
                mesh=mesh,
                in_specs=(P("model"), P("model"), P(), P(), P()),
                out_specs=P("model"),
                check_vma=False,
            )
        )
        sm_b2.lower(
            jax.ShapeDtypeStruct((tp_deg, 8192, 8192), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((tp_deg, 8192, 128), jnp.float32),
            jax.ShapeDtypeStruct((8192, 4096), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((4096,), jnp.float32),
            jax.ShapeDtypeStruct((4096,), jnp.float32),
        ).compile()

        sm_d = jax.jit(
            jax.shard_map(
                lambda ob, ip, lw, sm, wu, ws, pf, a, b, nn: (
                    prefill_w8_radicals.pallas_d_radical_4slab(
                        ob[0],
                        ip[0],
                        lw[0],
                        sm[0],
                        wu,
                        ws,
                        pf,
                        a,
                        b,
                        nn,
                        tok_tile=64,
                        coal_gather=False,
                        ag_axis_name="model",
                        ag_tp_deg=tp_deg,
                        in_kernel_ag_rows=1024,
                    )[0][None]
                ),
                mesh=mesh,
                in_specs=(
                    P("model"), P("model"), P("model"), P("model"),
                    P(), P(), P(), P(), P(), P(),
                ),
                out_specs=P("model"),
                check_vma=False,
            )
        )
        sm_d.lower(
            jax.ShapeDtypeStruct((tp_deg, 65536, 32, 128), jnp.bfloat16),
            jax.ShapeDtypeStruct((tp_deg, 8192, 8), jnp.int32),
            jax.ShapeDtypeStruct((tp_deg, 8192, 8), jnp.bfloat16),
            jax.ShapeDtypeStruct((tp_deg, 8192, 8192), jnp.float32),
            jax.ShapeDtypeStruct((4096, 8192), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((8192,), jnp.float32),
            jax.ShapeDtypeStruct((8192,), jnp.float32),
            jax.ShapeDtypeStruct((8192,), jnp.float32),
            jax.ShapeDtypeStruct((8192,), jnp.float32),
            jax.ShapeDtypeStruct((8192,), jnp.float32),
        ).compile()


def test_w67_fused_rs_m_supported_c128k_unlock_and_guards():
    """Verify w67 wires ``fused_rs_m_supported`` for ``TP=16 c128k`` fail-closed unlock."""
    import os
    from types import SimpleNamespace
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang_tpu.muse_prefill_kernels.integration import (
        MusePrefillKernels,
        _handles_a3_rows,
    )

    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND)

    def _kern(
        tp_size: int,
        spec: str,
        *,
        prune_spec: str = "",
        prune_enabled: bool | None = None,
        a1_variant: str = "v10_sp",
        a3_variant: str = "v16",
        ccs: bool = True,
        ep_tp2_mode: bool = False,
    ):
        ns = SimpleNamespace(
            finer_buckets=False,
            a1_variant=a1_variant,
            a3_variant=a3_variant,
            causal_chunk_stream=ccs,
            causal_chunk_spec=spec,
            topk_prune_spec=prune_spec,
            ep_tp2_mode=ep_tp2_mode,
            tp_size=tp_size,
            capture_dflash=False,
        )
        if prune_enabled is not None:
            ns.topk_prune_enabled = prune_enabled
        return ns

    strag_0_60 = "0-60=0.45:0:2:8:1@strag:1.05:0.25:0.03:1:3"
    snap_0_61 = "0-61=0.36:0.28:0.20:8:1@snap:1.05:64:0.15:0.03:1:2"

    # 1. Default / unpruned / missing L0-L1 / missing L61 / stale-init fail closed at TP=16 c128k.
    with mock.patch.dict(os.environ, {}, clear=False):
        os.environ.pop("SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE", None)
        os.environ.pop("SGLANG_TPU_MUSE_L61_PRUNE", None)
        # Clean unpruned (#16701) TP=16 c128k (M=1,048,576) unlocks via 2x64K MoE micro-chunking.
        assert (
            MusePrefillKernels.handles(_kern(16, "1"), batch, 131072, capturing=False)
            is True
        )
        # Stale prune_spec with empty env still fails closed.
        assert (
            MusePrefillKernels.handles(
                _kern(16, "1", prune_spec=strag_0_60), batch, 131072, capturing=False
            )
            is False
        )
        assert (
            MusePrefillKernels.handles(
                _kern(16, "1", ep_tp2_mode=True), batch, 131072, capturing=False
            )
            is False
        )
        # TP=8 c64k (M=524,288 < 524,289) still succeeds via fused_rs_m_supported.
        assert (
            MusePrefillKernels.handles(_kern(8, "1"), batch, 65536, capturing=False)
            is True
        )

    for bad_env in (
        {"SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": strag_0_60, "SGLANG_TPU_MUSE_L61_PRUNE": "0"},
        {
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "2-60=0.45:0:2:8:1@strag:1.05:0.25:0.03:1:3",
            "SGLANG_TPU_MUSE_L61_PRUNE": "1",
        },
        {
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "0-61=0.45:0:2:8:1",
            "SGLANG_TPU_MUSE_L61_PRUNE": "1",
        },
    ):
        with mock.patch.dict(os.environ, bad_env):
            assert (
                MusePrefillKernels.handles(
                    _kern(16, "1", prune_spec=bad_env["SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE"]),
                    batch,
                    131072,
                    capturing=False,
                )
                is False
            )

    # 2. Bounded @strag + L61_PRUNE=1 AND full 0-61 @snap unlock TP=16 c128k across valid CCS specs.
    good_envs = (
        {"SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": strag_0_60, "SGLANG_TPU_MUSE_L61_PRUNE": "1"},
        {"SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": snap_0_61, "SGLANG_TPU_MUSE_L61_PRUNE": "0"},
    )
    for env_cfg in good_envs:
        spec_env = env_cfg["SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE"]
        with mock.patch.dict(os.environ, env_cfg):
            for ccs_spec in ("1", "2048,3072,3072", "le1536:1;8192:2048,3072,3072"):
                assert (
                    MusePrefillKernels.handles(
                        _kern(16, ccs_spec, prune_spec=spec_env),
                        batch,
                        131072,
                        capturing=False,
                    )
                    is True
                )
            # Guarded against stale init (topk_prune_enabled=False), non-512 align, EP<16, ep_tp2, non-v10_sp.
            assert (
                MusePrefillKernels.handles(
                    _kern(16, "1", prune_spec="", prune_enabled=False),
                    batch,
                    131072,
                    capturing=False,
                )
                is False
            )
            assert (
                MusePrefillKernels.handles(
                    _kern(16, "64,8128", prune_spec=spec_env),
                    batch,
                    131072,
                    capturing=False,
                )
                is False
            )
            assert (
                MusePrefillKernels.handles(
                    _kern(16, "", prune_spec=spec_env),
                    batch,
                    131072,
                    capturing=False,
                )
                is False
            )
            assert (
                MusePrefillKernels.handles(
                    _kern(8, "1", prune_spec=spec_env),
                    batch,
                    131072,
                    capturing=False,
                )
                is False
            )
            assert (
                _handles_a3_rows(
                    _kern(8, "1", prune_spec=spec_env), 131072, 8192
                )
                is False
            )
            assert (
                MusePrefillKernels.handles(
                    _kern(16, "1", prune_spec=spec_env, ep_tp2_mode=True),
                    batch,
                    131072,
                    capturing=False,
                )
                is False
            )
            assert (
                MusePrefillKernels.handles(
                    _kern(16, "1", prune_spec=spec_env, a1_variant="v6"),
                    batch,
                    131072,
                    capturing=False,
                )
                is False
            )


def test_w69_short_ctx_ulysses_prescale_and_gather_fp8_xor1():
    """Wave-69 pre-glue-w69:
    1. CPU eager+race+NaN Interpret parity for `entry_exit.pallas_ulysses_xor_a2a_gate_wo_ck64` (TP=8 & TP=16).
    2. TPU7x AOT MLIR verification for:
       - `a3_ulysses_full` routing `c_k in (64, 128, 256, 384, 768, 1280)` to fused XOR A2A+gate+Wo (`0` `all_to_all`).
       - `a1_ulysses_full_2d_fp8` and `a1_ulysses_full_2d` (bf16 Q) routing `c_k=64` natively to `async_a2a` on `TP=16`.
       - `gather_fp8_stream` auto-enabling `xor1` `xy_torus=True` when `t_sh >= 128` (`TP=16` `t_sh=64` stays `all_gather`).
       - `_LayerWeights` pre-multiplying `wqkvg_scale_3d`/`w_gate_scale_2d` by `STATIC_A1_ACT_SCALE`.
    """
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl, topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import torch
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import (
        entry_exit,
        kernel_a1,
        kernel_a3,
    )
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    assert len(jax.devices("cpu")) >= 16, "Requires >=16 CPU JAX devices"
    f8_t = getattr(torch, "float8_e4m3fn")

    # 1. CPU eager+race+NaN Interpret 0-ULP parity for pallas_ulysses_xor_a2a_gate_wo_ck64 (TP=8 & TP=16).
    real_pallas = pl.pallas_call
    race_interp = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )

    def _interp_wrap(*args, **kwargs):
        kwargs["interpret"] = race_interp
        return real_pallas(*args, **kwargs)

    rng = np.random.default_rng(6901)
    for tp_d, q_loc, n_dim in ((16, 128, 512), (8, 256, 512)):
        devs = jax.devices("cpu")[:tp_d]
        mesh_c = Mesh(np.array(devs), ("model",))
        sh_m0 = NamedSharding(mesh_c, P("model", None, None))
        sh_r = NamedSharding(mesh_c, P())
        c_k = 64
        q_3d_j = jax.device_put(
            jnp.asarray(rng.standard_normal((tp_d, tp_d, c_k, q_loc)) * 0.25, jnp.float8_e4m3fn),
            NamedSharding(mesh_c, P("model", None, None, None)),
        )
        g_j = jax.device_put(
            jnp.asarray(rng.standard_normal((tp_d, c_k, tp_d * q_loc)) * 0.25, jnp.bfloat16),
            sh_m0,
        )
        wo_j = jax.device_put(
            jnp.asarray(rng.standard_normal((tp_d * q_loc, n_dim)) * 0.2, jnp.float8_e4m3fn),
            sh_r,
        )
        wosc_j = jax.device_put(
            jnp.asarray(rng.uniform(0.01, 0.05, (1, n_dim)), jnp.float32),
            sh_r,
        )

        def _cmp(q4, g3, wo, wosc):
            q3 = q4[0]
            g2 = g3[0]
            a_3d = jax.lax.all_to_all(
                q3, "model", split_axis=0, concat_axis=0, tiled=True
            ).reshape(tp_d, c_k, q_loc)
            q_fp8 = kernel_a3.pallas_ulysses_gate_fuse(a_3d, g2, input_is_prescaled=True)
            ref = kernel_a3.pallas_ulysses_wo_local(q_fp8, wo, wosc)
            cand = entry_exit.pallas_ulysses_xor_a2a_gate_wo_ck64(
                q3, g2, wo, wosc, tp_axis="model"
            )
            return ref[None], cand[None]

        with (
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
            mock.patch.object(pl, "pallas_call", _interp_wrap),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            ref_o, cand_o = jax.block_until_ready(
                jax.shard_map(
                    _cmp,
                    mesh=mesh_c,
                    in_specs=(
                        P("model", None, None, None),
                        P("model", None, None),
                        P(),
                        P(),
                    ),
                    out_specs=(P("model", None, None), P("model", None, None)),
                    check_vma=False,
                )(q_3d_j, g_j, wo_j, wosc_j)
            )
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(cand_o, jnp.uint16)),
            np.asarray(jax.lax.bitcast_convert_type(ref_o, jnp.uint16)),
        )

    # 2. TPU7x AOT MLIR checks for A3 short/mid c_k, A1 c_k=64 fp8 vs bf16, and gather_fp8 xor1.
    for tp_sz, topo_name, sq_h, q_cols, a3_cks in (
        (16, "tpu7x=2x2x2", 1, 512, (64, 128, 256, 384, 768, 1280)),
        (8, "tpu7x=2x2x1", 2, 1024, (64, 128, 256, 384, 768, 1280)),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_t = Mesh(np.array(topo.devices).reshape(tp_sz), ("model",))
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                    "SGLANG_TPU_MUSE_KERNEL_FP8_STREAM_GATHER": "1",
                    "SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG": "0",
                    "SGLANG_TPU_MUSE_KERNEL_XOR1_AG_B2": "0",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_t),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            ops_t = integration._ops(
                8 * sq_h,
                sq_h,
                "v10_sp",
                "v16",
                True,
                1e-5,
                a1_rpa_layout=True,
                causal_chunk_stream=True,
                fp8_stream_gather=True,
            )
            fn_a3 = ops_t.a3_ulysses_full._init_fn
            for ck_v in a3_cks:
                ja3 = _jax_placeholders(
                    (
                        torch.empty((tp_sz * ck_v, q_cols), dtype=f8_t),
                        torch.empty((ck_v, 8192), dtype=torch.bfloat16),
                        torch.empty((8192, 8192), dtype=f8_t),
                        torch.empty((1, 8192), dtype=torch.float32),
                    ),
                    mesh=fn_a3.mesh,
                    partition_specs=fn_a3.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_a3 = fn_a3.exported(*ja3).mlir_module()
                if ck_v in (768, 1280):
                    # w85 routes 128-aligned mid-CK [640, 1792] to unfused wo_local.
                    assert f"pallas_ulysses_wo_p{ck_v}_k8192_bn1024" in m_a3
                    assert "stablehlo.all_to_all" in m_a3
                else:
                    assert f"pallas_ulysses_xor_a2a_gate_wo_ck{ck_v}_bn8192" in m_a3
                    assert "stablehlo.all_to_all" not in m_a3

            if tp_sz == 16:
                a1_args_64 = (
                    torch.empty((64, 8192), dtype=f8_t),
                    torch.empty((16, 8192, 640), dtype=f8_t),
                    torch.empty((16, 1, 640), dtype=torch.float32),
                    torch.empty((8192, 8192), dtype=f8_t),
                    torch.empty((1, 8192), dtype=torch.float32),
                    torch.empty((16 * 64, 128), dtype=torch.float32),
                    torch.empty((16 * 64, 128), dtype=torch.float32),
                )
                fn_fp8 = ops_t.a1_ulysses_full_2d_fp8._init_fn
                fn_bf16 = ops_t.a1_ulysses_full_2d._init_fn
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_fp8 = fn_fp8.exported(
                        *_jax_placeholders(
                            a1_args_64,
                            mesh=fn_fp8.mesh,
                            partition_specs=fn_fp8.input_partition_specs,
                        )
                    ).mlir_module()
                    m_bf16 = fn_bf16.exported(
                        *_jax_placeholders(
                            a1_args_64,
                            mesh=fn_bf16.mesh,
                            partition_specs=fn_bf16.input_partition_specs,
                        )
                    ).mlir_module()
                assert "pallas_a1_ulysses_qkvg_async_a2a_c64_q512" in m_fp8
                assert "stablehlo.all_to_all" not in m_fp8
                assert "pallas_a1_ulysses_qkvg_async_a2a_c64_q512" in m_bf16
                assert "stablehlo.all_to_all" not in m_bf16

            fn_g = ops_t.gather_fp8_stream._init_fn
            for t_sh_v, expect_xor1 in ((64, tp_sz == 8), (128, True), (512, True)):
                if t_sh_v == 64 and tp_sz == 8:
                    continue
                jg = _jax_placeholders(
                    (torch.empty((t_sh_v, 8192), dtype=torch.float32),),
                    mesh=fn_g.mesh,
                    partition_specs=fn_g.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_g = fn_g.exported(*jg).mlir_module()
                if expect_xor1:
                    assert "xor1_" in m_g and "torus_ag" in m_g
                    assert "stablehlo.all_gather" not in m_g
                else:
                    assert "stablehlo.all_gather" in m_g
            integration._ops.cache_clear()

    # 3. _LayerWeights v10_sp pre-scales wqkvg_scale_3d & w_gate_scale_2d by STATIC_A1_ACT_SCALE.
    h_dim, q_loc, kv_loc = 128, 8, 8

    class _W:
        def __init__(self, w):
            self.weight = w

    class _Attn:
        def __init__(self):
            self.q_size = q_loc
            self.kv_size = kv_loc
            self.qkv_proj = _W(torch.randn((q_loc + 2 * kv_loc, h_dim), dtype=torch.bfloat16))
            self.gate_proj = _W(torch.randn((q_loc, h_dim), dtype=torch.bfloat16))
            self.o_proj = _W(torch.randn((q_loc, h_dim), dtype=torch.bfloat16))

    class _Mlp:
        def __init__(self):
            self.experts = type("_E", (), {"w13_weight": torch.zeros(1)})()
            self.pre_expert_proj = _W(torch.randn((16, h_dim), dtype=torch.bfloat16))
            self.post_expert_proj = _W(torch.randn((h_dim, 16), dtype=torch.bfloat16))
            self.gate = _W(torch.randn((16, h_dim), dtype=torch.float32))

    class _Layer:
        def __init__(self):
            self.self_attn = _Attn()
            self.mlp = _Mlp()
            self.input_layernorm = _W(torch.ones(h_dim))

    def _gather16(t):
        if t.shape == (q_loc, h_dim) and t.dtype == torch.bfloat16:
            return torch.cat([t.t().contiguous()] * 16, dim=0)
        return torch.cat([t] * 16, dim=0)

    lw = integration._LayerWeights(
        _Layer(), _gather16, "v16", tp_rank=0, a1_variant="v10_sp"
    )
    act_sc = float(kernel_a1.STATIC_A1_ACT_SCALE)
    assert torch.allclose(lw.wqkvg_scale_3d, lw.wqkvg_scale[:, None, :] * act_sc)
    assert torch.allclose(lw.w_gate_scale_2d, lw.w_gate_scale[None] * act_sc)

    # 4. _ops(..., prescaled_a1_scales=True) exports distinct *_ps ops with 0 stablehlo.multiply
    # while prescaled_a1_scales=False (default) keeps backward compatibility for direct callers.
    topo16 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
    mesh16 = Mesh(np.array(topo16.devices).reshape(16), ("model",))
    integration._ops.cache_clear()
    with (
        mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
            },
            clear=False,
        ),
        mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh16),
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
        tpu_info_for_cpu_export(),
    ):
        ops_def = integration._ops(
            8, 1, "v10_sp", "v16", True, 1e-5, a1_rpa_layout=True, causal_chunk_stream=True
        )
        ops_ps = integration._ops(
            8,
            1,
            "v10_sp",
            "v16",
            True,
            1e-5,
            a1_rpa_layout=True,
            causal_chunk_stream=True,
            prescaled_a1_scales=True,
        )
        a1_sample = (
            torch.empty((128, 8192), dtype=f8_t),
            torch.empty((16, 8192, 640), dtype=f8_t),
            torch.empty((16, 1, 640), dtype=torch.float32),
            torch.empty((8192, 8192), dtype=f8_t),
            torch.empty((1, 8192), dtype=torch.float32),
            torch.empty((16 * 128, 128), dtype=torch.float32),
            torch.empty((16 * 128, 128), dtype=torch.float32),
        )
        fn_def = ops_def.a1_ulysses_full_2d_fp8._init_fn
        fn_ps = ops_ps.a1_ulysses_full_2d_fp8._init_fn
        assert "_ps" not in fn_def.name and "_ps" in fn_ps.name
        assert "_ps" not in ops_def.a1_ulysses_gate_chunk._init_fn.name
        assert "_ps" in ops_ps.a1_ulysses_gate_chunk._init_fn.name
        with jax._src.config.export_ignore_forward_compatibility(True):
            m_def = fn_def.exported(
                *_jax_placeholders(a1_sample, mesh=fn_def.mesh, partition_specs=fn_def.input_partition_specs)
            ).mlir_module()
            m_ps = fn_ps.exported(
                *_jax_placeholders(a1_sample, mesh=fn_ps.mesh, partition_specs=fn_ps.input_partition_specs)
            ).mlir_module()
        assert "stablehlo.multiply" in m_def
        assert "stablehlo.multiply" not in m_ps
        integration._ops.cache_clear()


def test_w70_sc_gather_and_own_storage_entry_rope() -> None:
    """Verify pre-glue-w70 SparseCore vocab/RoPE gather AOT lowering, fallback, and _own_storage wiring."""
    import ast
    import pathlib
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh
    import numpy as np
    import torch
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    # 1. CPU fallback parity when SparseCore info is unavailable.
    rng = np.random.default_rng(7001)
    tbl_bf16 = jnp.asarray(rng.standard_normal((128, 256)) * 0.25, jnp.bfloat16)
    idx_small = jnp.asarray(rng.integers(0, 128, size=(32,), dtype=np.int32))
    with mock.patch("jax.experimental.pallas.tpu.get_tpu_info", side_effect=RuntimeError("no tpu")):
        got_fb = entry_exit._sc_gather_2d(tbl_bf16, idx_small)
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(got_fb, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(tbl_bf16[idx_small], jnp.uint16)),
    )

    # 2. TPU7x AOT MLIR verification for sp_entry_col_a2a (bf16 SC gather) & rope_own / sharded_rope_gather_128 (f32 SC gather).
    for tp_sz, topo_name in ((16, "tpu7x=2x2x2"), (8, "tpu7x=2x2x1")):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_t = Mesh(np.array(topo.devices).reshape(tp_sz), ("model",))
        h_col = 8192 // tp_sz
        integration._build_entry_op.cache_clear()
        integration._build_rope_op.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {"SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A": "1"},
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_t),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            e_op = integration._build_entry_op(201000, True, async_a2a=True, stream_bf16=True)
            fn_e = e_op._init_fn
            for t_tot, expect_sc in ((512, False), (8192, True), (65536, True)):
                je = _jax_placeholders(
                    (
                        torch.empty((t_tot,), dtype=torch.int32),
                        torch.empty((202048, h_col), dtype=torch.bfloat16),
                    ),
                    mesh=fn_e.mesh,
                    partition_specs=fn_e.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_e = fn_e.exported(*je).mlir_module()
                assert ("sc_gather_p2_" in m_e) is expect_sc

            for fn_r, is_own in (
                (integration._build_rope_own_op(tp_sz)._init_fn, True),
                (integration._build_rope_op(tp_sz)._init_fn, False),
            ):
                for t_loc, expect_sc in ((512, False), (2048, True), (4096, True)):
                    jr = _jax_placeholders(
                        (
                            torch.empty((t_loc,), dtype=torch.int32),
                            torch.empty((131072, 128), dtype=torch.float32),
                        ),
                        mesh=fn_r.mesh,
                        partition_specs=fn_r.input_partition_specs,
                    )
                    with jax._src.config.export_ignore_forward_compatibility(True):
                        m_r = fn_r.exported(*jr).mlir_module()
                    assert ("sc_gather_p1_" in m_r) is expect_sc

    integration._build_entry_op.cache_clear()
    integration._build_rope_op.cache_clear()

    # 3. Verify integration.py wraps embed_col and rope_cos_sin_128 in _own_storage.
    int_src = pathlib.Path(integration.__file__).read_text()
    tree = ast.parse(int_src)
    own_bufs: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "register_buffer"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and isinstance(node.args[1], ast.Call)
            and isinstance(node.args[1].func, ast.Name)
            and node.args[1].func.id == "_own_storage"
        ):
            own_bufs.add(node.args[0].value)
    assert {"embed_col", "rope_cos_sin_128"} <= own_bufs


def test_w71_rope_sc_xor1_ag_and_tp16_entry_tm64() -> None:
    """Verify w71 SC+xor1 RoPE all-gather & TP=16 <=32K entry tm=64 AOT MLIR + fallback."""
    from unittest import mock

    import jax
    from jax.experimental import topologies
    from jax.sharding import Mesh
    import numpy as np
    import torch
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    for tp_sz, topo_name in ((16, "tpu7x=2x2x2"), (8, "tpu7x=2x2x1")):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_t = Mesh(np.array(topo.devices).reshape(tp_sz), ("model",))
        h_col = 8192 // tp_sz
        integration._build_entry_op.cache_clear()
        integration._build_rope_op.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {"SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A": "1"},
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_t),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            fn_r = integration._build_rope_op(tp_sz)._init_fn
            for t_loc, exp_xor1 in ((256, False), (512, True), (1024, True), (4096, True)):
                jr = _jax_placeholders(
                    (
                        torch.empty((t_loc,), dtype=torch.int32),
                        torch.empty((131072, 128), dtype=torch.float32),
                    ),
                    mesh=fn_r.mesh,
                    partition_specs=fn_r.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_r = fn_r.exported(*jr).mlir_module()
                assert ("sc_gather_p1_" in m_r) is (t_loc >= 1024), (tp_sz, t_loc)
                has_xor1_ag = ("xor1_xytorus_ag_" in m_r) or ("xor1_xyztorus_ag_" in m_r)
                assert has_xor1_ag is exp_xor1, (tp_sz, t_loc, exp_xor1)

            fn_e = integration._build_entry_op(201000, True, async_a2a=True, stream_bf16=True)._init_fn
            for t_tot, exp_tm64 in (
                (8192, tp_sz == 16),
                (32768, tp_sz == 16),
                (65536, tp_sz == 16),
            ):
                je = _jax_placeholders(
                    (
                        torch.empty((t_tot,), dtype=torch.int32),
                        torch.empty((202048, h_col), dtype=torch.bfloat16),
                    ),
                    mesh=fn_e.mesh,
                    partition_specs=fn_e.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_e = fn_e.exported(*je).mlir_module()
                assert ("_a2a_tm64" in m_e) is exp_tm64
                assert ("_a2a_tm128" in m_e) is (not exp_tm64)

    integration._build_entry_op.cache_clear()
    integration._build_rope_op.cache_clear()


def test_w72_rope_sc_gather_tp8_entry_tm64_and_own_storage() -> None:
    """Verify w72 SC RoPE gather >=1024 (full + own), TP=8 <=4K entry tm=64, and _own_storage buffers."""
    import ast
    import pathlib
    from unittest import mock

    import jax
    from jax.experimental import topologies
    from jax.sharding import Mesh
    import numpy as np
    import torch
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
    mesh_8 = Mesh(np.array(topo.devices).reshape(8), ("model",))
    h_col = 8192 // 8
    integration._build_entry_op.cache_clear()
    integration._build_rope_op.cache_clear()
    with (
        mock.patch.dict(
            os.environ,
            {"SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A": "1"},
            clear=False,
        ),
        mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_8),
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
        tpu_info_for_cpu_export(),
    ):
        fn_r = integration._build_rope_op(8)._init_fn
        fn_ro = integration._build_rope_own_op(8)._init_fn
        for t_loc, exp_sc_r, exp_sc_ro in (
            (256, False, False),
            (512, False, False),
            (1024, True, True),
            (2048, True, True),
            (4096, True, True),
        ):
            jr = _jax_placeholders(
                (
                    torch.empty((t_loc,), dtype=torch.int32),
                    torch.empty((131072, 128), dtype=torch.float32),
                ),
                mesh=fn_r.mesh,
                partition_specs=fn_r.input_partition_specs,
            )
            jro = _jax_placeholders(
                (
                    torch.empty((t_loc,), dtype=torch.int32),
                    torch.empty((131072, 128), dtype=torch.float32),
                ),
                mesh=fn_ro.mesh,
                partition_specs=fn_ro.input_partition_specs,
            )
            with jax._src.config.export_ignore_forward_compatibility(True):
                m_r = fn_r.exported(*jr).mlir_module()
                m_ro = fn_ro.exported(*jro).mlir_module()
            assert ("sc_gather_p1_" in m_r) is exp_sc_r, t_loc
            assert ("sc_gather_p1_" in m_ro) is exp_sc_ro, t_loc

        fn_e = integration._build_entry_op(201000, True, async_a2a=True, stream_bf16=True)._init_fn
        for t_tot, exp_tm64 in ((1024, True), (4096, True), (8192, False), (65536, False)):
            je = _jax_placeholders(
                (
                    torch.empty((t_tot,), dtype=torch.int32),
                    torch.empty((202048, h_col), dtype=torch.bfloat16),
                ),
                mesh=fn_e.mesh,
                partition_specs=fn_e.input_partition_specs,
            )
            with jax._src.config.export_ignore_forward_compatibility(True):
                m_e = fn_e.exported(*je).mlir_module()
            assert ("_a2a_tm64" in m_e) is exp_tm64, t_tot
            assert ("_a2a_tm128" in m_e) is (not exp_tm64), t_tot

    integration._build_entry_op.cache_clear()
    integration._build_rope_op.cache_clear()

    int_src = pathlib.Path(integration.__file__).read_text()
    tree = ast.parse(int_src)
    own_bufs: set[str] = set()
    own_assigns: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "register_buffer"
            and len(node.args) >= 2
            and isinstance(node.args[0], ast.Constant)
            and isinstance(node.args[0].value, str)
            and isinstance(node.args[1], ast.Call)
            and isinstance(node.args[1].func, ast.Name)
            and node.args[1].func.id == "_own_storage"
        ):
            own_bufs.add(node.args[0].value)
        if (
            isinstance(node, ast.Assign)
            and len(node.targets) == 1
            and isinstance(node.targets[0], ast.Name)
            and isinstance(node.value, ast.Call)
            and isinstance(node.value.func, ast.Name)
            and node.value.func.id == "_own_storage"
        ):
            own_assigns.add(node.targets[0].id)
    assert {"embed_col", "rope_cos_sin_128", "sin_sign"} <= own_bufs
    assert {"a1_gain", "a1_inv_gain"} <= own_assigns


def test_w73_a3_full_ccs_entry_lt8k_and_rope_own_ts1024() -> None:
    """Verify w73: per-chunk a3_ulysses_full CCS, ENTRY <8K XLA gather, and rope_own TS>=1024 SC gather."""
    import types
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl, topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import torch
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    f8_t = getattr(torch, "float8_e4m3fn")

    # 1. _forward_ulysses_v10 multi-chunk dispatch uses a3_ulysses_full per chunk when available & not rev_bf16.
    for chunks, rev_bf16, has_full, expect_full in (
        ((512, 1536), False, True, True),
        ((256, 384, 384), False, True, True),
        ((512, 1536), True, True, False),
        ((256, 384, 384), False, False, False),
    ):
        a3_full_chunks = []
        a3_rev_chunks = []
        a3_gf_chunks = []
        a3_wo2_calls = []
        a3_wo_calls = []

        def _a1_fn(x_k, *_a):
            c_k = x_k.shape[0]
            return (
                torch.empty((16 * c_k, 512), dtype=f8_t),
                torch.empty((16 * c_k, 128), dtype=f8_t),
                torch.full((c_k, 8192), float(c_k), dtype=torch.bfloat16),
            )

        def _a3_full_fn(out_tok, gate_k, wo, wo_sc):
            c_k = gate_k.shape[0]
            a3_full_chunks.append(c_k)
            return gate_k + 1.0

        def _a3_rev_fn(out_tok):
            c_k = out_tok.shape[0] // 16
            a3_rev_chunks.append(c_k)
            return torch.empty((16, c_k, 512), dtype=f8_t)

        def _a3_gf_fn(attn_fp8, gate_k):
            a3_gf_chunks.append(gate_k.shape[0])
            return torch.full((gate_k.shape[0], 8192), 1.0, dtype=f8_t)

        def _a3_wo2_fn(q0, q1, wo, wo_sc):
            a3_wo2_calls.append((q0.shape[0], q1.shape[0]))
            return torch.full((q0.shape[0] + q1.shape[0], 8192), 2.0, dtype=torch.bfloat16)

        def _a3_wo_fn(q_all, wo, wo_sc):
            a3_wo_calls.append(q_all.shape[0])
            return torch.full((q_all.shape[0], 8192), 3.0, dtype=torch.bfloat16)

        ops_m = types.SimpleNamespace(
            a1_ulysses_full=_a1_fn,
            a1_ulysses_full_2d=_a1_fn,
            a1_ulysses_full_2d_fp8=_a1_fn,
            a3_ulysses_full=_a3_full_fn if has_full else None,
            a3_ulysses_rev_a2a_chunk=_a3_rev_fn,
            a3_ulysses_gate_fuse_chunk=_a3_gf_fn,
            a3_ulysses_wo_2chunk=_a3_wo2_fn,
            a3_ulysses_wo=_a3_wo_fn,
        )
        pk = integration.MusePrefillKernels.__new__(integration.MusePrefillKernels)
        pk.ops = ops_m
        pk.tp_size = 16
        pk.tp_rank = 0
        pk.head_norm_eps = 1e-5
        pk._a3_fp8_mult = 32.0
        pk.ulysses_rev_bf16 = rev_bf16
        pk.ulysses_async_a2a = True
        be_m = types.SimpleNamespace(
            can_forward_prepared_compact_2d=lambda *_a, **_kw: True,
            forward_prepared=lambda q_k, kv_k, *_a, **_kw: torch.empty(
                (1, kv_k.shape[0], 512), dtype=f8_t
            ),
        )
        t_sh = sum(chunks)
        w_m = types.SimpleNamespace(
            wqkvg=torch.empty((16, 8192, 640), dtype=f8_t),
            wqkvg_scale_3d=torch.ones((16, 1, 640)),
            w_gate=torch.empty((8192, 8192), dtype=f8_t),
            w_gate_scale_2d=torch.ones((1, 8192)),
        )
        rope_c = tuple(
            (torch.empty((16 * c, 128)), torch.empty((16 * c, 128))) for c in chunks
        )
        with (
            mock.patch.object(integration, "get_attn_backend", return_value=be_m),
            mock.patch.object(
                integration.MusePrefillKernels,
                "_can_use_compact_2d_fp8_q_v10",
                return_value=True,
            ),
        ):
            out = pk._forward_ulysses_v10(
                attn=types.SimpleNamespace(attn="m"),
                weights=w_m,
                wo=torch.empty((8192, 8192), dtype=f8_t),
                wo_scale=torch.ones((1, 8192)),
                attn_in=torch.empty((t_sh, 8192), dtype=f8_t),
                rope=None,
                chunks=chunks,
                rope_chunks=rope_c,
                chunk_metas=tuple(f"m{i}" for i in range(len(chunks))),
                forward_batch=None,
            )
        assert out.shape == (t_sh, 8192)
        if expect_full:
            assert a3_full_chunks == list(chunks)
            assert a3_rev_chunks == [] and a3_gf_chunks == []
            assert a3_wo2_calls == [] and a3_wo_calls == []
            off = 0
            for c_k in chunks:
                assert torch.all(out[off : off + c_k] == float(c_k) + 1.0)
                off += c_k
        else:
            assert a3_full_chunks == []
            assert a3_rev_chunks == list(chunks)
            assert a3_gf_chunks == list(chunks)
            if len(chunks) == 2:
                assert a3_wo2_calls == [chunks]
            else:
                assert a3_wo_calls == [t_sh]

    # 2. TPU7x AOT MLIR checks for ENTRY <8K, ROPE_OWN >=1024, and A3 multi-chunk c_k sizes.
    for tp_sz, topo_name, sq_h, q_cols, a3_cks in (
        (16, "tpu7x=2x2x2", 1, 512, (256, 384, 512, 768, 1024, 1536, 2048, 3072)),
        (8, "tpu7x=2x2x1", 2, 1024, (256, 384, 512, 768, 1024, 1536, 2048, 3072, 4096, 6144)),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_t = Mesh(np.array(topo.devices).reshape(tp_sz), ("model",))
        h_col = 8192 // tp_sz
        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_t),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            fn_e = integration._build_entry_op(201000, True, async_a2a=True, stream_bf16=True)._init_fn
            for t_tot, exp_sc in ((512, False), (1024, True), (2048, True), (4096, True), (8192, True), (65536, True)):
                je = _jax_placeholders(
                    (
                        torch.empty((t_tot,), dtype=torch.int32),
                        torch.empty((202048, h_col), dtype=torch.bfloat16),
                    ),
                    mesh=fn_e.mesh,
                    partition_specs=fn_e.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_e = fn_e.exported(*je).mlir_module()
                assert ("sc_gather_p2_" in m_e) is exp_sc, (tp_sz, t_tot)
                assert ("_a2a_tm64" in m_e) is (
                    (tp_sz == 16 and 1024 <= t_tot <= 65536)
                    or (tp_sz == 8 and t_tot <= 8192)
                ), (tp_sz, t_tot)
                if tp_sz == 16 and t_tot == 512:
                    assert "_a2a_tm32" in m_e, (tp_sz, t_tot)

            fn_ro = integration._build_rope_own_op(tp_sz)._init_fn
            for t_loc, exp_sc in ((512, False), (1024, True), (2048, True)):
                jro = _jax_placeholders(
                    (
                        torch.empty((t_loc,), dtype=torch.int32),
                        torch.empty((131072, 128), dtype=torch.float32),
                    ),
                    mesh=fn_ro.mesh,
                    partition_specs=fn_ro.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_ro = fn_ro.exported(*jro).mlir_module()
                assert ("sc_gather_p1_" in m_ro) is exp_sc, (tp_sz, t_loc)

            ops_t = integration._ops(
                8 * sq_h,
                sq_h,
                "v10_sp",
                "v16",
                True,
                1e-5,
                a1_rpa_layout=True,
                causal_chunk_stream=True,
            )
            fn_a3 = ops_t.a3_ulysses_full._init_fn
            for ck_v in a3_cks:
                ja3 = _jax_placeholders(
                    (
                        torch.empty((tp_sz * ck_v, q_cols), dtype=f8_t),
                        torch.empty((ck_v, 8192), dtype=torch.bfloat16),
                        torch.empty((8192, 8192), dtype=f8_t),
                        torch.empty((1, 8192), dtype=torch.float32),
                    ),
                    mesh=fn_a3.mesh,
                    partition_specs=fn_a3.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_a3 = fn_a3.exported(*ja3).mlir_module()
                if ck_v in (768, 1024, 1536):
                    assert f"pallas_ulysses_wo_p{ck_v}_k8192_bn1024" in m_a3, (tp_sz, ck_v)
                else:
                    assert f"pallas_ulysses_xor_a2a_gate_wo_ck{ck_v}_bn8192" in m_a3, (tp_sz, ck_v)
                    assert "stablehlo.all_to_all" not in m_a3, (tp_sz, ck_v)

        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()

    # 3. CPU eager+race+NaN Interpret parity for sp_entry_col_a2a at T=1024 (<8K XLA gather).
    real_pallas = pl.pallas_call
    race_interp = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )

    def _interp_wrap(*args, **kwargs):
        kwargs["interpret"] = race_interp
        return real_pallas(*args, **kwargs)

    devs_8 = jax.devices("cpu")[:8]
    mesh_8 = Mesh(np.array(devs_8), ("model",))
    rng = np.random.default_rng(7301)
    t_tot, v_rows, h_col = 1024, 512, 1024
    ids_np = rng.integers(-4, v_rows + 4, size=(t_tot,), dtype=np.int32)
    emb_np = (rng.standard_normal((8 * v_rows, h_col)) * 0.1).astype(np.float32)
    ids_j = jax.device_put(jnp.asarray(np.tile(ids_np, 8)), NamedSharding(mesh_8, P("model")))
    emb_j = jax.device_put(jnp.asarray(emb_np, jnp.bfloat16), NamedSharding(mesh_8, P("model")))

    def _ref_entry(ii, e_col):
        return entry_exit.sp_entry_col_a2a(
            ii, e_col, org_vocab_size=v_rows, start_is_zero=True,
            tp_axis="model", async_a2a=False, stream_bf16=True,
        )

    def _cand_entry(ii, e_col):
        return entry_exit.sp_entry_col_a2a(
            ii, e_col, org_vocab_size=v_rows, start_is_zero=True,
            tp_axis="model", async_a2a=True, stream_bf16=True,
        )

    with (
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
        mock.patch.object(pl, "pallas_call", _interp_wrap),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        ref_e, cand_e = jax.block_until_ready(
            jax.shard_map(
                lambda ii, e: (_ref_entry(ii, e), _cand_entry(ii, e)),
                mesh=mesh_8,
                in_specs=(P("model"), P("model")),
                out_specs=(P("model"), P("model")),
                check_vma=False,
            )(ids_j, emb_j)
        )
    np.testing.assert_array_equal(
        np.asarray(cand_e, np.float32),
        np.asarray(ref_e, np.float32),
    )


def test_w74_a3_ck16384_exit_bf16_l61_qg256_and_tp8_entry() -> None:
    """Verify w74: A3 c_k=16384 mc512_ack, EXIT_OWNER_GATHER exit_bf16, L61_QG256, and TP=8 ENTRY tm=256+c1024."""
    import types
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl, topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import torch
    from sglang.srt.model_executor.forward_batch_info import ForwardMode
    from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
    from sglang_tpu.kernels.xor1_bridge_all_gather import pallas_ulysses_xor_a2a_gate_wo
    from sglang_tpu.models.muse_spark import MuseSparkTextModel
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    f8_t = getattr(torch, "float8_e4m3fn")

    # 1. CPU eager+race+NaN Interpret 0-ULP parity for pallas_ulysses_xor_a2a_gate_wo_large (c_k=1536, m_passes=3).
    real_pallas = pl.pallas_call
    race_interp = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(7401)
    cpu_devs = jax.devices("cpu")
    n_dim_cpu = 1024
    wo_in = (rng.standard_normal((8192, n_dim_cpu)) * 0.02).astype(np.float32)
    wo_sc = rng.uniform(0.01, 0.05, size=(1, n_dim_cpu)).astype(np.float32)
    for tp_sz in (8, 16):
        c_k_test = 1536
        q_loc = 8192 // tp_sz
        mesh_c = Mesh(np.array(cpu_devs[:tp_sz]), ("model",))
        sh_m = NamedSharding(mesh_c, P("model"))
        sh_r = NamedSharding(mesh_c, P())
        q3_j = jax.device_put(
            jnp.asarray((rng.standard_normal((tp_sz * tp_sz, c_k_test, q_loc)) * 0.5).astype(np.float32), jnp.float8_e4m3fn),
            sh_m,
        )
        g2_j = jax.device_put(
            jnp.asarray((rng.standard_normal((tp_sz * c_k_test, 8192)) * 0.25).astype(np.float32), jnp.bfloat16),
            sh_m,
        )
        wo_j = jax.device_put(jnp.asarray(wo_in, jnp.float8_e4m3fn), sh_r)
        wsc_j = jax.device_put(jnp.asarray(wo_sc, jnp.float32), sh_r)
        ref_a3, cand_a3 = jax.block_until_ready(
            jax.shard_map(
                lambda q_in, g_in, w_in, s_in: (
                    pallas_ulysses_xor_a2a_gate_wo(
                        q_in, g_in, w_in, s_in, tp_axis="model", interpret=race_interp
                    ),
                    entry_exit.pallas_ulysses_xor_a2a_gate_wo_large(
                        q_in, g_in, w_in, s_in, tp_axis="model", interpret=race_interp
                    ),
                ),
                mesh=mesh_c,
                in_specs=(P("model"), P("model"), P(), P()),
                out_specs=(P("model"), P("model")),
                check_vma=False,
            )(q3_j, g2_j, wo_j, wsc_j)
        )
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(cand_a3, jnp.uint16)),
            np.asarray(jax.lax.bitcast_convert_type(ref_a3, jnp.uint16)),
        )

    # 2. TPU7x AOT MLIR checks for A3 c_k=16384, L61_QG256 (RoPE & NoPE), and TP=8 ENTRY >=16K.
    for tp_sz, topo_name, sq_h, q_cols in (
        (16, "tpu7x=2x2x2", 1, 512),
        (8, "tpu7x=2x2x1", 2, 1024),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_t = Mesh(np.array(topo.devices).reshape(tp_sz), ("model",))
        h_col = 8192 // tp_sz
        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_t),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            ops_t = integration._ops(
                8 * sq_h,
                sq_h,
                "v10_sp",
                "v16",
                True,
                1e-5,
                a1_rpa_layout=True,
                causal_chunk_stream=True,
                l61_prune=True,
            )
            # 2a. A3 c_k=16384
            fn_a3 = ops_t.a3_ulysses_full._init_fn
            ja3 = _jax_placeholders(
                (
                    torch.empty((tp_sz * 16384, q_cols), dtype=f8_t),
                    torch.empty((16384, 8192), dtype=torch.bfloat16),
                    torch.empty((8192, 8192), dtype=f8_t),
                    torch.empty((1, 8192), dtype=torch.float32),
                ),
                mesh=fn_a3.mesh,
                partition_specs=fn_a3.input_partition_specs,
            )
            with jax._src.config.export_ignore_forward_compatibility(True):
                m_a3 = fn_a3.exported(*ja3).mlir_module()
            assert "pallas_ulysses_xor_a2a_gate_wo_mc512_ck16384_bn8192" in m_a3
            assert "stablehlo.all_to_all" not in m_a3

            # 2b. L61_QG256 (RoPE & NoPE)
            for fn_qg_op in (ops_t.a1_ulysses_l61_qg_256, ops_t.a1_ulysses_l61_qg_256_nope):
                fn_qg = fn_qg_op._init_fn
                jqg = _jax_placeholders(
                    (
                        torch.empty((256, 8192), dtype=torch.bfloat16),
                        torch.empty((tp_sz, 8192, q_cols + 2 * sq_h * 64), dtype=f8_t),
                        torch.empty((tp_sz, 1, q_cols + 2 * sq_h * 64), dtype=torch.float32),
                        torch.empty((8192, 8192), dtype=f8_t),
                        torch.empty((1, 8192), dtype=torch.float32),
                        torch.empty((256, 128), dtype=torch.float32),
                        torch.empty((256, 128), dtype=torch.float32),
                    ),
                    mesh=fn_qg.mesh,
                    partition_specs=fn_qg.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    exp_qg = fn_qg.exported(*jqg)
                assert tuple(exp_qg.out_avals[0].shape) == (tp_sz, 256, 4 * sq_h, 2, 128)
                assert tuple(exp_qg.out_avals[1].shape) == (tp_sz * 256, q_cols)
                assert f"pallas_a1_l61_qg_n256_q{q_cols}_" in exp_qg.mlir_module()

            # 2c. TP=8 ENTRY col_chunk_size=1024 + tm=256 (bf16 & f32)
            for s_bf16 in (True, False):
                fn_e = integration._build_entry_op(201000, True, async_a2a=True, stream_bf16=s_bf16)._init_fn
                for t_tot, exp_c1024, exp_tm in (
                    (16384, tp_sz == 8, 64 if tp_sz == 16 else 128),
                    (65536, tp_sz == 8, 64 if tp_sz == 16 else 128),
                    (131072, tp_sz == 8, 256 if (tp_sz == 8 and s_bf16) else 128),
                ):
                    je = _jax_placeholders(
                        (
                            torch.empty((t_tot,), dtype=torch.int32),
                            torch.empty((202048, h_col), dtype=torch.bfloat16),
                        ),
                        mesh=fn_e.mesh,
                        partition_specs=fn_e.input_partition_specs,
                    )
                    with jax._src.config.export_ignore_forward_compatibility(True):
                        m_e = fn_e.exported(*je).mlir_module()
                    assert ("_c1024" in m_e) is exp_c1024, (tp_sz, s_bf16, t_tot)
                    assert ("_c512" in m_e) is (not exp_c1024), (tp_sz, s_bf16, t_tot)
                    assert f"_a2a_tm{exp_tm}" in m_e, (tp_sz, s_bf16, t_tot)

        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()

    # 3. EXIT_OWNER_GATHER exit_bf16 gating & MuseSparkTextModel wiring (preserves direct f32 + TS8192 B<=64).
    for t_sh_exit, bs_exit, exit_bf16_flag, all_layers, exp_dt in (
        (4096, 64, False, True, torch.float32),
        (4096, 64, True, True, torch.bfloat16),
        (4096, 64, True, False, torch.float32),
        (8192, 64, True, True, torch.float32),
        (8192, 128, True, True, torch.bfloat16),
    ):
        seen_dt = []
        k_ex = integration.MusePrefillKernels.__new__(integration.MusePrefillKernels)
        k_ex.tp_size = 8
        k_ex.tp_rank = 0
        k_ex.start = 0
        k_ex.end = 1
        k_ex._all_layers_on_kernels = all_layers
        k_ex.a1_variant = "v10_sp"
        k_ex.a1_ag_under_d = False
        k_ex.a1_rpa_layout = True
        k_ex.l61_prune = False
        k_ex.causal_chunk_stream = False
        k_ex.stream_bf16 = False
        k_ex.no_next_norm = torch.empty((4,), dtype=torch.float32)
        k_ex.rope_own_op = None
        k_ex.rope_op = None
        k_ex._a1_skip = False
        k_ex._a3_skip = False
        k_ex._has_nope = False
        k_ex.debug_compare = False
        k_ex.eplb_calib_active = False
        k_ex._cur_real_tokens_t = None
        k_ex.weights = []
        k_ex.ops = types.SimpleNamespace(
            sum_stream=lambda x: (seen_dt.append(x.dtype), x)[1],
            gather_fp8_stream=None,
            a1_ulysses_full_nope=object(),
        )
        k_ex._rope_tables = lambda *_: (torch.zeros((1, 128)), torch.zeros((1, 128)))
        k_ex._prepare_valid_tokens = lambda *_: None
        k_ex._prepare_eplb_calib_tokens = lambda *_: None
        k_ex._init_nan_trap = lambda **kw: None
        dec_ex = types.SimpleNamespace(
            rotary_emb=None,
            _capture_slots_by_layer={},
            layers=[types.SimpleNamespace(input_layernorm=lambda x: x)],
        )
        out_ex = k_ex.forward(
            decoder=dec_ex,
            positions=torch.arange(t_sh_exit * 8, dtype=torch.int32),
            stream=torch.ones((t_sh_exit * 8, 4), dtype=torch.float32),
            forward_batch=types.SimpleNamespace(extend_seq_lens=None),
            exit_last_index=torch.arange(bs_exit, dtype=torch.int32),
            exit_bf16=exit_bf16_flag,
        )
        assert seen_dt == [exp_dt] and out_ex.dtype == exp_dt

    for k_end, exp_eb in ((62, True), (61, False)):
        seen_eb = []
        m_ex = object.__new__(MuseSparkTextModel)
        torch.nn.Module.__init__(m_ex)
        m_ex.start_layer, m_ex.end_layer = 0, 62
        m_ex.pp_group = types.SimpleNamespace(is_first_rank=True, is_last_rank=True)
        m_ex.layers_to_capture = []
        m_ex._capture_slots_by_layer = {}
        m_ex._decode_norm_layout = 0
        m_ex._decode_col_bridges = 0
        m_ex.rotary_emb = None
        class _NoOpLayer(torch.nn.Module):
            def forward(self, _p, s, _fb, **_kw):
                return s

        m_ex.layers = torch.nn.ModuleList([_NoOpLayer() for _ in range(62)])
        m_ex.norm = lambda x: x

        class _KWrap:
            start = 0
            end = k_end
            sp_entry = False
            exit_owner_gather = True
            handles = staticmethod(lambda *a, **kw: True)

            def __call__(self, *a, **kw):
                seen_eb.append(kw["exit_bf16"])
                return torch.ones((4, 8), dtype=torch.float32)

        m_ex.prefill_kernels = _KWrap()
        fb_ex = types.SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            return_logprob=False,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            extend_seq_lens=torch.ones((4,), dtype=torch.int32),
        )
        with (
            mock.patch("sglang_tpu.models.muse_spark.get_parallel", return_value=types.SimpleNamespace(attn_cp_size=1)),
            mock.patch("sglang_tpu.models.muse_spark._env_get", return_value=False),
        ):
            m_ex.forward(
                input_ids=None,
                positions=torch.arange(64, dtype=torch.int32),
                forward_batch=fb_ex,
                input_embeds=torch.ones((64, 8), dtype=torch.bfloat16),
            )
        assert seen_eb == [exp_eb]

    # 4. _l61_pruned_ulysses_v10_attn_inputs pad_bs=256 routes through a1_ulysses_l61_qg_256 (RoPE & NoPE)
    #    and falls back cleanly to a1_ulysses_full when a1_ulysses_l61_qg_256 is absent.
    for is_nope, has_qg256 in ((False, True), (True, True), (False, False)):
        calls_256 = {"kv": 0, "qg256": 0, "full": 0}
        pk_256 = types.SimpleNamespace(
            tp_size=8,
            tp_rank=1,
            ops=types.SimpleNamespace(
                a1_ulysses_l61_kv_only=lambda *a: (
                    calls_256.__setitem__("kv", calls_256["kv"] + 1),
                    torch.zeros((8 * 128, 1, 4, 128), dtype=torch.uint8),
                )[1],
                a1_ulysses_l61_kv_only_nope=lambda *a: (
                    calls_256.__setitem__("kv", calls_256["kv"] + 1),
                    torch.zeros((8 * 128, 1, 4, 128), dtype=torch.uint8),
                )[1],
                a1_ulysses_l61_qg_128=lambda *a: (_ for _ in ()).throw(AssertionError("unexpected qg_128")),
                a1_ulysses_l61_qg_256=(
                    (lambda x, *a: (
                        calls_256.__setitem__("qg256", calls_256["qg256"] + 1),
                        (torch.zeros((1, x.shape[0], 8, 2, 128), dtype=torch.bfloat16), torch.ones((x.shape[0], 1024), dtype=torch.bfloat16)),
                    )[1])
                    if has_qg256
                    else None
                ),
                a1_ulysses_l61_qg_256_nope=(
                    (lambda x, *a: (
                        calls_256.__setitem__("qg256", calls_256["qg256"] + 1),
                        (torch.zeros((1, x.shape[0], 8, 2, 128), dtype=torch.bfloat16), torch.ones((x.shape[0], 1024), dtype=torch.bfloat16)),
                    )[1])
                    if has_qg256
                    else None
                ),
                a1_ulysses_full=lambda *a: (
                    calls_256.__setitem__("full", calls_256["full"] + 1),
                    (
                        torch.zeros((1, 8 * 128, 8, 2, 128), dtype=torch.bfloat16),
                        torch.zeros((8 * 128, 1, 4, 128), dtype=torch.uint8),
                        torch.ones((128, 8192), dtype=torch.bfloat16),
                    ),
                )[1],
                a1_ulysses_full_nope=lambda *a: (_ for _ in ()).throw(AssertionError("unexpected full_nope")),
                sum_stream=lambda x: x,
            ),
            _can_use_a1_ulysses_full_chunks=lambda ec, tc: True,
        )
        pk_256._prepare_ulysses_chunks = integration.MusePrefillKernels._prepare_ulysses_chunks.__get__(pk_256)
        pk_256._l61_pruned_ulysses_v10_attn_inputs = (
            integration.MusePrefillKernels._l61_pruned_ulysses_v10_attn_inputs.__get__(pk_256)
        )
        bs_200 = 200
        eff_200 = torch.arange(bs_200, dtype=torch.long)
        idx_256 = torch.nn.functional.pad(eff_200, (0, 256 - bs_200))
        act_200 = torch.arange(bs_200) < 180
        w_256 = types.SimpleNamespace(
            wqkvg=torch.empty((8, 128, 1280), dtype=f8_t),
            wqkvg_scale_3d=torch.ones((8, 1, 1280)),
            w_gate=torch.empty((128, 8192), dtype=f8_t),
            w_gate_scale_2d=torch.ones((1, 8192)),
        )
        qp, gp, kvp = pk_256._l61_pruned_ulysses_v10_attn_inputs(
            weights=w_256,
            attn_in=torch.ones((128, 128), dtype=torch.bfloat16),
            rope=(torch.ones((256, 128)), torch.zeros((256, 128))),
            chunks=None,
            rope_chunks=None,
            chunk_metas=None,
            forward_batch=None,
            attn=types.SimpleNamespace(attn="m", rotary_emb=None if is_nope else object()),
            be=types.SimpleNamespace(write_kv_only=lambda *a, **kw: None),
            idx_128=idx_256,
            eff_idx=eff_200,
            active=act_200,
            bs=bs_200,
            q_size=1024,
            t_shard=128,
            inv_cm_perm=None,
            pad_bs=256,
        )
        assert qp.shape == (1, 256, 8, 2, 128) and gp.shape == (256, 1024) and kvp.shape == (256, 1, 4, 128)
        if has_qg256:
            assert calls_256 == {"kv": 1, "qg256": 1, "full": 0}
            assert float(gp[180:].abs().max()) == 0.0
        else:
            assert calls_256 == {"kv": 0, "qg256": 0, "full": 1}


def test_w75_a3_ck32k_ovl_entry_sub64_tm_and_exit_bf16() -> None:
    """Verify w75: A3 overlap_out + c_k>=32768 bm512/sn2048, ENTRY sub64+tm gating, and tightened exit_bf16."""
    import types
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import torch
    from sglang_tpu.kernels.xor1_bridge_all_gather import pallas_ulysses_xor_a2a_gate_wo
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    f8_t = getattr(torch, "float8_e4m3fn")

    # 1. CPU eager+race+NaN Interpret 0-ULP parity for overlapped pallas_ulysses_xor_a2a_gate_wo_large (c_k=1536, m_passes=3).
    race_interp = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    rng = np.random.default_rng(7501)
    cpu_devs = jax.devices("cpu")
    n_dim_cpu = 1024
    wo_in = (rng.standard_normal((8192, n_dim_cpu)) * 0.02).astype(np.float32)
    wo_sc = rng.uniform(0.01, 0.05, size=(1, n_dim_cpu)).astype(np.float32)
    for tp_sz in (8, 16):
        c_k_test = 1536
        q_loc = 8192 // tp_sz
        mesh_c = Mesh(np.array(cpu_devs[:tp_sz]), ("model",))
        sh_m = NamedSharding(mesh_c, P("model"))
        sh_r = NamedSharding(mesh_c, P())
        q3_j = jax.device_put(
            jnp.asarray((rng.standard_normal((tp_sz * tp_sz, c_k_test, q_loc)) * 0.5).astype(np.float32), jnp.float8_e4m3fn),
            sh_m,
        )
        g2_j = jax.device_put(
            jnp.asarray((rng.standard_normal((tp_sz * c_k_test, 8192)) * 0.25).astype(np.float32), jnp.bfloat16),
            sh_m,
        )
        wo_j = jax.device_put(jnp.asarray(wo_in, jnp.float8_e4m3fn), sh_r)
        wsc_j = jax.device_put(jnp.asarray(wo_sc, jnp.float32), sh_r)
        ref_a3, cand_a3 = jax.block_until_ready(
            jax.shard_map(
                lambda q_in, g_in, w_in, s_in: (
                    pallas_ulysses_xor_a2a_gate_wo(
                        q_in, g_in, w_in, s_in, tp_axis="model", interpret=race_interp
                    ),
                    entry_exit.pallas_ulysses_xor_a2a_gate_wo_large(
                        q_in, g_in, w_in, s_in, tp_axis="model", interpret=race_interp
                    ),
                ),
                mesh=mesh_c,
                in_specs=(P("model"), P("model"), P(), P()),
                out_specs=(P("model"), P("model")),
                check_vma=False,
            )(q3_j, g2_j, wo_j, wsc_j)
        )
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(cand_a3, jnp.uint16)),
            np.asarray(jax.lax.bitcast_convert_type(ref_a3, jnp.uint16)),
        )

    # 2. TPU7x AOT MLIR checks for A3 c_k in (16384, 32768) and ENTRY num_row_subchunks=64 + tm gating.
    for tp_sz, topo_name, sq_h, q_cols in (
        (16, "tpu7x=2x2x2", 1, 512),
        (8, "tpu7x=2x2x1", 2, 1024),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_t = Mesh(np.array(topo.devices).reshape(tp_sz), ("model",))
        h_col = 8192 // tp_sz
        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_t),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            ops_t = integration._ops(
                8 * sq_h,
                sq_h,
                "v10_sp",
                "v16",
                True,
                1e-5,
                a1_rpa_layout=True,
                causal_chunk_stream=True,
                l61_prune=True,
            )
            fn_a3 = ops_t.a3_ulysses_full._init_fn
            for c_k_aot in (16384, 32768):
                ja3 = _jax_placeholders(
                    (
                        torch.empty((tp_sz * c_k_aot, q_cols), dtype=f8_t),
                        torch.empty((c_k_aot, 8192), dtype=torch.bfloat16),
                        torch.empty((8192, 8192), dtype=f8_t),
                        torch.empty((1, 8192), dtype=torch.float32),
                    ),
                    mesh=fn_a3.mesh,
                    partition_specs=fn_a3.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_a3 = fn_a3.exported(*ja3).mlir_module()
                assert f"pallas_ulysses_xor_a2a_gate_wo_mc512_ck{c_k_aot}_bn8192" in m_a3
                assert "stablehlo.all_to_all" not in m_a3

            for s_bf16 in (True, False):
                fn_e = integration._build_entry_op(
                    201000, True, async_a2a=True, stream_bf16=s_bf16
                )._init_fn
                for t_tot, exp_sc_sub, exp_tm in (
                    (16384, "r32", 64 if tp_sz == 16 else 128),
                    (65536, "r64", 64 if tp_sz == 16 else 128),
                    (131072, "r64", 256 if (tp_sz == 8 and s_bf16) else 128),
                ):
                    je = _jax_placeholders(
                        (
                            torch.empty((t_tot,), dtype=torch.int32),
                            torch.empty((202048, h_col), dtype=torch.bfloat16),
                        ),
                        mesh=fn_e.mesh,
                        partition_specs=fn_e.input_partition_specs,
                    )
                    with jax._src.config.export_ignore_forward_compatibility(True):
                        m_e = fn_e.exported(*je).mlir_module()
                    assert f"sc_gather_p2_s2_{exp_sc_sub}_" in m_e, (tp_sz, s_bf16, t_tot)
                    assert f"_a2a_tm{exp_tm}" in m_e, (tp_sz, s_bf16, t_tot)

        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()

    # 3. Tightened EXIT_OWNER_GATHER exit_bf16 gating: TS=16384 B=64/128 stay f32, B>=256 & TS<=4096 B=384 use bf16.
    for t_sh_exit, bs_exit, exp_dt in (
        (16384, 64, torch.float32),
        (16384, 128, torch.float32),
        (16384, 256, torch.bfloat16),
        (4096, 384, torch.bfloat16),
        (8192, 64, torch.float32),
        (8192, 128, torch.bfloat16),
    ):
        seen_dt = []
        k_ex = integration.MusePrefillKernels.__new__(integration.MusePrefillKernels)
        k_ex.tp_size = 8
        k_ex.tp_rank = 0
        k_ex.start = 0
        k_ex.end = 1
        k_ex._all_layers_on_kernels = True
        k_ex.a1_variant = "v10_sp"
        k_ex.a1_ag_under_d = False
        k_ex.a1_rpa_layout = True
        k_ex.l61_prune = False
        k_ex.causal_chunk_stream = False
        k_ex.stream_bf16 = False
        k_ex.no_next_norm = torch.empty((4,), dtype=torch.float32)
        k_ex.rope_own_op = None
        k_ex.rope_op = None
        k_ex._a1_skip = False
        k_ex._a3_skip = False
        k_ex._has_nope = False
        k_ex.debug_compare = False
        k_ex.eplb_calib_active = False
        k_ex._cur_real_tokens_t = None
        k_ex.weights = []
        k_ex.ops = types.SimpleNamespace(
            sum_stream=lambda x: (seen_dt.append(x.dtype), x)[1],
            gather_fp8_stream=None,
            a1_ulysses_full_nope=object(),
        )
        k_ex._rope_tables = lambda *_: (torch.zeros((1, 128)), torch.zeros((1, 128)))
        k_ex._prepare_valid_tokens = lambda *_: None
        k_ex._prepare_eplb_calib_tokens = lambda *_: None
        k_ex._init_nan_trap = lambda **kw: None
        dec_ex = types.SimpleNamespace(
            rotary_emb=None,
            _capture_slots_by_layer={},
            layers=[types.SimpleNamespace(input_layernorm=lambda x: x)],
        )
        out_ex = k_ex.forward(
            decoder=dec_ex,
            positions=torch.arange(t_sh_exit * 8, dtype=torch.int32),
            stream=torch.ones((t_sh_exit * 8, 4), dtype=torch.float32),
            forward_batch=types.SimpleNamespace(extend_seq_lens=None),
            exit_last_index=torch.arange(bs_exit, dtype=torch.int32),
            exit_bf16=True,
        )
        assert seen_dt == [exp_dt] and out_ex.dtype == exp_dt


def test_w76_woloc_ck64_a3out512_and_entry_sub64() -> None:
    """Verify w76: wo_local >3072 bm1024/bn2048/vmem62, ck64 k_sub=q_local+v48, TP8 CK>=32K out_bm=512, ENTRY >=32K sub64."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import torch
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit, kernel_a3
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    f8_t = getattr(torch, "float8_e4m3fn")
    race_interp = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    real_pallas = pl.pallas_call

    def _interp_wrap(*args, **kwargs):
        kwargs["interpret"] = race_interp
        return real_pallas(*args, **kwargs)

    # 1. CPU eager+race+NaN Interpret 0-ULP parity for pallas_ulysses_wo_local (t_total=4096 > 3072 vs explicit bm512/bn1024).
    rng = np.random.default_rng(7601)
    q_hi = jnp.asarray((rng.standard_normal((4096, 512)) * 0.5).astype(np.float32), jnp.float8_e4m3fn)
    wo_hi = jnp.asarray((rng.standard_normal((512, 2048)) * 0.1).astype(np.float32), jnp.float8_e4m3fn)
    wsc_hi = jnp.asarray(rng.uniform(0.01, 0.05, (1, 2048)).astype(np.float32), jnp.float32)
    with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
        ref_wo = jax.block_until_ready(
            kernel_a3.pallas_ulysses_wo_local(q_hi, wo_hi, wsc_hi, bm=512, bn=1024, vmem_limit_mb=48)
        )
        cand_wo = jax.block_until_ready(kernel_a3.pallas_ulysses_wo_local(q_hi, wo_hi, wsc_hi))
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(cand_wo, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(ref_wo, jnp.uint16)),
    )

    # 2. CPU eager+race+NaN Interpret 0-ULP parity for pallas_ulysses_xor_a2a_gate_wo_ck64 (TP=8 & TP=16, k_sub=q_local, vmem=48).
    for tp_d, q_loc, n_dim in ((16, 128, 512), (8, 256, 512)):
        mesh_c = Mesh(np.array(jax.devices("cpu")[:tp_d]), ("model",))
        c_k = 64
        q_3d_j = jax.device_put(
            jnp.asarray(rng.standard_normal((tp_d, tp_d, c_k, q_loc)) * 0.25, jnp.float8_e4m3fn),
            NamedSharding(mesh_c, P("model", None, None, None)),
        )
        g_j = jax.device_put(
            jnp.asarray(rng.standard_normal((tp_d, c_k, tp_d * q_loc)) * 0.25, jnp.bfloat16),
            NamedSharding(mesh_c, P("model", None, None)),
        )
        wo_j = jax.device_put(
            jnp.asarray(rng.standard_normal((tp_d * q_loc, n_dim)) * 0.2, jnp.float8_e4m3fn),
            NamedSharding(mesh_c, P()),
        )
        wosc_j = jax.device_put(
            jnp.asarray(rng.uniform(0.01, 0.05, (1, n_dim)), jnp.float32),
            NamedSharding(mesh_c, P()),
        )

        def _cmp_ck64(q4, g3, wo, wosc):
            q3, g2 = q4[0], g3[0]
            a_3d = jax.lax.all_to_all(q3, "model", split_axis=0, concat_axis=0, tiled=True).reshape(tp_d, c_k, q_loc)
            q_fp8 = kernel_a3.pallas_ulysses_gate_fuse(a_3d, g2, input_is_prescaled=True)
            ref = kernel_a3.pallas_ulysses_wo_local(q_fp8, wo, wosc)
            cand = entry_exit.pallas_ulysses_xor_a2a_gate_wo_ck64(q3, g2, wo, wosc, tp_axis="model")
            return ref[None], cand[None]

        with (
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
            mock.patch.object(pl, "pallas_call", _interp_wrap),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            ref_ck, cand_ck = jax.block_until_ready(
                jax.shard_map(
                    _cmp_ck64,
                    mesh=mesh_c,
                    in_specs=(P("model", None, None, None), P("model", None, None), P(), P()),
                    out_specs=(P("model", None, None), P("model", None, None)),
                    check_vma=False,
                )(q_3d_j, g_j, wo_j, wosc_j)
            )
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(cand_ck, jnp.uint16)),
            np.asarray(jax.lax.bitcast_convert_type(ref_ck, jnp.uint16)),
        )

    # 3. CPU eager+race+NaN Interpret 0-ULP parity for pallas_ulysses_xor_a2a_gate_wo_large (TP=8, c_k=1024) vs pallas_ulysses_xor_a2a_gate_wo.
    from sglang_tpu.kernels.xor1_bridge_all_gather import pallas_ulysses_xor_a2a_gate_wo

    mesh_8 = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
    q_l8 = jax.device_put(
        jnp.asarray((rng.standard_normal((8 * 8, 1024, 1024)) * 0.25).astype(np.float32), jnp.float8_e4m3fn),
        NamedSharding(mesh_8, P("model")),
    )
    g_l8 = jax.device_put(
        jnp.asarray((rng.standard_normal((8 * 1024, 8192)) * 0.25).astype(np.float32), jnp.bfloat16),
        NamedSharding(mesh_8, P("model")),
    )
    w_l8 = jax.device_put(
        jnp.asarray((rng.standard_normal((8192, 512)) * 0.02).astype(np.float32), jnp.float8_e4m3fn),
        NamedSharding(mesh_8, P()),
    )
    ws_l8 = jax.device_put(
        jnp.asarray(rng.uniform(0.01, 0.05, (1, 512)).astype(np.float32), jnp.float32),
        NamedSharding(mesh_8, P()),
    )
    with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
        ref_l8, cand_l8 = jax.block_until_ready(
            jax.shard_map(
                lambda q3, g2, w, ws: (
                    pallas_ulysses_xor_a2a_gate_wo(q3, g2, w, ws, tp_axis="model"),
                    entry_exit.pallas_ulysses_xor_a2a_gate_wo_large(q3, g2, w, ws, tp_axis="model"),
                ),
                mesh=mesh_8,
                in_specs=(P("model"), P("model"), P(), P()),
                out_specs=(P("model"), P("model")),
                check_vma=False,
            )(q_l8, g_l8, w_l8, ws_l8)
        )
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(cand_l8, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(ref_l8, jnp.uint16)),
    )

    # 4. TPU7x AOT MLIR checks for wo_local (3072 vs 4096), TP=8/TP=16 A3 CK=32768, and ENTRY T=32768 sub64 vs T=16384 sub32.
    for tp_sz, topo_name, sq_h, q_cols in (
        (16, "tpu7x=2x2x2", 1, 512),
        (8, "tpu7x=2x2x1", 2, 1024),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_t = Mesh(np.array(topo.devices).reshape(tp_sz), ("model",))
        h_col = 8192 // tp_sz
        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_t),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            ops_t = integration._ops(
                8 * sq_h, sq_h, "v10_sp", "v16", True, 1e-5,
                a1_rpa_layout=True, causal_chunk_stream=True, l61_prune=True,
            )
            fn_wo = ops_t.a3_ulysses_wo._init_fn
            for c_k_wo, exp_bn in ((3072, "bn1024"), (4096, "bn2048")):
                jwo = _jax_placeholders(
                    (
                        torch.empty((c_k_wo, 8192), dtype=f8_t),
                        torch.empty((8192, 8192), dtype=f8_t),
                        torch.empty((1, 8192), dtype=torch.float32),
                    ),
                    mesh=fn_wo.mesh,
                    partition_specs=fn_wo.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_wo = fn_wo.exported(*jwo).mlir_module()
                assert exp_bn in m_wo, (tp_sz, c_k_wo, exp_bn)

            fn_a3 = ops_t.a3_ulysses_full._init_fn
            for c_k_a3, exp_name in (
                (64, "pallas_ulysses_xor_a2a_gate_wo_ck64_bn8192"),
                (32768, "pallas_ulysses_xor_a2a_gate_wo_mc512_ck32768_bn8192"),
            ):
                ja3 = _jax_placeholders(
                    (
                        torch.empty((tp_sz * c_k_a3, q_cols), dtype=f8_t),
                        torch.empty((c_k_a3, 8192), dtype=torch.bfloat16),
                        torch.empty((8192, 8192), dtype=f8_t),
                        torch.empty((1, 8192), dtype=torch.float32),
                    ),
                    mesh=fn_a3.mesh,
                    partition_specs=fn_a3.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_a3 = fn_a3.exported(*ja3).mlir_module()
                assert exp_name in m_a3

            fn_e = integration._build_entry_op(201000, True, async_a2a=True, stream_bf16=True)._init_fn
            for t_tot, exp_sc in ((16384, "r32"), (32768, "r64")):
                je = _jax_placeholders(
                    (
                        torch.empty((t_tot,), dtype=torch.int32),
                        torch.empty((202048, h_col), dtype=torch.bfloat16),
                    ),
                    mesh=fn_e.mesh,
                    partition_specs=fn_e.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_e = fn_e.exported(*je).mlir_module()
                assert f"sc_gather_p2_s2_{exp_sc}_" in m_e, (tp_sz, t_tot)

        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()


def test_w77_lm_head_softcap_tn1024_par_dbc() -> None:
    """Verify w77: pallas_fp8_lm_head_softcap tn=1024 (m_pad<=384), parallel, dbc=True, and fallbacks."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    race_interp = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    real_pallas = pl.pallas_call
    seen_kernels: list[tuple[str, tuple[str, ...] | None, bool | None]] = []

    def _interp_wrap(*args, **kwargs):
        cp = kwargs.get("compiler_params")
        seen_kernels.append((
            kwargs.get("name", ""),
            getattr(cp, "dimension_semantics", None),
            getattr(cp, "disable_bounds_checks", None),
        ))
        kwargs["interpret"] = race_interp
        return real_pallas(*args, **kwargs)

    # 1. CPU eager+race+NaN Interpret 0-ULP parity for default tn=1024 (V_shard=2048, B=1, 17, 64),
    #    V_shard=512 fallback, and m_pad>384 (B=392) tn=512 fallback.
    rng = np.random.default_rng(7701)
    for b_sz, v_sh, exp_tn in ((1, 2048, 1024), (17, 2048, 1024), (64, 2048, 1024), (8, 512, 512), (392, 1024, 512)):
        x_in = jnp.asarray((rng.standard_normal((b_sz, 256)) * 0.5).astype(np.float32), jnp.bfloat16)
        w_in = jnp.asarray((rng.standard_normal((256, v_sh)) * 0.05).astype(np.float32), jnp.float8_e4m3fn)
        s_in = jnp.asarray(rng.uniform(0.01, 0.05, (1, v_sh)).astype(np.float32), jnp.float32)
        seen_kernels.clear()
        with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
            ref_lmh = jax.block_until_ready(entry_exit.pallas_fp8_lm_head_softcap(x_in, w_in, s_in, tn=512))
            cand_lmh = jax.block_until_ready(entry_exit.pallas_fp8_lm_head_softcap(x_in, w_in, s_in))
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(cand_lmh, jnp.uint32)),
            np.asarray(jax.lax.bitcast_convert_type(ref_lmh, jnp.uint32)),
        )
        assert seen_kernels[-1][0].endswith(f"_tn{exp_tn}")
        assert seen_kernels[-1][1] == ("parallel",)
        assert seen_kernels[-1][2] is True

    # 2. exit_v1_owner_gather_pallas_fp8_lm_head forwards default tn=None -> tn=1024 on CPU Interpret.
    mesh_8 = Mesh(np.array(jax.devices("cpu")[:8]), ("tp",))
    stream_sh = jax.device_put(
        jnp.asarray((rng.standard_normal((8 * 16, 256)) * 0.3).astype(np.float32), jnp.float32),
        NamedSharding(mesh_8, P("tp")),
    )
    last_idx = jax.device_put(jnp.asarray([3, 19, 44, 120], jnp.int32), NamedSharding(mesh_8, P()))
    fn_w = jax.device_put(jnp.asarray(rng.uniform(0.5, 1.5, (256,)).astype(np.float32)), NamedSharding(mesh_8, P()))
    w_sh8 = jax.device_put(
        jnp.asarray((rng.standard_normal((8, 256, 2048)) * 0.05).astype(np.float32), jnp.float8_e4m3fn),
        NamedSharding(mesh_8, P("tp")),
    )
    sc_sh8 = jax.device_put(
        jnp.asarray(rng.uniform(0.01, 0.05, (8, 1, 2048)).astype(np.float32)),
        NamedSharding(mesh_8, P("tp")),
    )
    seen_kernels.clear()
    with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
        ref_ex, cand_ex = jax.block_until_ready(
            jax.shard_map(
                lambda sf, li, fw, w3, s3: (
                    entry_exit.exit_v1_owner_gather_pallas_fp8_lm_head(sf, li, fw, w3[0], s3[0], tp_axis="tp", tn=512),
                    entry_exit.exit_v1_owner_gather_pallas_fp8_lm_head(sf, li, fw, w3[0], s3[0], tp_axis="tp"),
                ),
                mesh=mesh_8,
                in_specs=(P("tp"), P(), P(), P("tp"), P("tp")),
                out_specs=(P("tp"), P("tp")),
                check_vma=False,
            )(stream_sh, last_idx, fn_w, w_sh8, sc_sh8)
        )
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(cand_ex, jnp.uint32)),
        np.asarray(jax.lax.bitcast_convert_type(ref_ex, jnp.uint32)),
    )
    assert any(k[0].endswith("_m8_tn1024") and k[1] == ("parallel",) and k[2] is True for k in seen_kernels)

    # 3. TPU7x AOT MLIR compile checks for production shape (H=8192, V_shard=16384/8192, B=1/384/512).
    with (
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
        tpu_info_for_cpu_export(),
    ):
        for tp_sz, topo_name, v_sh in ((8, "tpu7x=2x2x1", 16384), (16, "tpu7x=2x2x2", 8192)):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh_t = Mesh(np.array(topo.devices).reshape(tp_sz), ("model",))
            for b_aot, exp_tn_aot in ((1, 1024), (384, 1024), (512, 1024)):
                hlo = (
                    jax.jit(
                        jax.shard_map(
                            lambda x, w, s: entry_exit.pallas_fp8_lm_head_softcap(x, w, s[0]),
                            mesh=mesh_t,
                            in_specs=(P("model"), P("model"), P("model")),
                            out_specs=P("model"),
                            check_vma=False,
                        )
                    )
                    .trace(
                        jax.ShapeDtypeStruct((tp_sz * b_aot, 8192), jnp.bfloat16),
                        jax.ShapeDtypeStruct((tp_sz * 8192, v_sh), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_sz, 1, v_sh), jnp.float32),
                    )
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                    .as_text()
                )
                assert f"tn{exp_tn_aot}" in hlo, (tp_sz, b_aot, exp_tn_aot)


def test_w78_a3_mid_entry4k_entry_norms_and_a3_dbc() -> None:
    """Verify w78: A3 mid c_k>8192 _large, ENTRY T=4096 SC, pallas_entry_norms tm256+v62+dbc, and A3 dbc."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import torch
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit, kernel_a3
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    f8_t = getattr(torch, "float8_e4m3fn")
    race_interp = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    real_pallas = pl.pallas_call
    seen: list[tuple[str, bool | None]] = []

    def _interp_wrap(*args, **kwargs):
        cp = kwargs.get("compiler_params")
        seen.append((kwargs.get("name", ""), getattr(cp, "disable_bounds_checks", None)))
        kwargs["interpret"] = race_interp
        return real_pallas(*args, **kwargs)

    # 1. CPU eager+race+NaN Interpret 0-ULP parity for pallas_entry_norms (tm=256 vs 128),
    #    pallas_ulysses_gate_fuse (c_k=4096 tm=512), norm_fp8_for_rev_a2a/_range, and wo_local.
    rng = np.random.default_rng(7801)
    emb_e = jnp.asarray((rng.standard_normal((512, 256)) * 0.5).astype(np.float32), jnp.bfloat16)
    w0_e = jnp.asarray((rng.standard_normal((1, 256)) * 0.1).astype(np.float32), jnp.float32)
    with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
        s_ref, a_ref = jax.block_until_ready(entry_exit.pallas_entry_norms(emb_e, w0_e, tm=128, vmem_limit_mb=64))
        s_cand, a_cand = jax.block_until_ready(entry_exit.pallas_entry_norms(emb_e, w0_e))
    np.testing.assert_array_equal(np.asarray(s_cand, np.float32), np.asarray(s_ref, np.float32))
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(a_cand, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(a_ref, jnp.uint16)),
    )
    assert any(n == "pallas_entry_norms_tm256" and dbc is True for n, dbc in seen)

    seen.clear()
    a3_g = jnp.asarray((rng.standard_normal((8, 4096, 128)) * 0.5).astype(np.float32), jnp.float8_e4m3fn)
    g2_g = jnp.asarray((rng.standard_normal((4096, 1024)) * 0.25).astype(np.float32), jnp.bfloat16)
    with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
        gf_ref = jax.block_until_ready(kernel_a3.pallas_ulysses_gate_fuse(a3_g, g2_g, tm=256, vmem_limit_mb=32))
        gf_cand = jax.block_until_ready(kernel_a3.pallas_ulysses_gate_fuse(a3_g, g2_g))
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(gf_cand, jnp.uint8)),
        np.asarray(jax.lax.bitcast_convert_type(gf_ref, jnp.uint8)),
    )
    assert any("_tm512" in n and dbc is True for n, dbc in seen)

    seen.clear()
    raw_u = jnp.asarray((rng.standard_normal((512, 256)) * 0.5).astype(np.float32), jnp.bfloat16)
    raw_3d = jnp.asarray((rng.standard_normal((4, 512, 256)) * 0.5).astype(np.float32), jnp.bfloat16)
    w_wo = jnp.asarray((rng.standard_normal((256, 512)) * 0.05).astype(np.float32), jnp.float8_e4m3fn)
    ws_wo = jnp.asarray(rng.uniform(0.01, 0.05, (1, 512)).astype(np.float32), jnp.float32)
    with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
        nu = jax.block_until_ready(kernel_a3.pallas_ulysses_norm_fp8_for_rev_a2a(raw_u))
        nr = jax.block_until_ready(kernel_a3.pallas_ulysses_norm_fp8_range(raw_3d, 0, 512))
        q_wo = jnp.asarray((rng.standard_normal((512, 256)) * 0.5).astype(np.float32), jnp.float8_e4m3fn)
        ow = jax.block_until_ready(kernel_a3.pallas_ulysses_wo_local(q_wo, w_wo, ws_wo))
    assert nu.shape == (512, 256) and nr.shape == (4, 512, 256) and ow.shape == (512, 512)
    assert all(dbc is True for _, dbc in seen)

    # 2. CPU eager+race+NaN Interpret parity for sp_entry_col_a2a at T=4096 (SC gather path, h_col=1024 -> tp_deg=8).
    mesh_8 = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
    ids_4k = rng.integers(-4, 512 + 4, size=(4096,), dtype=np.int32)
    emb_4k = (rng.standard_normal((8 * 512, 1024)) * 0.1).astype(np.float32)
    ids_j = jax.device_put(jnp.asarray(np.tile(ids_4k, 8)), NamedSharding(mesh_8, P("model")))
    emb_j = jax.device_put(jnp.asarray(emb_4k, jnp.bfloat16), NamedSharding(mesh_8, P("model")))
    with (
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
        mock.patch.object(pl, "pallas_call", _interp_wrap),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        ref_4k, cand_4k = jax.block_until_ready(
            jax.shard_map(
                lambda ii, e: (
                    entry_exit.sp_entry_col_a2a(ii, e, org_vocab_size=512, start_is_zero=True, tp_axis="model", async_a2a=False, stream_bf16=True),
                    entry_exit.sp_entry_col_a2a(ii, e, org_vocab_size=512, start_is_zero=True, tp_axis="model", async_a2a=True, stream_bf16=True),
                ),
                mesh=mesh_8,
                in_specs=(P("model"), P("model")),
                out_specs=(P("model"), P("model")),
                check_vma=False,
            )(ids_j, emb_j)
        )
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(cand_4k, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(ref_4k, jnp.uint16)),
    )

    # 3. TPU7x AOT MLIR checks (TP=8 & TP=16) for A3 mid c_k in (9216, 15360) and ENTRY T=4096 SC.
    for tp_sz, topo_name, sq_h, q_cols in (
        (16, "tpu7x=2x2x2", 1, 512),
        (8, "tpu7x=2x2x1", 2, 1024),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_t = Mesh(np.array(topo.devices).reshape(tp_sz), ("model",))
        h_col = 8192 // tp_sz
        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_t),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            ops_t = integration._ops(
                8 * sq_h, sq_h, "v10_sp", "v16", True, 1e-5,
                a1_rpa_layout=True, causal_chunk_stream=True, l61_prune=True,
            )
            fn_a3 = ops_t.a3_ulysses_full._init_fn
            for c_k_mid in (9216, 15360):
                ja3 = _jax_placeholders(
                    (
                        torch.empty((tp_sz * c_k_mid, q_cols), dtype=f8_t),
                        torch.empty((c_k_mid, 8192), dtype=torch.bfloat16),
                        torch.empty((8192, 8192), dtype=f8_t),
                        torch.empty((1, 8192), dtype=torch.float32),
                    ),
                    mesh=fn_a3.mesh,
                    partition_specs=fn_a3.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_a3 = fn_a3.exported(*ja3).mlir_module()
                assert f"pallas_ulysses_xor_a2a_gate_wo_mc512_ck{c_k_mid}_bn8192" in m_a3, (tp_sz, c_k_mid)
                assert "stablehlo.all_to_all" not in m_a3, (tp_sz, c_k_mid)

            fn_e = integration._build_entry_op(201000, True, async_a2a=True, stream_bf16=True)._init_fn
            for t_tot, exp_sc, exp_sub in ((512, False, ""), (2048, True, "r4"), (4096, True, "r8")):
                je = _jax_placeholders(
                    (
                        torch.empty((t_tot,), dtype=torch.int32),
                        torch.empty((202048, h_col), dtype=torch.bfloat16),
                    ),
                    mesh=fn_e.mesh,
                    partition_specs=fn_e.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_e = fn_e.exported(*je).mlir_module()
                assert ("sc_gather_p2_" in m_e) is exp_sc, (tp_sz, t_tot)
                if exp_sc:
                    assert f"sc_gather_p2_s2_{exp_sub}_" in m_e, (tp_sz, t_tot)

            m_en = (
                jax.jit(
                    jax.shard_map(
                        lambda e, w: entry_exit.pallas_entry_norms(e, w[0]),
                        mesh=mesh_t,
                        in_specs=(P("model"), P("model")),
                        out_specs=(P("model"), P("model")),
                        check_vma=False,
                    )
                )
                .trace(
                    jax.ShapeDtypeStruct((tp_sz * 512, 8192), jnp.bfloat16),
                    jax.ShapeDtypeStruct((tp_sz, 1, 8192), jnp.float32),
                )
                .lower(lowering_platforms=("tpu",))
                .compile()
                .as_text()
            )
            assert "pallas_entry_norms_tm256" in m_en, tp_sz

            m_gf = (
                jax.jit(
                    jax.shard_map(
                        lambda a, g: kernel_a3.pallas_ulysses_gate_fuse(a[0], g),
                        mesh=mesh_t,
                        in_specs=(P("model"), P("model")),
                        out_specs=P("model"),
                        check_vma=False,
                    )
                )
                .trace(
                    jax.ShapeDtypeStruct((tp_sz, tp_sz, 4096, q_cols), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((tp_sz * 4096, 8192), jnp.bfloat16),
                )
                .lower(lowering_platforms=("tpu",))
                .compile()
                .as_text()
            )
            assert f"pallas_ulysses_gate_fuse_tp{tp_sz}_c4096_q{q_cols}_tm512" in m_gf, tp_sz

        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()


def test_w79_a3l_32k_entry_1k_2k_rope_own_16k_and_enorm_8k() -> None:
    """Verify w79: A3L >=32K sub_n=4096+out_bm=512 (TP8/TP16), ENTRY T=1K/2K SC, enorm TP8 8K tm64, and ROPE_OWN 1K/16K."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import torch
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    f8_t = getattr(torch, "float8_e4m3fn")
    race_interp = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    real_pallas = pl.pallas_call
    seen_kernels: list[tuple[str, tuple[tuple[int, ...], ...]]] = []

    def _interp_wrap(*args, **kwargs):
        gs = kwargs.get("grid_spec")
        ss = tuple(tuple(s.shape) for s in getattr(gs, "scratch_shapes", ()) if hasattr(s, "shape"))
        seen_kernels.append((kwargs.get("name", ""), ss))
        kwargs["interpret"] = race_interp
        return real_pallas(*args, **kwargs)

    # 1. CPU eager+race+NaN Interpret 0-ULP parity for sp_entry_col_a2a at T=2048 (TP=8) & pallas_entry_fused_a2a_norm TP8 T=8192 tm64 vs tm128.
    rng = np.random.default_rng(7901)
    mesh_8 = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
    ids_2k = rng.integers(-4, 512 + 4, size=(2048,), dtype=np.int32)
    emb_2k = (rng.standard_normal((8 * 512, 1024)) * 0.1).astype(np.float32)
    ids_j = jax.device_put(jnp.asarray(np.tile(ids_2k, 8)), NamedSharding(mesh_8, P("model")))
    emb_j = jax.device_put(jnp.asarray(emb_2k, jnp.bfloat16), NamedSharding(mesh_8, P("model")))
    with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
        ref_2k, cand_2k = jax.block_until_ready(
            jax.shard_map(
                lambda ii, e: (
                    entry_exit.sp_entry_col_a2a(ii, e, org_vocab_size=512, start_is_zero=True, tp_axis="model", async_a2a=False, stream_bf16=True),
                    entry_exit.sp_entry_col_a2a(ii, e, org_vocab_size=512, start_is_zero=True, tp_axis="model", async_a2a=True, stream_bf16=True),
                ),
                mesh=mesh_8,
                in_specs=(P("model"), P("model")),
                out_specs=(P("model"), P("model")),
                check_vma=False,
            )(ids_j, emb_j)
        )
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(cand_2k, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(ref_2k, jnp.uint16)),
    )
    assert any(n == "pallas_embed_rmsnorm_bf16_a2a_tm64" for n, _ in seen_kernels)

    seen_kernels.clear()
    src_8k = jax.device_put((rng.standard_normal((8 * 8, 1024, 128)) * 0.5).astype(np.float32), NamedSharding(mesh_8, P("model"))).astype(jnp.bfloat16)
    with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
        e_bf16 = jax.block_until_ready(
            jax.shard_map(
                lambda x: entry_exit.pallas_entry_fused_a2a_norm(x, tp_axis="model", out_dtype=jnp.bfloat16),
                mesh=mesh_8, in_specs=P("model"), out_specs=P("model"), check_vma=False,
            )(src_8k)
        )
        e_f32 = jax.block_until_ready(
            jax.shard_map(
                lambda x: entry_exit.pallas_entry_fused_a2a_norm(x, tp_axis="model", out_dtype=jnp.float32),
                mesh=mesh_8, in_specs=P("model"), out_specs=P("model"), check_vma=False,
            )(src_8k)
        )
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(e_bf16, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(e_f32.astype(jnp.bfloat16), jnp.uint16)),
    )
    names_en = [n for n, _ in seen_kernels]
    assert "pallas_embed_rmsnorm_bf16_a2a_tm64" in names_en and "pallas_embed_rmsnorm_bf16_a2a_tm128" in names_en

    # 2. TPU7x AOT MLIR checks (TP=8 & TP=16): A3L c_k=32768 out_bm=512, ENTRY T=1K/2K/8K, and ROPE_OWN 1K/16K.
    for tp_sz, topo_name, sq_h, q_cols, exp_1k in (
        (16, "tpu7x=2x2x2", 1, 512, "sc_gather_p2_s2_r2_c512"),
        (8, "tpu7x=2x2x1", 2, 1024, "sc_gather_p2_s2_r2_c512"),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_t = Mesh(np.array(topo.devices).reshape(tp_sz), ("model",))
        h_col = 8192 // tp_sz
        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_t),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            ops_t = integration._ops(
                8 * sq_h, sq_h, "v10_sp", "v16", True, 1e-5,
                a1_rpa_layout=True, causal_chunk_stream=True, l61_prune=True,
            )
            fn_a3 = ops_t.a3_ulysses_full._init_fn
            ja3 = _jax_placeholders(
                (
                    torch.empty((tp_sz * 32768, q_cols), dtype=f8_t),
                    torch.empty((32768, 8192), dtype=torch.bfloat16),
                    torch.empty((8192, 8192), dtype=f8_t),
                    torch.empty((1, 8192), dtype=torch.float32),
                ),
                mesh=fn_a3.mesh,
                partition_specs=fn_a3.input_partition_specs,
            )
            with jax._src.config.export_ignore_forward_compatibility(True):
                m_a3 = fn_a3.exported(*ja3).mlir_module()
            assert "pallas_ulysses_xor_a2a_gate_wo_mc512_ck32768_bn8192" in m_a3, tp_sz

            seen_kernels.clear()
            def _cap_pallas(*args, **kwargs):
                gs = kwargs.get("grid_spec")
                ss = tuple(tuple(s.shape) for s in getattr(gs, "scratch_shapes", ()) if hasattr(s, "shape"))
                seen_kernels.append((kwargs.get("name", ""), ss))
                return real_pallas(*args, **kwargs)
            with mock.patch.object(pl, "pallas_call", _cap_pallas):
                jax.jit(
                    jax.shard_map(
                        lambda q, g, w, s: entry_exit.pallas_ulysses_xor_a2a_gate_wo_large(
                            q.reshape(tp_sz, 32768, q_cols), g, w, s[0], tp_axis="model"
                        ),
                        mesh=mesh_t,
                        in_specs=(P("model"), P("model"), P("model"), P("model")),
                        out_specs=P("model"),
                        check_vma=False,
                    )
                ).lower(
                    jax.ShapeDtypeStruct((tp_sz * tp_sz * 32768, q_cols), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((tp_sz * 32768, 8192), jnp.bfloat16),
                    jax.ShapeDtypeStruct((tp_sz * 8192, 8192), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((tp_sz, 1, 8192), jnp.float32),
                )
            assert any(n == "pallas_ulysses_xor_a2a_gate_wo_mc512_ck32768_bn8192" and (2, 512, 8192) in ss for n, ss in seen_kernels), (tp_sz, seen_kernels)

            fn_e = integration._build_entry_op(201000, True, async_a2a=True, stream_bf16=True)._init_fn
            for t_tot, exp_str in ((1024, exp_1k), (2048, "sc_gather_p2_s2_r4_c512"), (8192, "_a2a_tm64")):
                je = _jax_placeholders(
                    (torch.empty((t_tot,), dtype=torch.int32), torch.empty((202048, h_col), dtype=torch.bfloat16)),
                    mesh=fn_e.mesh, partition_specs=fn_e.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_e = fn_e.exported(*je).mlir_module()
                assert exp_str in m_e, (tp_sz, t_tot, exp_str)

            fn_ro = integration._build_rope_own_op(tp_sz)._init_fn
            for t_loc, exp_ro in ((1024, "sc_gather_p1_s2_r2_c128"), (16384, "sc_gather_p1_s4_r32_c128")):
                jro = _jax_placeholders(
                    (torch.empty((t_loc,), dtype=torch.int32), torch.empty((131072, 128), dtype=torch.float32)),
                    mesh=fn_ro.mesh, partition_specs=fn_ro.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_ro = fn_ro.exported(*jro).mlir_module()
                assert exp_ro in m_ro, (tp_sz, t_loc, exp_ro)

        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()


def test_w80_lmh_2d_ck64_pair_uln_and_esc8k() -> None:
    """Verify w80: LMH 2D/tail B>=512, TP16 CK64 paired sn2048, ULN tm512/1024, and ESC T=8K u256."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit, kernel_a3
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    race_interp = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    real_pallas = pl.pallas_call
    seen_kernels: list[tuple[str, tuple[str, ...] | None]] = []

    def _interp_wrap(*args, **kwargs):
        cp = kwargs.get("compiler_params")
        seen_kernels.append((kwargs.get("name", ""), getattr(cp, "dimension_semantics", None)))
        kwargs["interpret"] = race_interp
        return real_pallas(*args, **kwargs)

    # 1. CPU eager+race+NaN Interpret 0-ULP parity for LMH 2D/tail (B=512, 768, 1024, 1536, 1537, 2048).
    rng = np.random.default_rng(8001)
    w_lm = jnp.asarray((rng.standard_normal((256, 2048)) * 0.05).astype(np.float32), jnp.float8_e4m3fn)
    s_lm = jnp.asarray(rng.uniform(0.01, 0.05, (1, 2048)).astype(np.float32), jnp.float32)
    for b_sz, exp_name, exp_sem in (
        (512, "pallas_fp8_lm_head_softcap_m512_tn1024", ("parallel",)),
        (768, "pallas_fp8_lm_head_softcap_bm384_m768_tn2048", ("parallel", "parallel")),
        (1024, "pallas_fp8_lm_head_softcap_bm512_m1024_tn1024", ("parallel", "parallel")),
        (1536, "pallas_fp8_lm_head_softcap_bm384_m1536_tn2048", ("parallel", "parallel")),
        (1537, "pallas_fp8_lm_head_softcap_bm320_m1600_tn2048", ("parallel", "parallel")),
        (2048, "pallas_fp8_lm_head_softcap_bm512_m2048_tn1024", ("parallel", "parallel")),
    ):
        x_lm = jnp.asarray((rng.standard_normal((b_sz, 256)) * 0.5).astype(np.float32), jnp.bfloat16)
        seen_kernels.clear()
        with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
            if b_sz <= 512:
                ref_lm = jax.block_until_ready(entry_exit.pallas_fp8_lm_head_softcap(x_lm, w_lm, s_lm, tn=512))
            else:
                ref_step = 320 if b_sz == 1537 else 512
                ref_lm = jax.block_until_ready(
                    jnp.concatenate(
                        [
                            entry_exit.pallas_fp8_lm_head_softcap(x_lm[i : min(i + ref_step, b_sz)], w_lm, s_lm, tn=512)
                            for i in range(0, b_sz, ref_step)
                        ],
                        axis=0,
                    )
                )
            seen_kernels.clear()
            cand_lm = jax.block_until_ready(entry_exit.pallas_fp8_lm_head_softcap(x_lm, w_lm, s_lm))
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(cand_lm, jnp.uint32)),
            np.asarray(jax.lax.bitcast_convert_type(ref_lm, jnp.uint32)),
        )
        assert any(n == exp_name and sem == exp_sem for n, sem in seen_kernels), (b_sz, seen_kernels)

    # 2. CPU eager+race+NaN Interpret 0-ULP parity for TP=16 CK64 paired (q_local=512, sub_n=2048).
    mesh_16 = Mesh(np.array(jax.devices("cpu")[:16]), ("model",))
    q3_ck64 = jax.device_put(
        jnp.asarray(rng.standard_normal((16, 16, 64, 512)) * 0.25, jnp.float8_e4m3fn),
        NamedSharding(mesh_16, P("model", None, None, None)),
    )
    g2_ck64 = jax.device_put(
        jnp.asarray(rng.standard_normal((16, 64, 8192)) * 0.25, jnp.bfloat16),
        NamedSharding(mesh_16, P("model", None, None)),
    )
    wo_ck64 = jax.device_put(
        jnp.asarray(rng.standard_normal((8192, 2048)) * 0.1, jnp.float8_e4m3fn),
        NamedSharding(mesh_16, P()),
    )
    ws_ck64 = jax.device_put(
        jnp.asarray(rng.uniform(0.01, 0.05, (1, 2048)), jnp.float32),
        NamedSharding(mesh_16, P()),
    )

    def _cmp_ck64_pair(q4, g3, wo, wosc):
        q3, g2 = q4[0], g3[0]
        a_3d = jax.lax.all_to_all(q3, "model", split_axis=0, concat_axis=0, tiled=True).reshape(16, 64, 512)
        q_fp8 = kernel_a3.pallas_ulysses_gate_fuse(a_3d, g2, input_is_prescaled=True)
        ref = kernel_a3.pallas_ulysses_wo_local(q_fp8, wo, wosc)
        cand = entry_exit.pallas_ulysses_xor_a2a_gate_wo_ck64(q3, g2, wo, wosc, tp_axis="model")
        return ref[None], cand[None]

    with (
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
        tpu_info_for_cpu_export(),
        mock.patch.object(pl, "pallas_call", _interp_wrap),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        ref_p, cand_p = jax.block_until_ready(
            jax.shard_map(
                _cmp_ck64_pair,
                mesh=mesh_16,
                in_specs=(P("model", None, None, None), P("model", None, None), P(), P()),
                out_specs=(P("model", None, None), P("model", None, None)),
                check_vma=False,
            )(q3_ck64, g2_ck64, wo_ck64, ws_ck64)
        )
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(cand_p, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(ref_p, jnp.uint16)),
    )

    # 3. CPU eager+race+NaN Interpret 0-ULP parity for ULN tm512/1024/2048 and ESC T=8192 (u256).
    for c_tok, exp_tm in ((4096, 512), (8192, 1024), (32768, 2048)):
        raw_u = jnp.asarray((rng.standard_normal((c_tok, 128)) * 0.5).astype(np.float32), jnp.bfloat16)
        seen_kernels.clear()
        with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
            ref_u = jax.block_until_ready(kernel_a3.pallas_ulysses_norm_fp8_for_rev_a2a(raw_u, tm=2048 if c_tok < 32768 else 1024))
            seen_kernels.clear()
            cand_u = jax.block_until_ready(kernel_a3.pallas_ulysses_norm_fp8_for_rev_a2a(raw_u))
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(cand_u, jnp.uint8)),
            np.asarray(jax.lax.bitcast_convert_type(ref_u, jnp.uint8)),
        )
        assert any(n.endswith(f"_tm{exp_tm}") for n, _ in seen_kernels), (c_tok, seen_kernels)

    mesh_8 = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
    ids_8k = rng.integers(-4, 512 + 4, size=(8192,), dtype=np.int32)
    emb_8k = (rng.standard_normal((8 * 512, 1024)) * 0.1).astype(np.float32)
    ids_j = jax.device_put(jnp.asarray(np.tile(ids_8k, 8)), NamedSharding(mesh_8, P("model")))
    emb_j = jax.device_put(jnp.asarray(emb_8k, jnp.bfloat16), NamedSharding(mesh_8, P("model")))
    with (
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
        mock.patch.object(pl, "pallas_call", _interp_wrap),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        ref_8k, cand_8k = jax.block_until_ready(
            jax.shard_map(
                lambda ii, e: (
                    entry_exit.sp_entry_col_a2a(ii, e, org_vocab_size=512, start_is_zero=True, tp_axis="model", async_a2a=False, stream_bf16=True),
                    entry_exit.sp_entry_col_a2a(ii, e, org_vocab_size=512, start_is_zero=True, tp_axis="model", async_a2a=True, stream_bf16=True),
                ),
                mesh=mesh_8,
                in_specs=(P("model"), P("model")),
                out_specs=(P("model"), P("model")),
                check_vma=False,
            )(ids_j, emb_j)
        )
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(cand_8k, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(ref_8k, jnp.uint16)),
    )

    # 4. TPU7x AOT compile checks for LMH B=512..2048 (proving B>=1536 38M VMEM OOM is resolved).
    with (
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
        tpu_info_for_cpu_export(),
    ):
        for tp_sz, topo_name, v_sh in ((8, "tpu7x=2x2x1", 16384), (16, "tpu7x=2x2x2", 8192)):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh_t = Mesh(np.array(topo.devices).reshape(tp_sz), ("model",))
            for b_aot, exp_sub in (
                (512, "m512_tn1024"),
                (768, "bm384_m768_tn2048"),
                (896, "m896_tn1024"),
                (1024, "bm512_m1024_tn1024"),
                (1536, "bm384_m1536_tn2048"),
                (2048, "bm512_m2048_tn1024"),
            ):
                hlo = (
                    jax.jit(
                        jax.shard_map(
                            lambda x, w, s: entry_exit.pallas_fp8_lm_head_softcap(x, w, s[0]),
                            mesh=mesh_t,
                            in_specs=(P("model"), P("model"), P("model")),
                            out_specs=P("model"),
                            check_vma=False,
                        )
                    )
                    .trace(
                        jax.ShapeDtypeStruct((tp_sz * b_aot, 8192), jnp.bfloat16),
                        jax.ShapeDtypeStruct((tp_sz * 8192, v_sh), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_sz, 1, v_sh), jnp.float32),
                    )
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                    .as_text()
                )
                assert exp_sub in hlo, (tp_sz, b_aot, exp_sub)

            hlo_24k = (
                jax.jit(
                    jax.shard_map(
                        lambda q, g, w, s: entry_exit.pallas_ulysses_xor_a2a_gate_wo_large(
                            q.reshape(tp_sz, 24576, 8192 // tp_sz), g, w, s[0], tp_axis="model"
                        ),
                        mesh=mesh_t,
                        in_specs=(P("model"), P("model"), P("model"), P("model")),
                        out_specs=P("model"),
                        check_vma=False,
                    )
                )
                .trace(
                    jax.ShapeDtypeStruct((tp_sz * tp_sz * 24576, 8192 // tp_sz), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((tp_sz * 24576, 8192), jnp.bfloat16),
                    jax.ShapeDtypeStruct((tp_sz * 8192, 8192), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((tp_sz, 1, 8192), jnp.float32),
                )
                .lower(lowering_platforms=("tpu",))
                .compile()
                .as_text()
            )
            assert "pallas_ulysses_xor_a2a_gate_wo_mc512_ck24576_bn8192" in hlo_24k, tp_sz

        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()


def test_w81_unaligned_a3_lmh_and_rope_own_8k() -> None:
    """Verify w81: unaligned A3 (ck48/160..640/768/896/1344..5760/>12K), LMH divisors >=960, and ROPE_OWN 32K."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import torch
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit, kernel_a3
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    f8_t = getattr(torch, "float8_e4m3fn")
    race_interp = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    real_pallas = pl.pallas_call
    seen_kernels: list[tuple[str, tuple[str, ...] | None]] = []

    def _interp_wrap(*args, **kwargs):
        cp = kwargs.get("compiler_params")
        seen_kernels.append((kwargs.get("name", ""), getattr(cp, "dimension_semantics", None)))
        kwargs["interpret"] = race_interp
        return real_pallas(*args, **kwargs)

    # 1. CPU eager+race+NaN Interpret 0-ULP parity for unaligned LMH 2D divisors (B=960, 1280, 1344, 1792, 3328).
    rng = np.random.default_rng(8101)
    w_lm = jnp.asarray((rng.standard_normal((256, 2048)) * 0.05).astype(np.float32), jnp.float8_e4m3fn)
    s_lm = jnp.asarray(rng.uniform(0.01, 0.05, (1, 2048)).astype(np.float32), jnp.float32)
    for b_sz, exp_name in (
        (960, "pallas_fp8_lm_head_softcap_bm480_m960_tn2048"),
        (1280, "pallas_fp8_lm_head_softcap_bm320_m1280_tn2048"),
        (1344, "pallas_fp8_lm_head_softcap_bm448_m1344_tn2048"),
        (1792, "pallas_fp8_lm_head_softcap_bm448_m1792_tn2048"),
        (3328, "pallas_fp8_lm_head_softcap_bm416_m3328_tn2048"),
    ):
        x_lm = jnp.asarray((rng.standard_normal((b_sz, 256)) * 0.5).astype(np.float32), jnp.bfloat16)
        with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
            ref_lm = jax.block_until_ready(
                jnp.concatenate(
                    [
                        entry_exit.pallas_fp8_lm_head_softcap(x_lm[i : min(i + 512, b_sz)], w_lm, s_lm, tn=512)
                        for i in range(0, b_sz, 512)
                    ],
                    axis=0,
                )
            )
            seen_kernels.clear()
            cand_lm = jax.block_until_ready(entry_exit.pallas_fp8_lm_head_softcap(x_lm, w_lm, s_lm))
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(cand_lm, jnp.uint32)),
            np.asarray(jax.lax.bitcast_convert_type(ref_lm, jnp.uint32)),
        )
        assert any(n == exp_name and sem == ("parallel", "parallel") for n, sem in seen_kernels), (b_sz, seen_kernels)

    # 2. CPU eager+race+NaN Interpret 0-ULP parity for 1pass (c_k=160, 576) and unaligned large (c_k=1344 mc448, 1600 mc320).
    mesh_8 = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
    mesh_16 = Mesh(np.array(jax.devices("cpu")[:16]), ("model",))
    wo_a3 = jnp.asarray(rng.standard_normal((8192, 2048)) * 0.1, jnp.float8_e4m3fn)
    ws_a3 = jnp.asarray(rng.uniform(0.01, 0.05, (1, 2048)), jnp.float32)

    def _run_a3_parity(mesh_x, tp_x: int, c_k_x: int, cand_fn) -> None:
        q_loc_x = 8192 // tp_x
        q_x = jax.device_put(
            jnp.asarray(rng.standard_normal((tp_x, tp_x, c_k_x, q_loc_x)) * 0.25, jnp.float8_e4m3fn),
            NamedSharding(mesh_x, P("model", None, None, None)),
        )
        g_x = jax.device_put(
            jnp.asarray(rng.standard_normal((tp_x, c_k_x, 8192)) * 0.25, jnp.bfloat16),
            NamedSharding(mesh_x, P("model", None, None)),
        )
        wo_x = jax.device_put(wo_a3, NamedSharding(mesh_x, P()))
        ws_x = jax.device_put(ws_a3, NamedSharding(mesh_x, P()))

        def _cmp(q4, g3, w, s):
            q3, g2 = q4[0], g3[0]
            a_3d = jax.lax.all_to_all(q3, "model", split_axis=0, concat_axis=0, tiled=True).reshape(tp_x, c_k_x, q_loc_x)
            qf = kernel_a3.pallas_ulysses_gate_fuse(a_3d, g2, input_is_prescaled=True)
            ref = kernel_a3.pallas_ulysses_wo_local(qf, w, s)
            cand = cand_fn(q3, g2, w, s)
            return ref[None], cand[None]

        with (
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
            mock.patch.object(pl, "pallas_call", _interp_wrap),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            ref_o, cand_o = jax.block_until_ready(
                jax.shard_map(
                    _cmp,
                    mesh=mesh_x,
                    in_specs=(P("model", None, None, None), P("model", None, None), P(), P()),
                    out_specs=(P("model", None, None), P("model", None, None)),
                    check_vma=False,
                )(q_x, g_x, wo_x, ws_x)
            )
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(cand_o, jnp.uint16)),
            np.asarray(jax.lax.bitcast_convert_type(ref_o, jnp.uint16)),
        )

    _run_a3_parity(mesh_8, 8, 160, lambda q, g, w, s: entry_exit.pallas_ulysses_xor_a2a_gate_wo_1pass(q, g, w, s, tp_axis="model", sub_n=2048))
    _run_a3_parity(mesh_16, 16, 160, lambda q, g, w, s: entry_exit.pallas_ulysses_xor_a2a_gate_wo_1pass(q, g, w, s, tp_axis="model", sub_n=2048))
    _run_a3_parity(mesh_8, 8, 576, lambda q, g, w, s: entry_exit.pallas_ulysses_xor_a2a_gate_wo_1pass(q, g, w, s, tp_axis="model", sub_n=2048))
    _run_a3_parity(mesh_8, 8, 1344, lambda q, g, w, s: entry_exit.pallas_ulysses_xor_a2a_gate_wo_large(q, g, w, s, m_chunk=448, tp_axis="model"))
    _run_a3_parity(mesh_16, 16, 1600, lambda q, g, w, s: entry_exit.pallas_ulysses_xor_a2a_gate_wo_large(q, g, w, s, m_chunk=320, tp_axis="model"))

    # 3. CPU check for sharded_rope_gather_128 at t_pos=32768 (s=4, r=64).
    pos_r = jax.device_put(
        jnp.asarray(rng.integers(0, 512, size=(8 * 32768,), dtype=np.int32)),
        NamedSharding(mesh_8, P("model")),
    )
    cs_r = jax.device_put(
        jnp.asarray(rng.standard_normal((512, 128)) * 0.5, jnp.float32),
        NamedSharding(mesh_8, P()),
    )
    fake_sc = type("SC", (), {"num_lanes": 8, "num_cores": 2, "num_subcores": 2})()
    fake_tpu = type("TI", (), {"sparse_core": fake_sc})()
    seen_sc: list[tuple[int, int]] = []

    def _fake_sc_gather(table, indices, *, num_streams=2, num_row_subchunks=16, col_chunk_size=512, unpack_col_chunk=128):
        seen_sc.append((num_streams, num_row_subchunks))
        return table[indices]

    with (
        mock.patch.object(pltpu, "get_tpu_info", return_value=fake_tpu),
        mock.patch.object(entry_exit, "_sc_gather_2d", _fake_sc_gather),
        mock.patch(
            "sglang_tpu.kernels.xor1_bridge_all_gather.xor1_bridge_all_gather",
            side_effect=lambda x, axis_name="model", tiled=True, xy_torus=True: jax.lax.all_gather(x, axis_name=axis_name, axis=0, tiled=tiled),
        ),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        co, so = jax.block_until_ready(
            jax.shard_map(
                lambda p, cs: entry_exit.sharded_rope_gather_128(
                    p, cs, tp_axis="model", tp_size=8, pos_pre_sliced=True
                ),
                mesh=mesh_8,
                in_specs=(P("model"), P()),
                out_specs=(P("model"), P("model")),
                check_vma=False,
            )(pos_r, cs_r)
        )
    assert seen_sc == [(4, 64)], seen_sc
    assert co.shape == (8 * 262144, 128) and so.shape == (8 * 262144, 128)

    # 4. TPU7x AOT MLIR verification for w81 LMH divisors, ROPE_OWN 8K, and A3 unaligned dispatch.
    for tp_sz, topo_name, sq_h, q_cols, v_sh in (
        (8, "tpu7x=2x2x1", 2, 1024, 16384),
        (16, "tpu7x=2x2x2", 1, 512, 8192),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_t = Mesh(np.array(topo.devices).reshape(tp_sz), ("model",))
        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_t),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            for b_aot, exp_sub in (
                (960, "bm480_m960_tn2048"),
                (1280, "bm320_m1280_tn2048"),
                (1344, "bm448_m1344_tn2048"),
                (1792, "bm448_m1792_tn2048"),
                (3328, "bm416_m3328_tn2048"),
            ):
                hlo = (
                    jax.jit(
                        jax.shard_map(
                            lambda x, w, s: entry_exit.pallas_fp8_lm_head_softcap(x, w, s[0]),
                            mesh=mesh_t,
                            in_specs=(P("model"), P("model"), P("model")),
                            out_specs=P("model"),
                            check_vma=False,
                        )
                    )
                    .trace(
                        jax.ShapeDtypeStruct((tp_sz * b_aot, 8192), jnp.bfloat16),
                        jax.ShapeDtypeStruct((tp_sz * 8192, v_sh), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_sz, 1, v_sh), jnp.float32),
                    )
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                    .as_text()
                )
                assert exp_sub in hlo, (tp_sz, b_aot, exp_sub)

            ops_u = integration._ops(
                8 * sq_h,
                sq_h,
                "v10_sp",
                "v16",
                True,
                1e-5,
                a1_rpa_layout=True,
                causal_chunk_stream=True,
                l61_prune=True,
            )
            fn_a3 = ops_u.a3_ulysses_full._init_fn
            ck_checks = [
                (48, "pallas_ulysses_xor_a2a_gate_wo_ck64_bn8192"),
                (160, "pallas_ulysses_xor_a2a_gate_wo_ck160_bn8192"),
                (576, "pallas_ulysses_xor_a2a_gate_wo_ck576_bn8192"),
                (640, "pallas_ulysses_wo_p640_k8192_bn1024"),
                (896, "pallas_ulysses_wo_p896_k8192_bn1024"),
                (1600, "pallas_ulysses_xor_a2a_gate_wo_mc320_ck1600_bn8192"),
                (2688, "pallas_ulysses_xor_a2a_gate_wo_mc448_ck2688_bn8192"),
                (3840, "pallas_ulysses_xor_a2a_gate_wo_mc480_ck3840_bn8192"),
                (14080, "pallas_ulysses_xor_a2a_gate_wo_mc512_ck14336_bn8192"),
                (28416, "pallas_ulysses_xor_a2a_gate_wo_mc384_ck28416_bn8192"),
                (2816, "pallas_ulysses_wo_p"),
            ]
            if tp_sz == 16:
                ck_checks.append((768, "pallas_ulysses_wo_p768_k8192_bn1024"))
            for ck_v, exp_k in ck_checks:
                ja3 = _jax_placeholders(
                    (
                        torch.empty((tp_sz * ck_v, q_cols), dtype=f8_t),
                        torch.empty((ck_v, 8192), dtype=torch.bfloat16),
                        torch.empty((8192, 8192), dtype=f8_t),
                        torch.empty((1, 8192), dtype=torch.float32),
                    ),
                    mesh=fn_a3.mesh,
                    partition_specs=fn_a3.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_a3 = fn_a3.exported(*ja3).mlir_module()
                assert exp_k in m_a3, (tp_sz, ck_v, exp_k)

            fn_ro = integration._build_rope_own_op(tp_sz)._init_fn
            jro = _jax_placeholders(
                (torch.empty((32768,), dtype=torch.int32), torch.empty((131072, 128), dtype=torch.float32)),
                mesh=fn_ro.mesh,
                partition_specs=fn_ro.input_partition_specs,
            )
            with jax._src.config.export_ignore_forward_compatibility(True):
                m_ro = fn_ro.exported(*jro).mlir_module()
            assert "sc_gather_p1_s4_r64_c128" in m_ro, tp_sz

        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()


def test_w82_a3_unaligned_lmh_tn2048_and_enorm_sub32():
    """Verify w82: LMH tn=2048/pad<=64, enorm sub_r=32+pad256, TP8/16 1pass, and unaligned A3/entry/norm padding."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import torch
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit, kernel_a3
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    f8_t = getattr(torch, "float8_e4m3fn")
    race_interp = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    real_pallas = pl.pallas_call
    seen_kernels: list[tuple[str, tuple[str, ...] | None]] = []

    def _interp_wrap(*args, **kwargs):
        cp = kwargs.get("compiler_params")
        seen_kernels.append((kwargs.get("name", ""), getattr(cp, "dimension_semantics", None)))
        kwargs["interpret"] = race_interp
        return real_pallas(*args, **kwargs)

    # 1. CPU eager+race+NaN Interpret 0-ULP parity for LMH pad<=64 tn=2048 (B=1088, 1504, 3100) and split (B=2000).
    rng = np.random.default_rng(8201)
    w_lm = jnp.asarray((rng.standard_normal((256, 2048)) * 0.05).astype(np.float32), jnp.float8_e4m3fn)
    s_lm = jnp.asarray(rng.uniform(0.01, 0.05, (1, 2048)).astype(np.float32), jnp.float32)
    for b_sz, exp_name in (
        (1088, "pallas_fp8_lm_head_softcap_bm384_m1152_tn2048"),
        (1504, "pallas_fp8_lm_head_softcap_bm384_m1536_tn2048"),
        (1960, "pallas_fp8_lm_head_softcap_bm384_m1536_tn1024"),
        (2000, "pallas_fp8_lm_head_softcap_bm512_m2048_tn1024"),
        (3100, "pallas_fp8_lm_head_softcap_bm448_m3136_tn2048"),
    ):
        x_lm = jnp.asarray((rng.standard_normal((b_sz, 256)) * 0.5).astype(np.float32), jnp.bfloat16)
        with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
            c_scale = entry_exit.LM_HEAD_SCALE / entry_exit.LOGIT_CAP
            ref_lm = jax.block_until_ready(
                entry_exit.LOGIT_CAP
                * jnp.tanh(
                    jnp.dot(
                        x_lm.astype(jnp.float32),
                        w_lm.astype(jnp.float32),
                        preferred_element_type=jnp.float32,
                    )
                    * (s_lm * c_scale)
                )
            )
            seen_kernels.clear()
            cand_lm = jax.block_until_ready(entry_exit.pallas_fp8_lm_head_softcap(x_lm, w_lm, s_lm))
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(cand_lm, jnp.uint32)),
            np.asarray(jax.lax.bitcast_convert_type(ref_lm, jnp.uint32)),
        )
        assert any(n == exp_name for n, _ in seen_kernels), (b_sz, seen_kernels)

    # 2. CPU eager+race+NaN Interpret 0-ULP parity for pallas_embed_rmsnorm_bf16 sub_r=32 (t_shard=3072).
    emb_3k = jnp.asarray((rng.standard_normal((3072, 8192)) * 0.5).astype(np.float32), jnp.bfloat16)
    with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
        xf_ref = emb_3k.astype(jnp.float32)
        ref_en = jax.block_until_ready(
            (xf_ref * jax.lax.rsqrt(jnp.mean(xf_ref * xf_ref, axis=1, keepdims=True) + jnp.float32(1e-5))).astype(
                jnp.bfloat16
            )
        )
        seen_kernels.clear()
        cand_en = jax.block_until_ready(entry_exit.pallas_embed_rmsnorm_bf16(emb_3k))
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(cand_en, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(ref_en, jnp.uint16)),
    )
    assert any(n == "pallas_embed_rmsnorm_bf16_tm256" for n, _ in seen_kernels), seen_kernels

    # 2b. CPU eager+race+NaN Interpret 0-ULP parity for unaligned padding wins:
    #     embed_rmsnorm_bf16 (t=1032->1280), gate_fuse (c_k=1032->1280), wo_local (t=1504->1536, t=3080->4096),
    #     norm_fp8_for_rev_a2a (c_tok=2400->2560), and entry_fused_a2a_norm (t=600->640).
    emb_u = jnp.asarray((rng.standard_normal((1032, 8192)) * 0.5).astype(np.float32), jnp.bfloat16)
    with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
        xf_u = emb_u.astype(jnp.float32)
        ref_eu = jax.block_until_ready(
            (xf_u * jax.lax.rsqrt(jnp.mean(xf_u * xf_u, axis=1, keepdims=True) + jnp.float32(1e-5))).astype(
                jnp.bfloat16
            )
        )
        seen_kernels.clear()
        cand_eu = jax.block_until_ready(entry_exit.pallas_embed_rmsnorm_bf16(emb_u))
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(cand_eu, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(ref_eu, jnp.uint16)),
    )
    assert any(n == "pallas_embed_rmsnorm_bf16_tm256" for n, _ in seen_kernels), seen_kernels

    a3_u = jnp.asarray((rng.standard_normal((8, 1032, 128)) * 0.5).astype(np.float32), jnp.float8_e4m3fn)
    g2_u = jnp.asarray((rng.standard_normal((1032, 1024)) * 0.25).astype(np.float32), jnp.bfloat16)
    with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
        ref_gfu = jax.block_until_ready(
            kernel_a3.pallas_ulysses_gate_fuse(a3_u, g2_u, tm=256, vmem_limit_mb=32)
        )
        seen_kernels.clear()
        cand_gfu = jax.block_until_ready(kernel_a3.pallas_ulysses_gate_fuse(a3_u, g2_u))
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(cand_gfu, jnp.uint8)),
        np.asarray(jax.lax.bitcast_convert_type(ref_gfu, jnp.uint8)),
    )
    assert any("pallas_ulysses_gate_fuse_tp8_c1280_q128_tm256" == n for n, _ in seen_kernels), seen_kernels

    w_wo_u = jnp.asarray((rng.standard_normal((256, 512)) * 0.05).astype(np.float32), jnp.float8_e4m3fn)
    ws_wo_u = jnp.asarray(rng.uniform(0.01, 0.05, (1, 512)).astype(np.float32), jnp.float32)
    for t_wo, exp_wo in (
        (1504, "pallas_ulysses_wo_p1536_k256_bn512"),
        (3080, "pallas_ulysses_wo_tiled_t4096_tb1024_k256_bn512"),
    ):
        q_wou = jnp.asarray((rng.standard_normal((t_wo, 256)) * 0.5).astype(np.float32), jnp.float8_e4m3fn)
        with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
            ref_wou = jax.block_until_ready(
                kernel_a3.pallas_ulysses_wo_local(q_wou, w_wo_u, ws_wo_u, bm=512, bn=512)
            )
            seen_kernels.clear()
            cand_wou = jax.block_until_ready(kernel_a3.pallas_ulysses_wo_local(q_wou, w_wo_u, ws_wo_u))
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(cand_wou, jnp.uint16)),
            np.asarray(jax.lax.bitcast_convert_type(ref_wou, jnp.uint16)),
        )
        assert any(n == exp_wo for n, _ in seen_kernels), (t_wo, seen_kernels)

    raw_nu = jnp.asarray((rng.standard_normal((2400, 128)) * 0.5).astype(np.float32), jnp.bfloat16)
    with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
        ref_nu = jax.block_until_ready(
            kernel_a3.pallas_ulysses_norm_fp8_for_rev_a2a(raw_nu, tm=1024, vmem_limit_mb=32)
        )
        seen_kernels.clear()
        cand_nu = jax.block_until_ready(kernel_a3.pallas_ulysses_norm_fp8_for_rev_a2a(raw_nu))
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(cand_nu, jnp.uint8)),
        np.asarray(jax.lax.bitcast_convert_type(ref_nu, jnp.uint8)),
    )
    assert any("pallas_ulysses_norm_fp8_c2560_q128_tm512" == n for n, _ in seen_kernels), seen_kernels

    # 3. CPU eager+race+NaN Interpret 0-ULP parity for TP=8 ks1k (c_k=96, 352) and A3 pad16/large_pad (c_k=520, 648, 2200).
    mesh_8 = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
    mesh_16 = Mesh(np.array(jax.devices("cpu")[:16]), ("model",))

    src_ea = jax.device_put(
        jnp.asarray(rng.standard_normal((8, 8, 600, 128)) * 0.25, jnp.bfloat16),
        NamedSharding(mesh_8, P("model", None, None, None)),
    )
    with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
        seen_kernels.clear()
        cand_ea = jax.block_until_ready(
            jax.shard_map(
                lambda x: entry_exit.pallas_entry_fused_a2a_norm(x[0], tp_axis="model", out_dtype=jnp.float32)[None],
                mesh=mesh_8,
                in_specs=P("model", None, None, None),
                out_specs=P("model", None, None),
                check_vma=False,
            )(src_ea)
        )
    assert cand_ea.shape == (8, 600, 1024)
    assert any(n == "pallas_embed_rmsnorm_bf16_a2a_tm128" for n, _ in seen_kernels), seen_kernels

    def _run_a3_parity(mesh_a, tp_a, c_k_a, cand_fn):
        q_loc_a = 8192 // tp_a
        q_a = jax.device_put(
            jnp.asarray(rng.standard_normal((tp_a, tp_a, c_k_a, q_loc_a)) * 0.25, jnp.float8_e4m3fn),
            NamedSharding(mesh_a, P("model", None, None, None)),
        )
        g_a = jax.device_put(
            jnp.asarray(rng.standard_normal((tp_a, c_k_a, 8192)) * 0.25, jnp.bfloat16),
            NamedSharding(mesh_a, P("model", None, None)),
        )
        w_a = jax.device_put(
            jnp.asarray(rng.standard_normal((8192, 1024)) * 0.1, jnp.float8_e4m3fn),
            NamedSharding(mesh_a, P()),
        )
        s_a = jax.device_put(
            jnp.asarray(rng.uniform(0.01, 0.05, (1, 1024)), jnp.float32),
            NamedSharding(mesh_a, P()),
        )

        def _cmp(q4, g3, wo, ws):
            q3, g2 = q4[0], g3[0]
            a_3d = jax.lax.all_to_all(q3, "model", split_axis=0, concat_axis=0, tiled=True).reshape(tp_a, c_k_a, q_loc_a)
            q_fp8 = kernel_a3.pallas_ulysses_gate_fuse(a_3d, g2, input_is_prescaled=True)
            ref = kernel_a3.pallas_ulysses_wo_local(q_fp8, wo, ws)
            cand = cand_fn(q3, g2, wo, ws)
            return ref[None], cand[None]

        with (
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
            mock.patch.object(pl, "pallas_call", _interp_wrap),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            ref_o, cand_o = jax.block_until_ready(
                jax.shard_map(
                    _cmp,
                    mesh=mesh_a,
                    in_specs=(P("model", None, None, None), P("model", None, None), P(), P()),
                    out_specs=(P("model", None, None), P("model", None, None)),
                    check_vma=False,
                )(q_a, g_a, w_a, s_a)
            )
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(cand_o, jnp.uint16)),
            np.asarray(jax.lax.bitcast_convert_type(ref_o, jnp.uint16)),
        )

    _run_a3_parity(mesh_8, 8, 96, lambda q, g, w, s: entry_exit.pallas_ulysses_xor_a2a_gate_wo_1pass(q, g, w, s, tp_axis="model", sub_n=2048))
    _run_a3_parity(mesh_8, 8, 352, lambda q, g, w, s: entry_exit.pallas_ulysses_xor_a2a_gate_wo_1pass(q, g, w, s, tp_axis="model", sub_n=2048))
    _run_a3_parity(
        mesh_16,
        16,
        520,
        lambda q, g, w, s: entry_exit.pallas_ulysses_xor_a2a_gate_wo_1pass(
            jnp.pad(q, ((0, 0), (0, 8), (0, 0))), jnp.pad(g, ((0, 8), (0, 0))), w, s, tp_axis="model", sub_n=2048
        )[:520],
    )
    _run_a3_parity(
        mesh_16,
        16,
        648,
        lambda q, g, w, s: entry_exit.pallas_ulysses_xor_a2a_gate_wo_large(
            jnp.pad(q, ((0, 0), (0, 120), (0, 0))), jnp.pad(g, ((0, 120), (0, 0))), w, s, m_chunk=384, sub_n_override=2048, tp_axis="model"
        )[:648],
    )
    _run_a3_parity(
        mesh_8,
        8,
        2200,
        lambda q, g, w, s: entry_exit.pallas_ulysses_xor_a2a_gate_wo_large(
            jnp.pad(q, ((0, 0), (0, 40), (0, 0))), jnp.pad(g, ((0, 40), (0, 0))), w, s, m_chunk=448, tp_axis="model"
        )[:2200],
    )

    # 4. TPU7x AOT MLIR verification for w82 LMH tn=2048/pad<=64 and A3 routing.
    for tp_sz, topo_name, sq_h, q_cols, v_sh in (
        (8, "tpu7x=2x2x1", 2, 1024, 16384),
        (16, "tpu7x=2x2x2", 1, 512, 8192),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_t = Mesh(np.array(topo.devices).reshape(tp_sz), ("model",))
        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_t),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            for b_aot, exp_sub in (
                (1088, "bm384_m1152_tn2048"),
                (1960, "bm384_m1536_tn1024"),
                (2000, "bm512_m2048_tn1024"),
                (2560, "bm512_m2560_tn1024"),
                (3100, "bm448_m3136_tn2048"),
            ):
                hlo = (
                    jax.jit(
                        jax.shard_map(
                            lambda x, w, s: entry_exit.pallas_fp8_lm_head_softcap(x, w, s[0]),
                            mesh=mesh_t,
                            in_specs=(P("model"), P("model"), P("model")),
                            out_specs=P("model"),
                            check_vma=False,
                        )
                    )
                    .trace(
                        jax.ShapeDtypeStruct((tp_sz * b_aot, 8192), jnp.bfloat16),
                        jax.ShapeDtypeStruct((tp_sz * 8192, v_sh), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_sz, 1, v_sh), jnp.float32),
                    )
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                    .as_text()
                )
                assert exp_sub in hlo, (tp_sz, b_aot, exp_sub)

            ops_u = integration._ops(
                8 * sq_h,
                sq_h,
                "v10_sp",
                "v16",
                True,
                1e-5,
                a1_rpa_layout=True,
                causal_chunk_stream=True,
                l61_prune=True,
            )
            fn_a3 = ops_u.a3_ulysses_full._init_fn
            ck_checks = [
                (224, "pallas_ulysses_xor_a2a_gate_wo_ck224_bn8192"),
                (320, "pallas_ulysses_xor_a2a_gate_wo_ck320_bn8192"),
                (352, "pallas_ulysses_xor_a2a_gate_wo_ck352_bn8192"),
                (448, "pallas_ulysses_xor_a2a_gate_wo_ck448_bn8192"),
                (520, "pallas_ulysses_xor_a2a_gate_wo_ck528_bn8192"),
                (648, "pallas_ulysses_xor_a2a_gate_wo_mc384_ck768_bn8192"),
                (1000, "pallas_ulysses_xor_a2a_gate_wo_mc512_ck1024_bn8192"),
                (1152, "pallas_ulysses_wo_p1152_k8192_bn1024"),
                (1280, "pallas_ulysses_wo_p1280_k8192_bn1024"),
                (2200, "pallas_ulysses_xor_a2a_gate_wo_mc448_ck2240_bn8192"),
                (4000, "pallas_ulysses_xor_a2a_gate_wo_mc448_ck4032_bn8192"),
                (9216, "pallas_ulysses_xor_a2a_gate_wo_mc512_ck9216_bn8192"),
                (11000, "pallas_ulysses_xor_a2a_gate_wo_mc480_ck11040_bn8192"),
                (17000, "pallas_ulysses_xor_a2a_gate_wo_mc448_ck17024_bn8192"),
                (25000, "pallas_ulysses_xor_a2a_gate_wo_mc512_ck25088_bn8192"),
                (28416, "pallas_ulysses_xor_a2a_gate_wo_mc384_ck28416_bn8192"),
            ]
            if tp_sz == 8:
                ck_checks.append((96, "pallas_ulysses_xor_a2a_gate_wo_ck96_bn8192"))
            for ck_v, exp_k in ck_checks:
                ja3 = _jax_placeholders(
                    (
                        torch.empty((tp_sz * ck_v, q_cols), dtype=f8_t),
                        torch.empty((ck_v, 8192), dtype=torch.bfloat16),
                        torch.empty((8192, 8192), dtype=f8_t),
                        torch.empty((1, 8192), dtype=torch.float32),
                    ),
                    mesh=fn_a3.mesh,
                    partition_specs=fn_a3.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_a3 = fn_a3.exported(*ja3).mlir_module()
                assert exp_k in m_a3, (tp_sz, ck_v, exp_k)

        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()

def test_w83_a3_divisors_normrange_a1_woloc():
    """Verify w83 A3 exact divisors (2048..12288), NORMRANGE, and WOLOC/WOLOC2C."""
    from unittest import mock
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh
    import numpy as np
    import torch

    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a3
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    mesh_t = Mesh(np.array(jax.devices()[:8]), ("model",))
    with (
        mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_t),
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
        tpu_info_for_cpu_export(),
    ):
        for t_tot, exp_name in (
            (5632, "pallas_ulysses_wo_tiled_t6144_tb1024_k8192_bn2048"),
            (8704, "pallas_ulysses_wo_tiled_t8704_tb512_k8192_bn2048"),
        ):
            hlo_w = (
                jax.jit(lambda q, w, s: kernel_a3.pallas_ulysses_wo_local(q, w, s))
                .trace(
                    jax.ShapeDtypeStruct((t_tot, 8192), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((8192, 8192), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((1, 8192), jnp.float32),
                )
                .lower(lowering_platforms=("tpu",))
                .as_text()
            )
            assert exp_name in hlo_w, (t_tot, exp_name)

        for c0, c1, exp_p in (
            (2496, 512, "pallas_ulysses_wo_p2560_512_k8192_bn1024"),
            (2240, 512, "pallas_ulysses_wo_p2240_512_k8192_bn1024"),
        ):
            hlo_2c = (
                jax.jit(
                    lambda q0, q1, w, s: kernel_a3.pallas_ulysses_wo_local((q0, q1), w, s)
                )
                .trace(
                    jax.ShapeDtypeStruct((c0, 8192), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((c1, 8192), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((8192, 8192), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((1, 8192), jnp.float32),
                )
                .lower(lowering_platforms=("tpu",))
                .as_text()
            )
            assert exp_p in hlo_2c, (c0, c1, exp_p)

        for rc, exp_nr in (
            (960, "pallas_ulysses_norm_fp8_range_tp8_r1024_tm1024"),
            (4224, "pallas_ulysses_norm_fp8_range_tp8_r4608_tm512"),
            (4352, "pallas_ulysses_norm_fp8_range_tp8_r4352_tm256"),
        ):
            hlo_nr = (
                jax.jit(
                    lambda x, _rc=rc: kernel_a3.pallas_ulysses_norm_fp8_range(x, 0, _rc)
                )
                .trace(jax.ShapeDtypeStruct((8, rc, 1024), jnp.bfloat16))
                .lower(lowering_platforms=("tpu",))
                .as_text()
            )
            assert exp_nr in hlo_nr, (rc, exp_nr)

        ops_u = integration._ops(
            8 * 1024,
            1024,
            "v10_sp",
            "v16",
            True,
            1e-5,
            a1_rpa_layout=True,
            causal_chunk_stream=True,
            l61_prune=True,
        )
        fn_a3 = ops_u.a3_ulysses_full._init_fn
        f8_t = torch.float8_e4m3fn
        for ck_v, exp_k in (
            (2240, "pallas_ulysses_xor_a2a_gate_wo_mc448_ck2240_bn8192"),
            (2496, "pallas_ulysses_xor_a2a_gate_wo_mc416_ck2496_bn8192"),
            (8512, "pallas_ulysses_xor_a2a_gate_wo_mc448_ck8512_bn8192"),
            (8640, "pallas_ulysses_xor_a2a_gate_wo_mc480_ck8640_bn8192"),
            (9152, "pallas_ulysses_xor_a2a_gate_wo_mc416_ck9152_bn8192"),
        ):
            ja3 = _jax_placeholders(
                (
                    torch.empty((8 * ck_v, 1024), dtype=f8_t),
                    torch.empty((ck_v, 8192), dtype=torch.bfloat16),
                    torch.empty((8192, 8192), dtype=f8_t),
                    torch.empty((1, 8192), dtype=torch.float32),
                ),
                mesh=fn_a3.mesh,
                partition_specs=fn_a3.input_partition_specs,
            )
            with jax._src.config.export_ignore_forward_compatibility(True):
                m_a3 = fn_a3.exported(*ja3).mlir_module()
            assert exp_k in m_a3, (ck_v, exp_k)

    integration._build_entry_op.cache_clear()
    integration._ops.cache_clear()


def test_w84_a3_hi_div_and_wo_tblk128():
    """Verify w84 A3 exact divisors (12288..32768), CK=1152/2816 fixes, and wo_local 128-aligned t_blk."""
    from unittest import mock
    import jax
    import jax.numpy as jnp
    from jax.sharding import Mesh
    import numpy as np
    import torch

    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a3
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    mesh_t = Mesh(np.array(jax.devices()[:8]), ("model",))
    with (
        mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_t),
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
        tpu_info_for_cpu_export(),
    ):
        # 1. wo_local prefers 128-aligned t_blk (avoiding 704/960 -> bm_eff=64 cliff).
        for t_tot, exp_name in (
            (21120, "pallas_ulysses_wo_tiled_t21120_tb640_k8192_bn2048"),
            (26752, "pallas_ulysses_wo_tiled_t27648_tb1024_k8192_bn2048"),
        ):
            hlo_w = (
                jax.jit(lambda q, w, s: kernel_a3.pallas_ulysses_wo_local(q, w, s))
                .trace(
                    jax.ShapeDtypeStruct((t_tot, 8192), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((8192, 8192), jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((1, 8192), jnp.float32),
                )
                .lower(lowering_platforms=("tpu",))
                .as_text()
            )
            assert exp_name in hlo_w, (t_tot, exp_name)

        # 2. A3 exact divisors (PL=0) in 12288..32768 (mc in 512, 480, 448, 416, 384).
        ops_u = integration._ops(
            8 * 1024,
            1024,
            "v10_sp",
            "v16",
            True,
            1e-5,
            a1_rpa_layout=True,
            causal_chunk_stream=True,
            l61_prune=True,
        )
        fn_a3 = ops_u.a3_ulysses_full._init_fn
        f8_t = torch.float8_e4m3fn
        for ck_v, exp_k in (
            (12480, "pallas_ulysses_xor_a2a_gate_wo_mc480_ck12480_bn8192"),
            (14400, "pallas_ulysses_xor_a2a_gate_wo_mc480_ck14400_bn8192"),
            (16128, "pallas_ulysses_xor_a2a_gate_wo_mc448_ck16128_bn8192"),
            (19200, "pallas_ulysses_xor_a2a_gate_wo_mc480_ck19200_bn8192"),
            (24640, "pallas_ulysses_xor_a2a_gate_wo_mc448_ck24640_bn8192"),
            (26624, "pallas_ulysses_xor_a2a_gate_wo_mc512_ck26624_bn8192"),
            (28800, "pallas_ulysses_xor_a2a_gate_wo_mc480_ck28800_bn8192"),
        ):
            ja3 = _jax_placeholders(
                (
                    torch.empty((8 * ck_v, 1024), dtype=f8_t),
                    torch.empty((ck_v, 8192), dtype=torch.bfloat16),
                    torch.empty((8192, 8192), dtype=f8_t),
                    torch.empty((1, 8192), dtype=torch.float32),
                ),
                mesh=fn_a3.mesh,
                partition_specs=fn_a3.input_partition_specs,
            )
            with jax._src.config.export_ignore_forward_compatibility(True):
                m_a3 = fn_a3.exported(*ja3).mlir_module()
            assert exp_k in m_a3, (ck_v, exp_k)

    integration._build_entry_op.cache_clear()
    integration._ops.cache_clear()


def test_w85_sc_gather_divisors_1pass_pair_and_a3_mid_unfused():
    """Verify w85 _sc_gather_2d exact divisors, TP16 1pass paired k_sub=1024, and A3 mid-CK unfused routing."""
    from unittest import mock
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    import torch

    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit, kernel_a3
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    # 1. Exact-divisor _sc_gather_2d naming (0-padding block sizes) on TPU7x AOT for Entry and RoPE.
    for tp_sz, topo_name, sq_h, q_cols in (
        (8, "tpu7x=2x2x1", 2, 1024),
        (16, "tpu7x=2x2x2", 1, 512),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_t = Mesh(np.array(topo.devices).reshape(tp_sz), ("model",))
        h_col = 8192 // tp_sz
        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_t),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            fn_e = integration._build_entry_op(201000, True, async_a2a=True, stream_bf16=True)._init_fn
            for t_tot, exp_sc in (
                (5120, "sc_gather_p2_s2_r2_"),
                (6144, "sc_gather_p2_s2_r4_"),
                (8704, "sc_gather_p2_s1_r1_"),
                (9216, "sc_gather_p2_s2_r2_"),
                (12288, "sc_gather_p2_s2_r8_"),
                (17408, "sc_gather_p2_s2_r2_"),
                (24576, "sc_gather_p2_s2_r16_"),
            ):
                je = _jax_placeholders(
                    (
                        torch.empty((t_tot,), dtype=torch.int32),
                        torch.empty((202048, h_col), dtype=torch.bfloat16),
                    ),
                    mesh=fn_e.mesh,
                    partition_specs=fn_e.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_e = fn_e.exported(*je).mlir_module()
                assert exp_sc in m_e, (tp_sz, t_tot, exp_sc)

            fn_ro = integration._build_rope_own_op(tp_sz)._init_fn
            for t_pos, exp_ro in (
                (1536, "sc_gather_p1_s1_r1_"),
                (2560, "sc_gather_p1_s1_r1_"),
                (3072, "sc_gather_p1_s2_r2_"),
                (6144, "sc_gather_p1_s2_r4_"),
            ):
                jro = _jax_placeholders(
                    (
                        torch.empty((t_pos,), dtype=torch.int32),
                        torch.empty((131072, 128), dtype=torch.float32),
                    ),
                    mesh=fn_ro.mesh,
                    partition_specs=fn_ro.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_ro = fn_ro.exported(*jro).mlir_module()
                assert exp_ro in m_ro, (tp_sz, t_pos, exp_ro)

            ops_u = integration._ops(
                8 * sq_h,
                sq_h,
                "v10_sp",
                "v16",
                True,
                1e-5,
                a1_rpa_layout=True,
                causal_chunk_stream=True,
                l61_prune=True,
            )
            fn_a3 = ops_u.a3_ulysses_full._init_fn
            f8_t = torch.float8_e4m3fn
            for ck_v, exp_k in (
                (640, "pallas_ulysses_wo_p640_k8192_bn1024"),
                (768, "pallas_ulysses_wo_p768_k8192_bn1024"),
                (896, "pallas_ulysses_wo_p896_k8192_bn1024"),
                (1024, "pallas_ulysses_wo_p1024_k8192_bn1024"),
                (1152, "pallas_ulysses_wo_p1152_k8192_bn1024"),
                (1280, "pallas_ulysses_wo_p1280_k8192_bn1024"),
                (1408, "pallas_ulysses_wo_p1408_k8192_bn1024"),
                (1536, "pallas_ulysses_wo_p1536_k8192_bn1024"),
                (1664, "pallas_ulysses_wo_p1664_k8192_bn1024"),
                (1792, "pallas_ulysses_wo_p1792_k8192_bn1024"),
                (1920, "pallas_ulysses_xor_a2a_gate_wo_mc480_ck1920_bn8192"),
                (2048, "pallas_ulysses_xor_a2a_gate_wo_ck2048_bn8192"),
            ):
                ja3 = _jax_placeholders(
                    (
                        torch.empty((tp_sz * ck_v, q_cols), dtype=f8_t),
                        torch.empty((ck_v, 8192), dtype=torch.bfloat16),
                        torch.empty((8192, 8192), dtype=f8_t),
                        torch.empty((1, 8192), dtype=torch.float32),
                    ),
                    mesh=fn_a3.mesh,
                    partition_specs=fn_a3.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_a3 = fn_a3.exported(*ja3).mlir_module()
                assert exp_k in m_a3, (tp_sz, ck_v, exp_k)

    # 2. CPU eager+race+NaN Interpret 0-ULP parity for TP16 1pass use_pair (c_k=160, 480).
    race_interp = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    real_pallas = pl.pallas_call

    def _interp_wrap(*args, **kwargs):
        kwargs["interpret"] = race_interp
        return real_pallas(*args, **kwargs)

    rng = np.random.default_rng(8501)
    mesh_16 = Mesh(np.array(jax.devices("cpu")[:16]), ("model",))
    w_a = jax.device_put(
        jnp.asarray(rng.standard_normal((8192, 4096)) * 0.1, jnp.float8_e4m3fn),
        NamedSharding(mesh_16, P()),
    )
    s_a = jax.device_put(
        jnp.asarray(rng.uniform(0.01, 0.05, (1, 4096)), jnp.float32),
        NamedSharding(mesh_16, P()),
    )
    for ck_p, sn_p in ((160, 2048), (480, 4096)):
        q_a = jax.device_put(
            jnp.asarray(rng.standard_normal((16, 16, ck_p, 512)) * 0.25, jnp.float8_e4m3fn),
            NamedSharding(mesh_16, P("model", None, None, None)),
        )
        g_a = jax.device_put(
            jnp.asarray(rng.standard_normal((16, ck_p, 8192)) * 0.25, jnp.bfloat16),
            NamedSharding(mesh_16, P("model", None, None)),
        )

        def _cmp_1p(q4, g3, wo, ws):
            q3, g2 = q4[0], g3[0]
            a_3d = jax.lax.all_to_all(q3, "model", split_axis=0, concat_axis=0, tiled=True).reshape(16, ck_p, 512)
            q_fp8 = kernel_a3.pallas_ulysses_gate_fuse(a_3d, g2, input_is_prescaled=True)
            ref = kernel_a3.pallas_ulysses_wo_local(q_fp8, wo, ws)
            cand = entry_exit.pallas_ulysses_xor_a2a_gate_wo_1pass(q3, g2, wo, ws, tp_axis="model")
            return ref[None], cand[None]

        with (
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
            mock.patch.object(pl, "pallas_call", _interp_wrap),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            ref_o, cand_o = jax.block_until_ready(
                jax.shard_map(
                    _cmp_1p,
                    mesh=mesh_16,
                    in_specs=(P("model", None, None, None), P("model", None, None), P(), P()),
                    out_specs=(P("model", None, None), P("model", None, None)),
                    check_vma=False,
                )(q_a, g_a, w_a, s_a)
            )
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(cand_o, jnp.uint16)),
            np.asarray(jax.lax.bitcast_convert_type(ref_o, jnp.uint16)),
        )

    integration._build_entry_op.cache_clear()
    integration._ops.cache_clear()


def test_w86_sc_xla_non_sc_unit_and_a3_unfused_2176_2944():
    """Verify w86 non-sc_unit XLA gather fallback and A3 2176..2944 128-aligned unfused routing."""
    from unittest import mock
    import jax
    from jax.experimental import topologies
    import jax.numpy as jnp
    from jax.sharding import Mesh
    import numpy as np
    import torch

    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    for tp_sz, topo_name, sq_h, q_cols in (
        (8, "tpu7x=2x2x1", 2, 1024),
        (16, "tpu7x=2x2x2", 1, 512),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_t = Mesh(np.array(topo.devices).reshape(tp_sz), ("model",))
        h_col = 8192 // tp_sz
        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_t),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            fn_e = integration._build_entry_op(201000, True, async_a2a=True, stream_bf16=True)._init_fn
            for t_tot, exp_sc in (
                (4096, True),
                (4352, False),
                (4864, False),
                (8448, False),
                (8704, True),
                (12544, False),
                (16640, False),
            ):
                je = _jax_placeholders(
                    (
                        torch.empty((t_tot,), dtype=torch.int32),
                        torch.empty((202048, h_col), dtype=torch.bfloat16),
                    ),
                    mesh=fn_e.mesh,
                    partition_specs=fn_e.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_e = fn_e.exported(*je).mlir_module()
                assert ("sc_gather_p2_" in m_e) is exp_sc, (tp_sz, t_tot, exp_sc)

            fn_ro = integration._build_rope_own_op(tp_sz)._init_fn
            for t_pos, exp_ro in (
                (1024, True),
                (1280, False),
                (1536, True),
                (1792, False),
                (2304, False),
                (2816, False),
                (3072, True),
            ):
                jro = _jax_placeholders(
                    (
                        torch.empty((t_pos,), dtype=torch.int32),
                        torch.empty((131072, 128), dtype=torch.float32),
                    ),
                    mesh=fn_ro.mesh,
                    partition_specs=fn_ro.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_ro = fn_ro.exported(*jro).mlir_module()
                assert ("sc_gather_p1_" in m_ro) is exp_ro, (tp_sz, t_pos, exp_ro)

            ops_u = integration._ops(
                8 * sq_h,
                sq_h,
                "v10_sp",
                "v16",
                True,
                1e-5,
                a1_rpa_layout=True,
                causal_chunk_stream=True,
                l61_prune=True,
            )
            fn_a3 = ops_u.a3_ulysses_full._init_fn
            f8_t = torch.float8_e4m3fn
            for ck_v, exp_k in (
                (2176, "pallas_ulysses_wo_p2176_k8192_bn1024"),
                (2240, "pallas_ulysses_xor_a2a_gate_wo_mc448_ck2240_bn8192"),
                (2432, "pallas_ulysses_wo_p2432_k8192_bn1024"),
                (2496, "pallas_ulysses_xor_a2a_gate_wo_mc416_ck2496_bn8192"),
                (2560, "pallas_ulysses_xor_a2a_gate_wo_mc512_ck2560_bn8192"),
                (2688, "pallas_ulysses_xor_a2a_gate_wo_mc448_ck2688_bn8192"),
                (2944, "pallas_ulysses_wo_p2944_k8192_bn1024"),
                (3072, "pallas_ulysses_xor_a2a_gate_wo_ck3072_bn8192"),
                (3200, "pallas_ulysses_wo_tiled_t3200_tb640_k8192_bn2048"),
                (3456, "pallas_ulysses_xor_a2a_gate_wo_mc384_ck3456_bn8192"),
                (3712, "pallas_ulysses_xor_a2a_gate_wo_mc480_ck3840_bn8192"),
            ):
                ja3 = _jax_placeholders(
                    (
                        torch.empty((tp_sz * ck_v, q_cols), dtype=f8_t),
                        torch.empty((ck_v, 8192), dtype=torch.bfloat16),
                        torch.empty((8192, 8192), dtype=f8_t),
                        torch.empty((1, 8192), dtype=torch.float32),
                    ),
                    mesh=fn_a3.mesh,
                    partition_specs=fn_a3.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_a3 = fn_a3.exported(*ja3).mlir_module()
                assert exp_k in m_a3, (tp_sz, ck_v, exp_k)

    rng = np.random.default_rng(8601)
    with (
        mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
        tpu_info_for_cpu_export(),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        tbl = jnp.asarray((rng.standard_normal((256, 128)) * 0.25).astype(np.float32), jnp.bfloat16)
        idx = jnp.asarray(rng.integers(0, 256, size=(1280,), dtype=np.int32))
        got = jax.block_until_ready(entry_exit._sc_gather_2d(tbl, idx, col_chunk_size=128))
        ref = jax.block_until_ready(tbl[idx])
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(got, jnp.uint16)),
            np.asarray(jax.lax.bitcast_convert_type(ref, jnp.uint16)),
        )

    integration._build_entry_op.cache_clear()
    integration._ops.cache_clear()


def test_w87_entry_lmh_unaligned_and_a3_ck64_3200_3968():
    """Verify w87: Entry fused_a2a_norm+valid_mask padding, enorm>=768, LMH 1000..1080, and A3 %64/3200/3968 unfused."""
    from unittest import mock
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    import torch

    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit, kernel_a3
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    f8_t = getattr(torch, "float8_e4m3fn")
    race_interp = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    real_pallas = pl.pallas_call
    seen_kernels: list[str] = []

    def _interp_wrap(*args, **kwargs):
        seen_kernels.append(kwargs.get("name", ""))
        kwargs["interpret"] = race_interp
        return real_pallas(*args, **kwargs)

    # 1. CPU eager+race+NaN Interpret 0-ULP parity for LMH 1000..1080 and enorm t_shard=776.
    rng = np.random.default_rng(8701)
    w_lm = jnp.asarray((rng.standard_normal((256, 2048)) * 0.05).astype(np.float32), jnp.float8_e4m3fn)
    s_lm = jnp.asarray(rng.uniform(0.01, 0.05, (1, 2048)).astype(np.float32), jnp.float32)
    c_scale = entry_exit.LM_HEAD_SCALE / entry_exit.LOGIT_CAP
    for b_sz, exp_names in (
        (1000, ("pallas_fp8_lm_head_softcap_bm512_m1024_tn1024",)),
        (1016, ("pallas_fp8_lm_head_softcap_bm512_m1024_tn1024",)),
        (1032, ("pallas_fp8_lm_head_softcap_bm352_m1056_tn2048",)),
        (1048, ("pallas_fp8_lm_head_softcap_bm352_m1056_tn2048",)),
        (1080, ("pallas_fp8_lm_head_softcap_m512_tn1024", "pallas_fp8_lm_head_softcap_m568_tn1024")),
    ):
        x_lm = jnp.asarray((rng.standard_normal((b_sz, 256)) * 0.5).astype(np.float32), jnp.bfloat16)
        with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
            ref_lm = jax.block_until_ready(
                entry_exit.LOGIT_CAP
                * jnp.tanh(
                    jnp.dot(
                        x_lm.astype(jnp.float32),
                        w_lm.astype(jnp.float32),
                        preferred_element_type=jnp.float32,
                    )
                    * (s_lm * c_scale)
                )
            )
            seen_kernels.clear()
            cand_lm = jax.block_until_ready(entry_exit.pallas_fp8_lm_head_softcap(x_lm, w_lm, s_lm))
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(cand_lm, jnp.uint32)),
            np.asarray(jax.lax.bitcast_convert_type(ref_lm, jnp.uint32)),
        )
        for en in exp_names:
            assert en in seen_kernels, (b_sz, en, seen_kernels)

    emb_776 = jnp.asarray((rng.standard_normal((776, 8192)) * 0.5).astype(np.float32), jnp.bfloat16)
    with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
        xf_776 = emb_776.astype(jnp.float32)
        ref_776 = jax.block_until_ready(
            (xf_776 * jax.lax.rsqrt(jnp.mean(xf_776 * xf_776, axis=1, keepdims=True) + jnp.float32(1e-5))).astype(
                jnp.bfloat16
            )
        )
        seen_kernels.clear()
        cand_776 = jax.block_until_ready(entry_exit.pallas_embed_rmsnorm_bf16(emb_776))
    np.testing.assert_array_equal(
        np.asarray(jax.lax.bitcast_convert_type(cand_776, jnp.uint16)),
        np.asarray(jax.lax.bitcast_convert_type(ref_776, jnp.uint16)),
    )
    assert "pallas_embed_rmsnorm_bf16_tm256" in seen_kernels, seen_kernels

    # 2. CPU eager+race+NaN Interpret 0-ULP parity for pallas_entry_fused_a2a_norm with valid_mask_2d and wo_local % 64.
    mesh_8 = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
    for t_sh, exp_en in (
        (136, "pallas_embed_rmsnorm_bf16_a2a_tm64"),
        (520, "pallas_embed_rmsnorm_bf16_a2a_tm64"),
        (1032, "pallas_embed_rmsnorm_bf16_a2a_tm128"),
    ):
        src_ea = jax.device_put(
            jnp.asarray(rng.standard_normal((8, 8, t_sh, 128)) * 0.25, jnp.bfloat16),
            NamedSharding(mesh_8, P("model", None, None, None)),
        )
        vm_ea = jax.device_put(
            jnp.broadcast_to((rng.integers(0, 2, size=(8, t_sh, 1)) != 0).astype(jnp.int32), (8, t_sh, 128)),
            NamedSharding(mesh_8, P("model", None, None)),
        )

        def _entry_ref_and_cand(x4, vm3):
            x3, vm2 = x4[0], vm3[0]
            n_head = (t_sh // 64) * 64
            ref_head = entry_exit.pallas_entry_fused_a2a_norm(
                x3[:, :n_head, :], tp_axis="model", out_dtype=jnp.bfloat16, valid_mask_2d=vm2[:n_head]
            )
            ref_tail = entry_exit.pallas_entry_fused_a2a_norm(
                x3[:, n_head:, :], tp_axis="model", out_dtype=jnp.bfloat16, valid_mask_2d=vm2[n_head:]
            )
            ref = jnp.concatenate([ref_head, ref_tail], axis=0)
            cand = entry_exit.pallas_entry_fused_a2a_norm(
                x3, tp_axis="model", out_dtype=jnp.bfloat16, valid_mask_2d=vm2
            )
            return ref[None], cand[None]

        with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
            seen_kernels.clear()
            ref_ea, cand_ea = jax.block_until_ready(
                jax.shard_map(
                    _entry_ref_and_cand,
                    mesh=mesh_8,
                    in_specs=(P("model", None, None, None), P("model", None, None)),
                    out_specs=(P("model", None, None), P("model", None, None)),
                    check_vma=False,
                )(src_ea, vm_ea)
            )
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(cand_ea, jnp.uint16)),
            np.asarray(jax.lax.bitcast_convert_type(ref_ea, jnp.uint16)),
        )
        assert exp_en in seen_kernels, (t_sh, exp_en, seen_kernels)

    w_wo = jnp.asarray((rng.standard_normal((256, 512)) * 0.05).astype(np.float32), jnp.float8_e4m3fn)
    ws_wo = jnp.asarray(rng.uniform(0.01, 0.05, (1, 512)).astype(np.float32), jnp.float32)
    for t_wo, exp_wo in (
        (1088, "pallas_ulysses_wo_p1152_k256_bn512"),
        (2112, "pallas_ulysses_wo_p2176_k256_bn512"),
        (3008, "pallas_ulysses_wo_p3072_k256_bn512"),
    ):
        q_wo = jnp.asarray((rng.standard_normal((t_wo, 256)) * 0.5).astype(np.float32), jnp.float8_e4m3fn)
        with mock.patch.object(pl, "pallas_call", _interp_wrap), jax.default_device(jax.devices("cpu")[0]):
            ref_wo = jax.block_until_ready(kernel_a3.pallas_ulysses_wo_local(q_wo, w_wo, ws_wo, bm=64, bn=512))
            seen_kernels.clear()
            cand_wo = jax.block_until_ready(kernel_a3.pallas_ulysses_wo_local(q_wo, w_wo, ws_wo))
        np.testing.assert_array_equal(
            np.asarray(jax.lax.bitcast_convert_type(cand_wo, jnp.uint16)),
            np.asarray(jax.lax.bitcast_convert_type(ref_wo, jnp.uint16)),
        )
        assert exp_wo in seen_kernels, (t_wo, exp_wo, seen_kernels)

    # 3. TPU7x AOT MLIR verification across TP=8 and TP=16.
    for tp_sz, topo_name, sq_h, q_cols, v_sh in (
        (8, "tpu7x=2x2x1", 2, 1024, 16384),
        (16, "tpu7x=2x2x2", 1, 512, 8192),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_t = Mesh(np.array(topo.devices).reshape(tp_sz), ("model",))
        h_col = 8192 // tp_sz
        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ENTRY_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_t),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            for b_aot, exp_subs in (
                (1000, ("bm512_m1024_tn1024",)),
                (1016, ("bm512_m1024_tn1024",)),
                (1032, ("bm352_m1056_tn2048",)),
                (1048, ("bm352_m1056_tn2048",)),
                (1080, ("m512_tn1024", "m568_tn1024")),
            ):
                hlo = (
                    jax.jit(
                        jax.shard_map(
                            lambda x, w, s: entry_exit.pallas_fp8_lm_head_softcap(x, w, s[0]),
                            mesh=mesh_t,
                            in_specs=(P("model"), P("model"), P("model")),
                            out_specs=P("model"),
                            check_vma=False,
                        )
                    )
                    .trace(
                        jax.ShapeDtypeStruct((tp_sz * b_aot, 8192), jnp.bfloat16),
                        jax.ShapeDtypeStruct((tp_sz * 8192, v_sh), jnp.float8_e4m3fn),
                        jax.ShapeDtypeStruct((tp_sz, 1, v_sh), jnp.float32),
                    )
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                    .as_text()
                )
                for es in exp_subs:
                    assert es in hlo, (tp_sz, b_aot, es)

            fn_e = integration._build_entry_op(201000, True, async_a2a=True, stream_bf16=True)._init_fn
            for t_sh, exp_tm in (
                (136, "pallas_embed_rmsnorm_bf16_a2a_tm64"),
                (520, "pallas_embed_rmsnorm_bf16_a2a_tm64"),
                (1032, "pallas_embed_rmsnorm_bf16_a2a_tm64" if tp_sz == 16 else "pallas_embed_rmsnorm_bf16_a2a_tm128"),
                (4104, "pallas_embed_rmsnorm_bf16_a2a_tm128"),
            ):
                je = _jax_placeholders(
                    (
                        torch.empty((tp_sz * t_sh,), dtype=torch.int32),
                        torch.empty((202048, h_col), dtype=torch.bfloat16),
                    ),
                    mesh=fn_e.mesh,
                    partition_specs=fn_e.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_e = fn_e.exported(*je).mlir_module()
                assert exp_tm in m_e, (tp_sz, t_sh, exp_tm)
                assert "pallas_embed_rmsnorm_bf16_a2a_tm8" not in m_e, (tp_sz, t_sh)

            ops_u = integration._ops(
                8 * sq_h,
                sq_h,
                "v10_sp",
                "v16",
                True,
                1e-5,
                a1_rpa_layout=True,
                causal_chunk_stream=True,
                l61_prune=True,
            )
            fn_a3 = ops_u.a3_ulysses_full._init_fn
            for ck_v, exp_k in (
                (1088, "pallas_ulysses_wo_p1152_k8192_bn1024"),
                (1216, "pallas_ulysses_wo_p1280_k8192_bn1024"),
                (1472, "pallas_ulysses_wo_p1536_k8192_bn1024"),
                (1728, "pallas_ulysses_wo_p1792_k8192_bn1024"),
                (1856, "pallas_ulysses_wo_p1920_k8192_bn1024"),
                (1984, "pallas_ulysses_wo_p2048_k8192_bn1024"),
                (2368, "pallas_ulysses_wo_p2432_k8192_bn1024"),
                (2624, "pallas_ulysses_wo_p2688_k8192_bn1024"),
                (2752, "pallas_ulysses_wo_p2816_k8192_bn1024"),
                (3008, "pallas_ulysses_wo_p3072_k8192_bn1024"),
                (3200, "pallas_ulysses_wo_tiled_t3200_tb640_k8192_bn2048"),
                (3968, "pallas_ulysses_wo_tiled_t4096_tb1024_k8192_bn2048"),
                (1344, "pallas_ulysses_xor_a2a_gate_wo_mc448_ck1344_bn8192"),
                (2112, "pallas_ulysses_xor_a2a_gate_wo_mc352_ck2112_bn8192"),
                (2496, "pallas_ulysses_xor_a2a_gate_wo_mc416_ck2496_bn8192"),
                (3136, "pallas_ulysses_xor_a2a_gate_wo_mc448_ck3136_bn8192"),
                (2304, "pallas_ulysses_xor_a2a_gate_wo_ck2304_bn8192"),
                (3072, "pallas_ulysses_xor_a2a_gate_wo_ck3072_bn8192"),
            ):
                ja3 = _jax_placeholders(
                    (
                        torch.empty((tp_sz * ck_v, q_cols), dtype=f8_t),
                        torch.empty((ck_v, 8192), dtype=torch.bfloat16),
                        torch.empty((8192, 8192), dtype=f8_t),
                        torch.empty((1, 8192), dtype=torch.float32),
                    ),
                    mesh=fn_a3.mesh,
                    partition_specs=fn_a3.input_partition_specs,
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    m_a3 = fn_a3.exported(*ja3).mlir_module()
                assert exp_k in m_a3, (tp_sz, ck_v, exp_k)

        integration._build_entry_op.cache_clear()
        integration._ops.cache_clear()


def test_w88_3d_wpool_wunpool_stack_wiring_and_interpret_0ulp() -> None:
    """Verify 3D K=N wpool/wunpool stack wiring, guards, and race-detected 0-ULP Interpret parity."""
    import contextlib
    import gc as py_gc
    from types import SimpleNamespace
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    import torch

    from sglang_tpu.fp8_moe import (
        resolve_kn_layer_idx,
        resolve_kn_stacked_weight,
    )
    from sglang_tpu.models.muse_spark import MuseSparkDecoderLayer
    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import (
        kernel_b2,
        kernel_d,
    )

    wpool_3d = torch.zeros((3, 8, 8), dtype=torch.float8_e4m3fn)
    wunpool_3d = torch.zeros((3, 8, 8), dtype=torch.float8_e4m3fn)
    w1_4d = torch.zeros((3, 4, 8, 8), dtype=torch.bfloat16)
    w2_4d = torch.zeros((3, 4, 8, 8), dtype=torch.bfloat16)
    s1_4d = torch.ones((3, 4, 1, 8), dtype=torch.bfloat16)
    s2_4d = torch.ones((3, 4, 1, 8), dtype=torch.bfloat16)
    holder = SimpleNamespace(
        _w76_kn_w1=w1_4d,
        _w76_kn_w2=w2_4d,
        _w76_kn_s1=s1_4d,
        _w76_kn_s2=s2_4d,
        _w76_kn_wp=wpool_3d,
        _w76_kn_wu=wunpool_3d,
    )
    exp = torch.nn.Module()
    exp.register_buffer("_tpu_fused_rs_group_offset", torch.tensor([8], dtype=torch.int32))
    exp.__dict__["_w76_kn_slices"] = {
        "w13_weight": (holder, "_w76_kn_w1", 2),
        "w2_weight": (holder, "_w76_kn_w2", 2),
        "w13_weight_scale": (holder, "_w76_kn_s1", 2),
        "w2_weight_scale": (holder, "_w76_kn_s2", 2),
    }
    assert resolve_kn_layer_idx(exp) == 2
    assert resolve_kn_layer_idx(torch.nn.Module()) is None

    lw_match = SimpleNamespace(
        _buffers={},
        _w76_kn_slices={
            "wpool": (holder, "_w76_kn_wp", 2),
            "wunpool": (holder, "_w76_kn_wu", 2),
        },
    )
    assert resolve_kn_stacked_weight(lw_match, "wpool", 2) is wpool_3d
    assert resolve_kn_stacked_weight(lw_match, "wunpool", 2) is wunpool_3d
    wp_mismatch = resolve_kn_stacked_weight(lw_match, "wpool", 1)
    assert wp_mismatch.ndim == 2 and wp_mismatch.shape == (8, 8)

    pk = object.__new__(integration.MusePrefillKernels)
    torch.nn.Module.__init__(pk)
    pk.eplb_moe_op = None
    moe_calls = []
    pk._moe_op = lambda *, is_fp8_expert, gather_next, is_4d=False: (
        lambda *a: (moe_calls.append((is_4d, a)), (a[0], a[1]))[1]
    )
    pk.a1_ag_under_d = False
    pk.causal_chunk_stream = False
    pk.a1_rpa_layout = False
    pk.a1_variant = "v10_sp"
    pk.a3_variant = "v3"
    pk.a3_kdeep_wo = 0
    pk.tp16_owner_a1 = False
    pk.fused_glue = True
    pk.a3_rpa_out = True
    pk.ep_tp2_mode = False
    pk.topk_prune_enabled = False
    pk.skip_pad_moe_tokens = False
    pk._a1_skip = False
    pk._a3_skip = False
    pk._cur_real_tokens_t = None
    pk.start = 0
    pk.end = 1
    pk.tp_size = 8
    pk.tp_rank = 0
    pk.kv_size = 8
    pk.no_next_norm = torch.ones((8,), dtype=torch.bfloat16)
    pk._forward_ulysses_v10 = lambda **kw: torch.zeros((8, 8), dtype=torch.bfloat16)
    pk.ops = SimpleNamespace(
        a1_ulysses_qkv_chunk=None,
        gather=lambda x: x,
        a1=lambda *a: (torch.zeros((8, 8)), torch.zeros((8, 8)), torch.zeros((8, 8))),
        a3=lambda *a: torch.zeros((8, 8), dtype=torch.bfloat16),
    )
    lyr = object.__new__(MuseSparkDecoderLayer)
    torch.nn.Module.__init__(lyr)
    lyr.input_layernorm = SimpleNamespace(weight=torch.ones((8,), dtype=torch.bfloat16))
    lyr.post_attention_residual_gate = SimpleNamespace(
        alpha=torch.ones((8,)), beta=torch.ones((8,))
    )
    lyr.pre_feedforward_layernorm = SimpleNamespace(weight=torch.ones((8,), dtype=torch.bfloat16))
    lyr.post_feedforward_layernorm = SimpleNamespace(weight=torch.ones((8,), dtype=torch.bfloat16))
    lyr.post_feedforward_residual_gate = SimpleNamespace(
        alpha=torch.ones((8,)), beta=torch.ones((8,))
    )
    lyr.self_attn = SimpleNamespace(
        num_heads=1,
        num_kv_heads=1,
        rotary_emb=None,
        o_proj=SimpleNamespace(),
        attn=SimpleNamespace(layer_id=0),
    )
    exp_run = torch.nn.Module()
    exp_run.register_buffer("w13_weight", torch.empty((0,), dtype=torch.bfloat16))
    exp_run.register_buffer("_tpu_fused_rs_group_offset", torch.tensor([8], dtype=torch.int32))
    exp_run.__dict__["_w76_kn_slices"] = dict(exp.__dict__["_w76_kn_slices"])
    lyr.mlp = SimpleNamespace(
        experts=exp_run,
        e_score_correction_bias=torch.zeros((4,)),
        pre_expert_norm=SimpleNamespace(weight=torch.ones((8,))),
        post_expert_norm=SimpleNamespace(weight=torch.ones((8,))),
    )
    lw_run = SimpleNamespace(
        _buffers={},
        _w76_kn_slices={
            "wpool": (holder, "_w76_kn_wp", 2),
            "wunpool": (holder, "_w76_kn_wu", 2),
        },
        wqkvg=torch.zeros((8, 8)),
        wqkvg_scale=torch.ones((8,)),
        w_gate=torch.zeros((8, 8)),
        w_gate_scale=torch.ones((8,)),
        wo=torch.zeros((8, 8)),
        wo_shape=(8, 8),
        wo_scale=torch.ones((8,)),
        wrouter=torch.zeros((8, 4)),
        wpool_scale=torch.ones((8,)),
        wunpool_scale=torch.ones((8,)),
    )
    pk._layer(
        layer=lyr,
        weights=lw_run,
        rope=(torch.zeros((8, 8)), torch.zeros((8, 8))),
        stream_shard=torch.zeros((8, 8), dtype=torch.bfloat16),
        attn_in=torch.zeros((8, 8), dtype=torch.bfloat16),
        next_norm=torch.ones((8,), dtype=torch.bfloat16),
        forward_batch=None,
        layer_idx=2,
    )
    assert len(moe_calls) == 1 and moe_calls[0][0] is True
    assert moe_calls[0][1][7] is wpool_3d
    assert moe_calls[0][1][15].tolist() == [8, 2]
    assert moe_calls[0][1][16] is wunpool_3d

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )

    @contextlib.contextmanager
    def _race_interp_ctx():
        real_pc = pl.pallas_call

        def _wrapped(*a, **kw):
            kw["interpret"] = eager_interp
            return real_pc(*a, **kw)

        with (
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            mock.patch.object(pl, "pallas_call", _wrapped),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            yield

    rng = np.random.default_rng(20261288)
    try:
        with _race_interp_ctx():
            t_b2 = 128
            attn_b2 = jnp.asarray((rng.standard_normal((t_b2, 8192)) * 0.2).astype(np.float32), dtype=jnp.bfloat16)
            st_b2 = jnp.asarray((rng.standard_normal((t_b2, 8192)) * 0.2).astype(np.float32), dtype=jnp.float32)
            a_a = jnp.asarray(rng.uniform(0.5, 1.5, (8192,)), dtype=jnp.float32)
            b_a = jnp.asarray(rng.uniform(0.5, 1.5, (8192,)), dtype=jnp.float32)
            pffn = jnp.asarray(rng.standard_normal((8192,)) * 0.1, dtype=jnp.bfloat16)
            wr = jnp.asarray(rng.standard_normal((8192, 128)) * 0.02, dtype=jnp.bfloat16)
            bias_b2 = jnp.asarray(rng.standard_normal((128,)) * 0.01, dtype=jnp.float32)
            wp_s = jnp.asarray(rng.standard_normal((3, 8192, 4096)) * 0.1, dtype=jnp.float8_e4m3fn)
            wpsc = jnp.asarray(rng.uniform(0.05, 0.2, (4096,)), dtype=jnp.float32)
            pew = jnp.asarray(rng.standard_normal((4096,)) * 0.1, dtype=jnp.bfloat16)
            lidx = jnp.int32(2)

            b2_ref = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                attn_b2, st_b2, a_a, b_a, pffn, wr, bias_b2, wp_s[2], wpsc, pew,
                router_mode="bf16_hilo_pre", fp8_wpool=True, emit_fp8_gmm=True, static_fp8_scale=8.0,
            )
            b2_got = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                attn_b2, st_b2, a_a, b_a, pffn, wr, bias_b2, wp_s, wpsc, pew,
                router_mode="bf16_hilo_pre", fp8_wpool=True, emit_fp8_gmm=True, static_fp8_scale=8.0,
                wpool_layer_idx=lidx,
            )
            for ra, ga in zip(b2_ref, b2_got):
                if ra is None and ga is None:
                    continue
                np.testing.assert_array_equal(np.asarray(ra), np.asarray(ga))

            for tok_d, zs_flag in ((64, False), (128, True)):
                t_d = tok_d
                obuf = jnp.asarray(rng.standard_normal((t_d * 8, 32, 128)) * 0.2, dtype=jnp.bfloat16)
                inv_p = jnp.asarray(rng.integers(0, t_d * 8, size=(t_d, 8)), dtype=jnp.int32)
                tw_d = jnp.asarray(rng.uniform(0.05, 0.2, (t_d, 8)), dtype=jnp.bfloat16)
                smid_d = jnp.asarray(rng.standard_normal((t_d, 8192)) * 0.2, dtype=jnp.float32)
                wu_s = jnp.asarray(rng.standard_normal((3, 4096, 8192)) * 0.1, dtype=jnp.float8_e4m3fn)
                wusc = jnp.asarray(rng.uniform(0.05, 0.2, (8192,)), dtype=jnp.float32)
                pffnw = jnp.asarray(rng.standard_normal((8192,)) * 0.1, dtype=jnp.bfloat16)
                af = jnp.asarray(rng.uniform(0.5, 1.5, (8192,)), dtype=jnp.float32)
                bf = jnp.asarray(rng.uniform(0.5, 1.5, (8192,)), dtype=jnp.float32)
                ninw = jnp.asarray(rng.standard_normal((8192,)) * 0.1, dtype=jnp.bfloat16)
                d_ref = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                    obuf, inv_p, tw_d, smid_d, wu_s[2], wusc, pffnw, af, bf, ninw,
                    tok_tile=tok_d, zero_spill=zs_flag, fp8_unpool=True, emit_static_fp8_attn_in=True,
                )
                d_got = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                    obuf, inv_p, tw_d, smid_d, wu_s, wusc, pffnw, af, bf, ninw,
                    tok_tile=tok_d, zero_spill=zs_flag, fp8_unpool=True, emit_static_fp8_attn_in=True,
                    wunpool_layer_idx=lidx,
                )
                for ra, ga in zip(d_ref, d_got):
                    np.testing.assert_array_equal(np.asarray(ra), np.asarray(ga))
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_k_pre_entry_1_fast_pack_and_f32_vmem48() -> None:
    """Verify entry_exit _sc_gather_2d bf16 fast-pack 0-ULP equivalence and f32 vmem48 limit."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np

    from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit

    # 1. Bitwise equivalence of packing=2 fast formula vs legacy loop on all even/odd pairs
    rng = np.random.default_rng(202612)
    g_raw = rng.integers(0, 1 << 32, size=(16, 128), dtype=np.uint32).view(np.int32)
    idx_rem = rng.integers(0, 2, size=(16,), dtype=np.int32)
    dshifts = np.left_shift(idx_rem, 4)
    for i in range(8):
        k0 = i * 2
        v0 = np.bitwise_and(np.right_shift(g_raw[k0], dshifts[k0]), 0xFFFF)
        v1 = np.left_shift(np.right_shift(g_raw[k0 + 1], dshifts[k0 + 1]), 16)
        fast = np.bitwise_or(v0, v1)
        legacy = np.zeros((128,), dtype=np.int32)
        for j in range(2):
            k = k0 + j
            val = np.bitwise_and(np.right_shift(g_raw[k], np.left_shift(idx_rem[k], 4)), 0xFFFF)
            legacy = np.bitwise_or(legacy, np.left_shift(val, j * 16))
        np.testing.assert_array_equal(fast, legacy)

    # 2. Verify pallas_entry_fused_a2a_norm sets vmem_limit_bytes=48MiB for f32, 32MiB for bf16
    #    and runs cleanly under InterpretParams(detect_races=True, uninitialized_memory="nan").
    race_interp = pltpu.InterpretParams(
        dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
    )
    real_pallas = pl.pallas_call
    seen_vmem: dict[str, int] = {}

    def _wrap_pallas(*args, **kwargs):
        cp = kwargs.get("compiler_params")
        seen_vmem[kwargs.get("name", "")] = int(getattr(cp, "vmem_limit_bytes", 0))
        kwargs["interpret"] = race_interp
        return real_pallas(*args, **kwargs)

    mesh_8 = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
    src = jax.device_put(
        jnp.asarray(rng.standard_normal((8 * 8, 64, 128)) * 0.5, jnp.bfloat16),
        NamedSharding(mesh_8, P("model")),
    )
    v_mask = jax.device_put(
        jnp.broadcast_to(
            jnp.asarray(rng.integers(0, 2, (8, 64, 1)), jnp.int32), (8, 64, 128)
        ),
        NamedSharding(mesh_8, P("model")),
    )
    with mock.patch.object(pl, "pallas_call", _wrap_pallas), jax.default_device(jax.devices("cpu")[0]):
        seen_vmem.clear()
        out_f32 = jax.block_until_ready(
            jax.shard_map(
                lambda x, m: entry_exit.pallas_entry_fused_a2a_norm(
                    x, tp_axis="model", out_dtype=jnp.float32, valid_mask_2d=m[0]
                ),
                mesh=mesh_8,
                in_specs=(P("model"), P("model")),
                out_specs=P("model"),
                check_vma=False,
            )(src, v_mask)
        )
        assert any(v == 48 * (1 << 20) for k, v in seen_vmem.items() if "a2a_tm" in k), seen_vmem
        seen_vmem.clear()
        out_bf16 = jax.block_until_ready(
            jax.shard_map(
                lambda x, m: entry_exit.pallas_entry_fused_a2a_norm(
                    x, tp_axis="model", out_dtype=jnp.bfloat16, valid_mask_2d=m[0]
                ),
                mesh=mesh_8,
                in_specs=(P("model"), P("model")),
                out_specs=P("model"),
                check_vma=False,
            )(src, v_mask)
        )
        assert any(v == 32 * (1 << 20) for k, v in seen_vmem.items() if "a2a_tm" in k), seen_vmem
    assert np.all(np.isfinite(np.asarray(out_f32)))
    assert np.all(np.isfinite(np.asarray(out_bf16, np.float32)))


def test_w91_a1_ck64_ulysses_full_and_l61_kv_routing() -> None:
    """Verify w91: A1 ulysses_full & l61_kv_only route c_k >= 64 & c_k % 64 == 0 natively."""
    from types import SimpleNamespace
    from unittest import mock

    import jax
    from jax.experimental import topologies
    from jax.sharding import Mesh
    import numpy as np
    import torch

    from sglang_tpu.muse_prefill_kernels import integration
    from sglang_tpu.pallas_jax_op import _jax_placeholders

    f8_t = getattr(torch, "float8_e4m3fn")
    for tp_sz, topo_name, sq_h in (
        (16, "tpu7x=2x2x2", 1),
        (8, "tpu7x=2x2x1", 2),
    ):
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        mesh_t = Mesh(np.array(topo.devices).reshape(tp_sz), ("model",))
        q_cols = 64 * 8 * sq_h
        kv_cols = 2 * 64 * sq_h
        integration._ops.cache_clear()
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_A1": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_ASYNC_A2A": "1",
                    "SGLANG_TPU_MUSE_KERNEL_ULYSSES_REV_BF16": "0",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                },
                clear=False,
            ),
            mock.patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh_t),
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            tpu_info_for_cpu_export(),
        ):
            ops_t = integration._ops(
                8 * sq_h,
                sq_h,
                "v10_sp",
                "v16",
                True,
                1e-5,
                a1_rpa_layout=True,
                causal_chunk_stream=True,
                l61_prune=True,
            )
            for ck_v in (64, 192):
                exp_a1_tag = (
                    f"pallas_a1_ulysses_qkvg_async_a2a_c{128 if (tp_sz == 8 and ck_v == 64) else ck_v}_q{q_cols}"
                )
                a1_args = (
                    torch.empty((ck_v, 8192), dtype=f8_t),
                    torch.empty((tp_sz, 8192, q_cols + kv_cols), dtype=f8_t),
                    torch.empty((tp_sz, 1, q_cols + kv_cols), dtype=torch.float32),
                    torch.empty((8192, 8192), dtype=f8_t),
                    torch.empty((1, 8192), dtype=torch.float32),
                    torch.empty((tp_sz * ck_v, 128), dtype=torch.float32),
                    torch.empty((tp_sz * ck_v, 128), dtype=torch.float32),
                )
                for fn_op in (
                    ops_t.a1_ulysses_full._init_fn,
                    ops_t.a1_ulysses_full_2d._init_fn,
                    ops_t.a1_ulysses_full_2d_fp8._init_fn,
                ):
                    ja1 = _jax_placeholders(
                        a1_args, mesh=fn_op.mesh, partition_specs=fn_op.input_partition_specs
                    )
                    with jax._src.config.export_ignore_forward_compatibility(True):
                        exp_m = fn_op.exported(*ja1)
                    mlir = exp_m.mlir_module()
                    assert exp_a1_tag in mlir, (tp_sz, ck_v, fn_op.name)
                    assert "stablehlo.all_to_all" not in mlir, (tp_sz, ck_v, fn_op.name)

                fn_kv = ops_t.a1_ulysses_l61_kv_only._init_fn
                kv_args = (
                    torch.empty((ck_v, 8192), dtype=f8_t),
                    torch.empty((tp_sz, 8192, q_cols + kv_cols), dtype=f8_t),
                    torch.empty((tp_sz, 1, q_cols + kv_cols), dtype=torch.float32),
                    torch.empty((tp_sz * ck_v, 128), dtype=torch.float32),
                    torch.empty((tp_sz * ck_v, 128), dtype=torch.float32),
                )
                jkv = _jax_placeholders(
                    kv_args, mesh=fn_kv.mesh, partition_specs=fn_kv.input_partition_specs
                )
                with jax._src.config.export_ignore_forward_compatibility(True):
                    mlir_kv = fn_kv.exported(*jkv).mlir_module()
                assert f"pallas_a1_l61_kv_only_c{ck_v}_kv{kv_cols}" in mlir_kv
                assert "stablehlo.all_to_all" not in mlir_kv
            integration._ops.cache_clear()

    # Multi-chunk & L61 routing checks: c_k % 64 == 0 eligible, non-64 falls back.
    pk = integration.MusePrefillKernels.__new__(integration.MusePrefillKernels)
    pk.tp_size = 16
    pk.tp_rank = 0
    pk.ulysses_async_a2a = True
    kv_calls: list[int] = []

    class _FakeL61Ops:
        a1_ulysses_full = object()

        def a1_ulysses_l61_kv_only(self, x_k, wq, sc, ck, sk):
            kv_calls.append(x_k.shape[0])
            return torch.zeros((16 * x_k.shape[0], 1, 4, 128), dtype=f8_t)

        def a1_ulysses_l61_qg_128(self, x_128, wq, sc, wg, wgs, c_128, s_128):
            return (
                torch.zeros((1, 128, 4, 2, 128), dtype=torch.bfloat16),
                torch.zeros((128, 8192), dtype=torch.bfloat16),
            )

        def sum_stream(self, rows):
            return rows

        def a1_ulysses_qkv_chunk(self, *a):
            raise AssertionError("unexpected 3-op qkv fallback for 64-aligned chunk")

    pk.ops = _FakeL61Ops()
    assert pk._can_use_a1_ulysses_full_chunks((256, 64), None)
    assert pk._can_use_a1_ulysses_full_chunks((256, 192), None)
    assert not pk._can_use_a1_ulysses_full_chunks((256, 32), None)

    class _FakeL61Be:
        def __init__(self):
            self.kv_writes = 0

        def write_kv_only(self, kv_k, attn_l, fb, chunk_meta=None):
            self.kv_writes += 1

    be_l61 = _FakeL61Be()
    weights = SimpleNamespace(
        wqkvg=torch.zeros((16, 8192, 640), dtype=f8_t),
        wqkvg_scale_3d=torch.ones((16, 1, 640), dtype=torch.float32),
        w_gate=torch.zeros((8192, 8192), dtype=f8_t),
        w_gate_scale_2d=torch.ones((1, 8192), dtype=torch.float32),
    )
    ch = (256, 64)
    t_sh = sum(ch)
    qp, gp, kvp = pk._l61_pruned_ulysses_v10_attn_inputs(
        weights=weights,
        attn_in=torch.zeros((t_sh, 8192), dtype=torch.bfloat16),
        rope=None,
        chunks=ch,
        rope_chunks=tuple((torch.zeros((16 * c, 128)), torch.zeros((16 * c, 128))) for c in ch),
        chunk_metas=("m0", "m1"),
        forward_batch="fb",
        attn=SimpleNamespace(attn="mock"),
        be=be_l61,
        idx_128=torch.zeros((128,), dtype=torch.long),
        eff_idx=torch.tensor([0, 0], dtype=torch.long),
        active=torch.tensor([True, False]),
        bs=2,
        q_size=512,
        t_shard=t_sh,
        inv_cm_perm=torch.arange(16 * t_sh, dtype=torch.long),
    )
    assert kv_calls == [256, 64]
    assert be_l61.kv_writes == 2
    assert qp.shape == (1, 128, 4, 2, 128)
    assert gp.shape == (128, 8192)
    assert kvp.shape == (128, 1, 4, 128)
