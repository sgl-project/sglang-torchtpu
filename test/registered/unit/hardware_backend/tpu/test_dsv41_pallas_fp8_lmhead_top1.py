# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_HEAD_TOP1_PALLAS: fused Pallas TP8 FP8 LM head with online
(max, argmax) and 96B in-kernel remote DMA exchange.

Verifies:
- 100% exact greedy argmax parity (ids and f32 max values bit-for-bit) against
  vocab_parallel_head.make_head_fp8_top1(..., local_rows=True) over 8 CPU devices
  under Mosaic TPU interpret mode with race detection enabled (detect_races=True),
  covering r6/r12/r18/r24, both N-major and tiled K-major layouts, tail-masked
  vocab shards, cross-shard ties, and in-shard ties (lowest global id wins).
- TPU7x Mosaic export at full DeepSeek-V4.1 shape (world=8, vocab=129280,
  hidden=5120) with VMEM limit <= 62 MiB.
- Default-off env flag gating and vocab_parallel_top1 dispatch.
"""

import os
import subprocess
import sys
import textwrap
import unittest
from types import SimpleNamespace

import torch

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=120, suite="stage-a-test-tpu-unit", chips=1)

_PARITY = textwrap.dedent(
    """
    import os
    os.environ["JAX_PLATFORMS"] = "cpu"
    _flags = os.environ.get("XLA_FLAGS", "").split()
    os.environ["XLA_FLAGS"] = " ".join(
        [
            f
            for f in _flags
            if not f.startswith("--xla_force_host_platform_device_count")
            and not f.startswith("--xla_allow_excess_precision")
        ]
        + [
            "--xla_force_host_platform_device_count=8",
            "--xla_allow_excess_precision=false",
        ]
    )
    import jax, jax.numpy as jnp, numpy as np, torch
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph
    from sglang_tpu.models.deepseek_v41.kernels import fp8_lmhead_top1 as phead

    world = 8
    shard = 640  # not divisible by 512 -> exercises tail column masking
    vocab = world * shard
    width = 256
    tile_n = 512
    rng = np.random.default_rng(19)
    w = rng.standard_normal((vocab, width)).astype(np.float32) * 0.05
    # Cross-shard tie (rank 2 vs rank 7) and in-shard tie (lo vs lo+1).
    lo, hi = 2 * shard + 20, 7 * shard + 7
    w[hi] = w[lo]
    w[lo + 1] = w[lo]
    # Also place a winning column near the tail of shard (col 639) to verify tail cols!
    tail_id = 5 * shard + (shard - 1)
    w8_t, s_t = vph.quantize_slice_fp8(torch.from_numpy(w).bfloat16())

    # Pack per-rank slices via the production torch helper.
    km_parts, nm_parts, ws_parts = [], [], []
    for r in range(world):
        sl_w = w8_t[r * shard : (r + 1) * shard]
        sl_s = s_t[r * shard : (r + 1) * shard]
        w_km, ws_p = phead.pack_fp8_head_slice_torch(
            sl_w, sl_s, tile_n=tile_n, k_major_tiled=True
        )
        w_nm, _ = phead.pack_fp8_head_slice_torch(
            sl_w, sl_s, tile_n=tile_n, k_major_tiled=False
        )
        km_parts.append(jnp.asarray(w_km.float().numpy()).astype(jnp.float8_e4m3fn))
        nm_parts.append(jnp.asarray(w_nm.float().numpy()).astype(jnp.float8_e4m3fn))
        ws_parts.append(jnp.asarray(ws_p.numpy()))

    w8_base_j = jnp.asarray(w8_t.float().numpy()).astype(jnp.float8_e4m3fn)
    ws_base_j = jnp.asarray(s_t.numpy())
    w_km_j = jnp.concatenate(km_parts, axis=0)
    w_nm_j = jnp.concatenate(nm_parts, axis=0)
    ws_pad_j = jnp.concatenate(ws_parts, axis=0)

    mesh = Mesh(np.array(jax.devices()[:world]), (phead._AXIS,))
    put = lambda a, *sp: jax.device_put(a, NamedSharding(mesh, P(*sp)))

    w8_base_s = put(w8_base_j, phead._AXIS, None)
    ws_base_s = put(ws_base_j, phead._AXIS)
    w_km_s = put(w_km_j, phead._AXIS, None, None)
    w_nm_s = put(w_nm_j, phead._AXIS, None)
    ws_pad_s = put(ws_pad_j, phead._AXIS)

    ref_fn = jax.jit(vph.make_head_fp8_top1(mesh, world, vocab, world, local_rows=True))
    km_fn = jax.jit(
        phead.make_pallas_head_fp8_top1(
            mesh, world, vocab, width, tile_n=tile_n, depth=2, k_major_tiled=True, interpret=True
        )
    )
    nm_fn = jax.jit(
        phead.make_pallas_head_fp8_top1(
            mesh, world, vocab, width, tile_n=tile_n, depth=2, k_major_tiled=False, interpret=True
        )
    )

    for t in (6, 12, 18, 24):
        rows = rng.standard_normal((t, width)).astype(np.float32)
        rows[0] = w[lo] * 40.0
        rows[1] = w[tail_id] * 40.0
        x = np.tile(rows, (world, 1))
        xs = put(jnp.asarray(x, jnp.bfloat16), phead._AXIS, None)
        v0, i0 = (np.asarray(a) for a in ref_fn(xs, w8_base_s, ws_base_s))
        for tag, fn, w_in in (("km", km_fn, w_km_s), ("nm", nm_fn, w_nm_s)):
            v1, i1 = (np.asarray(a) for a in fn(xs, w_in, ws_pad_s))
            assert i1.shape == (world * t, 1) and i1.dtype == np.int32
            assert v1.shape == (world * t, 1) and v1.dtype == np.float32
            np.testing.assert_array_equal(i1, i0, err_msg=f"{tag} t={t} ids")
            np.testing.assert_array_equal(
                v1.view(np.uint32), v0.view(np.uint32), err_msg=f"{tag} t={t} vals"
            )
            assert (i1[0::t] == lo).all(), (tag, t, i1[0::t, 0])
            assert (i1[1::t] == tail_id).all(), (tag, t, i1[1::t, 0])
    print("PALLAS_FP8_LMHEAD_TOP1_PARITY_OK")
    """
)

_EXPORT = textwrap.dedent(
    """
    import contextlib, os
    os.environ["JAX_PLATFORMS"] = "cpu"
    _flags = os.environ.get("XLA_FLAGS", "").split()
    os.environ["XLA_FLAGS"] = " ".join(
        [f for f in _flags if not f.startswith("--xla_force_host_platform_device_count")]
        + ["--xla_force_host_platform_device_count=8"]
    )
    import jax, jax.numpy as jnp, numpy as np
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh
    from sglang_tpu.models.deepseek_v41.kernels import fp8_lmhead_top1 as phead

    @contextlib.contextmanager
    def tpu7x_ctx():
        patched = []
        from jax._src import tpu_info as core
        try:
            from jax._src.pallas.mosaic import tpu_info as mosaic
        except Exception:
            mosaic = core
        chip = mosaic.chip_version_from_device_kind("TPU7x")
        info = mosaic.get_tpu_info_for_chip(chip, 1)
        for mod in {core, mosaic, pltpu}:
            for name, val in (
                ("get_tpu_info", lambda: info),
                ("get_device_kind", lambda: "TPU7x"),
                ("is_tpu_device", lambda: True),
            ):
                if hasattr(mod, name):
                    patched.append((mod, name, getattr(mod, name)))
                    setattr(mod, name, val)
        try:
            yield
        finally:
            for mod, name, old in patched:
                setattr(mod, name, old)

    assert phead.VMEM_LIMIT_BYTES <= 62 << 20
    mesh = Mesh(np.array(jax.devices()[:8]), (phead._AXIS,))
    v_pad = phead.padded_vocab_shard(129280 // 8, 512)
    n_tiles = v_pad // 512
    with tpu7x_ctx():
        for km in (True, False):
            for t in (6, 12, 24):
                fn = phead.make_pallas_head_fp8_top1(
                    mesh, 8, 129280, 5120, tile_n=512, depth=4, k_major_tiled=km
                )
                w_sh = (8 * n_tiles, 5120, 512) if km else (8 * v_pad, 5120)
                specs = (
                    jax.ShapeDtypeStruct((8 * t, 5120), jnp.bfloat16),
                    jax.ShapeDtypeStruct(w_sh, jnp.float8_e4m3fn),
                    jax.ShapeDtypeStruct((8 * v_pad,), jnp.float32),
                )
                exp = jax.export.export(jax.jit(fn), platforms=("tpu",))(*specs)
                assert len(exp.mlir_module()) > 0
    print("PALLAS_FP8_LMHEAD_TOP1_EXPORT_OK")
    """
)


def _run(code: str) -> subprocess.CompletedProcess:
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), *([".."] * 5)))
    env = dict(
        os.environ,
        PYTHONPATH=os.pathsep.join(
            [os.path.join(root, "python"), root, os.environ.get("PYTHONPATH", "")]
        ),
    )
    return subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=900,
        stdin=subprocess.DEVNULL,
        env=env,
    )


class PallasFp8LmHeadTop1Test(unittest.TestCase):
    def test_exact_argmax_parity_and_race_free(self):
        proc = _run(_PARITY)
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        self.assertIn(
            "PALLAS_FP8_LMHEAD_TOP1_PARITY_OK", proc.stdout, proc.stderr[-3000:]
        )

    def test_tpu7x_mosaic_export_full_dsv41_shape(self):
        proc = _run(_EXPORT)
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        self.assertIn(
            "PALLAS_FP8_LMHEAD_TOP1_EXPORT_OK", proc.stdout, proc.stderr[-3000:]
        )

    def test_default_off_gate_and_dispatch(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph

        self.assertFalse(tpu_envs.SGLANG_TPU_DSV41_HEAD_TOP1_PALLAS.get())
        for flag, world, tp, lr, want in (
            (False, 8, 8, True, False),
            (True, 8, 8, True, True),
            (True, 8, 8, False, False),
            (True, 8, 1, True, False),
            (True, 16, 8, True, False),
        ):
            with tpu_envs.SGLANG_TPU_DSV41_HEAD_TOP1_PALLAS.override(flag):
                self.assertEqual(
                    vph._top1_pallas(world=world, tp=tp, local_rows=lr),
                    want,
                    (flag, world, tp, lr),
                )

        seen = []
        w_base = torch.zeros(2, 4)
        s_base = torch.ones(2)
        w_pal = torch.zeros(1, 4, 4)
        s_pal = torch.ones(4)
        head = SimpleNamespace(
            head_op_fp8_top1=lambda x, w, s: (
                seen.append((w.shape, s.shape)) or ("v", "i")
            ),
            weight_fp8=w_base,
            weight_fp8_scale=s_base,
            weight_fp8_top1_w=w_pal,
            weight_fp8_top1_scale=s_pal,
            _top1_pallas=False,
        )
        vph.vocab_parallel_top1(head, torch.zeros(6, 4))
        head._top1_pallas = True
        vph.vocab_parallel_top1(head, torch.zeros(6, 4))
        self.assertEqual(seen, [((2, 4), (2,)), ((1, 4, 4), (4,))])


if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
