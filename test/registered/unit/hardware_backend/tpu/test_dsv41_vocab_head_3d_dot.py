# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_VOCAB_HEAD_3D_DOT on CPU: the FP8 vocab-parallel head scored with
one 3-D dot_general per row group gives the same bits as the 2-D dot + reshape, for
make_head_fp8 (full logits) and make_head_fp8_top1 (values and ids), over 8 and 16
ranks and attention TP 1 and 2 (a subprocess with 16 host devices); the flag is off
by default."""

import importlib.util
import os
import subprocess
import sys
import textwrap
import unittest

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

_CHECK = textwrap.dedent(
    """
    import os
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["JAX_NUM_CPU_DEVICES"] = "16"
    _flags = os.environ.get("XLA_FLAGS", "").split()
    os.environ["XLA_FLAGS"] = " ".join(
        [f for f in _flags if not f.startswith("--xla_force_host_platform_device_count")]
        + ["--xla_force_host_platform_device_count=16"]
    )
    import jax, jax.numpy as jnp, numpy as np, torch
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph

    width, t = 128, 6
    rng = np.random.default_rng(3)
    for world in (8, 16):
        vocab = world * 32
        w = rng.standard_normal((vocab, width)).astype(np.float32) * 0.05
        w8, scale = vph.quantize_slice_fp8(torch.from_numpy(w).bfloat16())
        w8 = jnp.asarray(w8.float().numpy()).astype(jnp.float8_e4m3fn)
        mesh = Mesh(np.array(jax.devices()[:world]), (vph._AXIS,))
        put = lambda a, *s: jax.device_put(a, NamedSharding(mesh, P(*s)))
        x = rng.standard_normal((world * t, width)).astype(np.float32)
        xs = put(jnp.asarray(x, jnp.bfloat16), vph._AXIS, None)
        ws, ss = put(w8, vph._AXIS, None), put(jnp.asarray(scale.numpy()), vph._AXIS)
        for tp in (1, 2):
            outs = []
            for on in (False, True):
                with tpu_envs.SGLANG_TPU_DSV41_VOCAB_HEAD_3D_DOT.override(on):
                    full = jax.jit(vph.make_head_fp8(mesh, world, vocab, tp))(xs, ws, ss)
                    vals, ids = jax.jit(vph.make_head_fp8_top1(mesh, world, vocab, tp))(
                        xs, ws, ss
                    )
                outs.append([np.asarray(a) for a in (full, vals, ids)])
            for a, b in zip(*outs):
                np.testing.assert_array_equal(a.view(np.uint8), b.view(np.uint8))
    print("HEAD_3D_DOT_OK")
    """
)


class TestVocabHead3dDot(CustomTestCase):
    @unittest.skipUnless(importlib.util.find_spec("jax"), "needs JAX")
    def test_bitwise_vs_2d_dot(self):
        result = subprocess.run(
            [sys.executable, "-c", _CHECK],
            capture_output=True,
            text=True,
            timeout=600,
        )
        self.assertIn("HEAD_3D_DOT_OK", result.stdout, result.stderr[-4000:])

    def test_flag_defaults_off(self):
        from sglang_tpu.envs import envs as tpu_envs

        saved = os.environ.pop("SGLANG_TPU_DSV41_VOCAB_HEAD_3D_DOT", None)
        try:
            self.assertFalse(tpu_envs.SGLANG_TPU_DSV41_VOCAB_HEAD_3D_DOT.get())
        finally:
            if saved is not None:
                os.environ["SGLANG_TPU_DSV41_VOCAB_HEAD_3D_DOT"] = saved


if __name__ == "__main__":
    unittest.main()
