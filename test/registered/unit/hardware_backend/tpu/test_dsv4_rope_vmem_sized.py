"""SGLANG_TPU_DSV4_ROPE_VMEM_SIZED: the dsv4 rope / rope_quant / qnorm_rope Pallas
calls size their scoped VMEM limit to their blocks (floor 16 MiB) instead of the
100 MiB default; off, every call keeps the default. On CPU, from the traced jaxpr."""

import os
import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

MIB = 1024 * 1024


def _limits(fn, *args, **kwargs):
    import jax
    from test_dsv41_rope_row_table import RopeRowTableTest, _pallas_calls

    # The row-table test's TPU7x abstract mesh + interpret mode: tracing reads the
    # TPU info.
    # The env is read at trace time and the wrappers are jitted (process-static
    # in serving): drop cached traces so each case retraces.
    jax.clear_caches()
    with RopeRowTableTest._interpret(None):
        jaxpr = jax.make_jaxpr(lambda *a: fn(*a, **kwargs))(*args).jaxpr
    out = []
    for eqn in _pallas_calls(jaxpr):
        params = eqn.params["compiler_params"]
        mosaic = (
            params.get("mosaic_tpu", params) if isinstance(params, dict) else params
        )
        out.append(int(getattr(mosaic, "vmem_limit_bytes")))
    return out


class RopeVmemSizedTest(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        os.environ.setdefault("JAX_PLATFORMS", "cpu")

    def _calls(self):
        import jax.numpy as jnp
        from test_dsv41_rope_row_table import MAX_POS, ROTARY_DIM, _cos_sin_cache

        from sglang_tpu.dsv4 import rope as r

        cache = jnp.asarray(_cos_sin_cache(MAX_POS, ROTARY_DIM))
        pos = lambda t: jnp.arange(t, dtype=jnp.int32)  # noqa: E731
        return {
            # The TP8 layout's standalone q rope: 6 rows x 8 heads x 512.
            "rope q [6,8,512]": (
                r.rope,
                (jnp.zeros((6, 8, 512), jnp.bfloat16), pos(6), cache),
                {},
            ),
            "rope_quant [24,128]": (
                r.rope_quant,
                (jnp.zeros((24, 128), jnp.bfloat16), pos(24), cache),
                {"quant_dtype": jnp.float8_e4m3fn},
            ),
            # One head per token: the head axis pads to 32 rows in VMEM.
            "qnorm_rope [512,1,512]": (
                r.qnorm_rope,
                (jnp.zeros((512, 1, 512), jnp.bfloat16), pos(512), cache),
                {},
            ),
            "qnorm_rope [512,64,512]": (
                r.qnorm_rope,
                (jnp.zeros((512, 64, 512), jnp.bfloat16), pos(512), cache),
                {},
            ),
        }

    def test_off_keeps_the_default(self):
        from sglang_tpu.dsv4 import rope as r
        from sglang_tpu.envs import envs as tpu_envs

        with tpu_envs.SGLANG_TPU_DSV4_ROPE_VMEM_SIZED.override(False):
            for name, (fn, args, kw) in self._calls().items():
                with self.subTest(name):
                    self.assertEqual(
                        _limits(fn, *args, **kw), [r.DEFAULT_VMEM_LIMIT_BYTES]
                    )

    def test_on_sizes_each_call_to_its_blocks(self):
        from sglang_tpu.dsv4 import rope as r
        from sglang_tpu.envs import envs as tpu_envs

        with tpu_envs.SGLANG_TPU_DSV4_ROPE_VMEM_SIZED.override(True):
            got = {
                name: _limits(fn, *args, **kw)[0]
                for name, (fn, args, kw) in self._calls().items()
            }
        self.assertEqual(got["rope q [6,8,512]"], 16 * MIB)  # tiny block: the floor
        self.assertEqual(got["rope_quant [24,128]"], 16 * MIB)
        # qnorm_rope blocks are 64 tokens x 64 heads x 512 bf16 (4 MiB): in 2 + out 2
        # buffers (16 MiB) + an f32 copy (8 MiB), doubled: 48 MiB, under the default.
        self.assertEqual(got["qnorm_rope [512,64,512]"], 48 * MIB)
        # 64 x 1 x 512 counted as 64 x 32 x 512 (padded tile): 2 x (8 + 4) MiB.
        self.assertEqual(got["qnorm_rope [512,1,512]"], 24 * MIB)
        for value in got.values():
            self.assertLessEqual(value, r.DEFAULT_VMEM_LIMIT_BYTES)


if __name__ == "__main__":
    unittest.main()
