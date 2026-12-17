# SPDX-License-Identifier: Apache-2.0
"""Wave-9 k-pre-other tests for dequant_half_gmm_layout row_tile<=2048 & t_step=256."""

from __future__ import annotations

import gc
import unittest
from unittest import mock

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np


class TestMuseW9DeqHalfRt2k(unittest.TestCase):
    def test_dequant_half_interpret_0ulp_parity(self) -> None:
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_b2 import (
            dequant_half_gmm_layout,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        real_pc = pl.pallas_call

        def _interp(*args, **kwargs):
            kwargs["interpret"] = pltpu.InterpretParams(
                detect_races=True, uninitialized_memory="nan"
            )
            return real_pc(*args, **kwargs)

        rng = np.random.default_rng(20261217)
        try:
            with (
                mock.patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                mock.patch.object(pl, "pallas_call", _interp),
                jax.default_device(jax.devices("cpu")[0]),
            ):
                cases = (
                    (2, 128, 1024, True, False),
                    (2, 384, 1024, True, True),
                    (2, 512, 1024, True, False),
                    (2, 768, 1024, True, False),
                    (2, 1024, 1024, True, False),
                    (2, 1536, 1024, True, False),
                    (2, 2048, 1024, True, False),
                    (2, 256, 512, True, False),
                    (2, 384, 1024, False, False),
                    (2, 768, 1024, False, False),
                )
                for ep_sz, half_tok, hidden, packed_sc, zs256 in cases:
                    with self.subTest(
                        ep=ep_sz, half_tok=half_tok, hidden=hidden, psc=packed_sc, zs256=zs256
                    ):
                        t_loc = 2 * half_tok
                        i8_np = rng.integers(-127, 128, size=(ep_sz, t_loc, hidden), dtype=np.int8)
                        sc_f32 = rng.uniform(0.01, 0.25, size=(ep_sz, t_loc, 1)).astype(np.float32)
                        sc_bf16 = jnp.asarray(sc_f32, dtype=jnp.bfloat16)
                        ref_5d = np.asarray(
                            (jnp.asarray(i8_np, dtype=jnp.bfloat16) * sc_bf16).reshape(
                                ep_sz, t_loc, hidden // 128, 128
                            )
                        ).view(np.uint16)

                        if packed_sc:
                            sc_u16 = lax.bitcast_convert_type(sc_bf16, jnp.uint16).astype(jnp.int32)
                            ps_np = np.concatenate(
                                [
                                    np.broadcast_to(np.asarray((sc_u16 & 0xFF).astype(jnp.int8)), (ep_sz, t_loc, 64)),
                                    np.broadcast_to(np.asarray(((sc_u16 >> 8) & 0xFF).astype(jnp.int8)), (ep_sz, t_loc, 64)),
                                ],
                                axis=-1,
                            )
                            in_arr = jnp.asarray(np.concatenate([i8_np, ps_np], axis=-1), dtype=jnp.int8)
                            a0, a1 = in_arr[:, :half_tok, :], in_arr[:, half_tok:, :]
                            s0 = s1 = None
                        else:
                            in_arr = jnp.asarray(i8_np, dtype=jnp.int8)
                            a0, a1 = in_arr[:, :half_tok, :], in_arr[:, half_tok:, :]
                            sc_2d = sc_bf16[:, :, 0]
                            s0, s1 = sc_2d[:, :half_tok], sc_2d[:, half_tok:]

                        buf0 = dequant_half_gmm_layout(a0, s0, None, zero_spill_256=zs256)
                        buf01 = dequant_half_gmm_layout(a1, s1, buf0, zero_spill_256=zs256)
                        got_5d = np.asarray(
                            buf01.reshape(ep_sz, t_loc, hidden // 128, 128)
                        ).view(np.uint16)
                        neq = int(np.count_nonzero(got_5d != ref_5d))
                        self.assertEqual(neq, 0, f"neq={neq}")
                        del buf0, buf01
                        jax.clear_caches()
                        gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()

    def test_dequant_half_tpu7x_aot_lowering(self) -> None:
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_b2 import (
            dequant_half_gmm_layout,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
        try:
            with (
                mock.patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
            ):
                for half_tok in (512, 768, 1024, 1536, 2048):
                    with self.subTest(half_tok=half_tok):
                        low = jax.jit(
                            lambda a0, a1: dequant_half_gmm_layout(
                                a1, None, dequant_half_gmm_layout(a0, None, None)
                            )
                        ).trace(
                            jax.ShapeDtypeStruct((8, half_tok, 4224), jnp.int8, sharding=shd0),
                            jax.ShapeDtypeStruct((8, half_tok, 4224), jnp.int8, sharding=shd0),
                        ).lower(lowering_platforms=("tpu",))
                        hlo = low.as_text("stablehlo")
                        self.assertIn("dequant_half0_gmm_layout_psc", hlo)
                        self.assertIn("dequant_half1_gmm_layout_psc", hlo)
                        imem = int(
                            getattr(
                                low.compile().memory_analysis(),
                                "generated_code_size_in_bytes",
                                -1,
                            )
                        )
                        self.assertGreater(imem, 0)
                        del low
                        jax.clear_caches()
                        gc.collect()
        finally:
            jax.clear_caches()
            gc.collect()


if __name__ == "__main__":
    unittest.main()
