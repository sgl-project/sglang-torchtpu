# SPDX-License-Identifier: Apache-2.0
"""Wave-9 k-pre-other tests for dequant_single_gmm_layout_psc rt=2048/ts=256."""

from __future__ import annotations

import gc
import unittest
from unittest.mock import patch

import jax
from jax import lax
from jax.experimental import pallas as pl
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
import numpy as np


def _pack_i8_with_bf16_scale(
    rng: np.random.Generator, ep_sz: int, t_loc: int, hidden_sz: int
) -> tuple[jax.Array, np.ndarray]:
    i8_vals = rng.integers(-127, 128, size=(ep_sz, t_loc, hidden_sz), dtype=np.int8)
    sc_f32 = rng.uniform(0.01, 0.25, size=(ep_sz, t_loc, 1)).astype(np.float32)
    sc_bf16 = jnp.asarray(sc_f32, dtype=jnp.bfloat16)
    sc_u16 = lax.bitcast_convert_type(sc_bf16, jnp.uint16).astype(jnp.int32)
    lo_i8 = np.asarray((sc_u16 & 0xFF).astype(jnp.int8))
    hi_i8 = np.asarray(((sc_u16 >> 8) & 0xFF).astype(jnp.int8))
    ps_np = np.concatenate(
        [
            np.broadcast_to(lo_i8, (ep_sz, t_loc, 64)),
            np.broadcast_to(hi_i8, (ep_sz, t_loc, 64)),
        ],
        axis=-1,
    )
    packed = jnp.asarray(np.concatenate([i8_vals, ps_np], axis=-1), dtype=jnp.int8)
    ref_u16 = np.asarray(
        (jnp.asarray(i8_vals, dtype=jnp.bfloat16) * sc_bf16).reshape(
            ep_sz, t_loc, hidden_sz // 128, 128
        )
    ).view(np.uint16)
    return packed, ref_u16


class TestMuseW9DequantSingle(unittest.TestCase):
    def test_row_tile_selection_and_vmem_budget(self) -> None:
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_b2 import (
            _select_dequant_single_row_tile,
        )

        self.assertEqual(_select_dequant_single_row_tile(24576, 4224, 4096), 2048)
        self.assertEqual(_select_dequant_single_row_tile(16384, 4224, 4096), 2048)
        self.assertEqual(_select_dequant_single_row_tile(9216, 4224, 4096), 1536)
        self.assertEqual(_select_dequant_single_row_tile(8192, 4224, 4096), 2048)
        self.assertEqual(_select_dequant_single_row_tile(6144, 4224, 4096), 2048)
        self.assertEqual(_select_dequant_single_row_tile(1536, 4224, 4096), 1536)
        self.assertEqual(_select_dequant_single_row_tile(1024, 4224, 4096), 1024)
        self.assertEqual(_select_dequant_single_row_tile(64, 4224, 4096), 64)
        # Larger hidden sizes automatically respect the 52 MiB VMEM cap.
        self.assertEqual(_select_dequant_single_row_tile(16384, 8320, 8192), 1024)

    def test_dequant_single_0ulp_parity_interpret(self) -> None:
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_b2 import (
            dequant_single_gmm_layout,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        real_pc = pl.pallas_call

        def _interp(*args, **kwargs):
            kwargs["interpret"] = pltpu.InterpretParams(
                detect_races=True, uninitialized_memory="nan"
            )
            return real_pc(*args, **kwargs)

        rng = np.random.default_rng(20261217)
        shapes = (
            (4, 16, 1024),   # total_rows=64 (<128 fallback)
            (2, 384, 4096),  # total_rows=768 (rt=768, ts=128)
            (8, 128, 4096),  # total_rows=1024 (rt=1024, ts=256)
            (8, 192, 4096),  # total_rows=1536 (rt=1536, ts=256)
            (16, 128, 4096), # total_rows=2048 (rt=2048, ts=256)
        )
        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
                patch.object(pl, "pallas_call", _interp),
            ):
                for ep_sz, t_loc, hidden_sz in shapes:
                    packed, ref_u16 = _pack_i8_with_bf16_scale(
                        rng, ep_sz, t_loc, hidden_sz
                    )
                    got_u16 = np.asarray(dequant_single_gmm_layout(packed)).view(
                        np.uint16
                    )
                    neq = int(np.count_nonzero(got_u16 != ref_u16))
                    self.assertEqual(
                        neq,
                        0,
                        f"shape={(ep_sz, t_loc, hidden_sz)} neq={neq}",
                    )
        finally:
            jax.clear_caches()
            gc.collect()

    def test_dequant_single_tpu7x_aot_lowering(self) -> None:
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_b2 import (
            dequant_single_gmm_layout,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
        try:
            with (
                patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
            ):
                for ep_sz, t_loc, hidden_sz in (
                    (8, 128, 4096),
                    (8, 768, 4096),
                    (8, 1024, 4096),
                    (8, 1152, 4096),
                    (8, 2048, 4096),
                    (8, 3072, 4096),
                    (8, 3584, 4096),
                    (8, 4096, 4096),
                    (16, 128, 4096),
                    (16, 1024, 4096),
                ):
                    low = (
                        jax.jit(dequant_single_gmm_layout)
                        .trace(
                            jax.ShapeDtypeStruct(
                                (ep_sz, t_loc, hidden_sz + 128),
                                jnp.int8,
                                sharding=shd0,
                            )
                        )
                        .lower(lowering_platforms=("tpu",))
                    )
                    hlo = low.as_text("stablehlo")
                    self.assertIn("dequant_single_gmm_layout_psc", hlo)
                    self.assertNotIn("partition_id", hlo)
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
