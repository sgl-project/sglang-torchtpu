# SPDX-License-Identifier: Apache-2.0
"""Wave-9 tests for A3 xor_a2a_gate_wo sub_n=512 tiling (0-ULP)."""

from __future__ import annotations

import gc
import unittest

import jax
from jax import lax
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np


class TestMuseW9A3SubN512(unittest.TestCase):
    def test_a3_sub_n512_interpret_0ulp(self) -> None:
        from sglang_tpu.kernels.xor1_bridge_all_gather import (
            pallas_ulysses_xor_a2a_gate_wo,
        )

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 16)
        ip_eager = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )
        rng = np.random.default_rng(20261217)
        for tp_i, ck_i, q_loc_i, n_dim_i in (
            (8, 512, 1024, 2048),
            (8, 1024, 1024, 2048),
            (8, 3072, 1024, 1024),
            (16, 1024, 512, 2048),
        ):
            mesh_cpu = Mesh(np.array(devs[:tp_i]), ("model",))
            q3_i = jnp.asarray(
                rng.standard_normal((tp_i, tp_i, ck_i, q_loc_i)) * 0.5,
                jnp.float8_e4m3fn,
            )
            g_i = jnp.asarray(
                rng.standard_normal((tp_i, ck_i, tp_i * q_loc_i)) * 0.4,
                jnp.bfloat16,
            )
            w_i = jnp.asarray(
                rng.standard_normal((tp_i, tp_i * q_loc_i, n_dim_i)) * 0.05,
                jnp.float8_e4m3fn,
            )
            ws_i = jnp.asarray(rng.uniform(0.5, 1.5, (tp_i, 1, n_dim_i)), jnp.float32)

            def _cmp(q_b, g_b, w_b, ws_b, _tp=tp_i, _ck=ck_i, _ql=q_loc_i, _nd=n_dim_i):
                q3, gk, wo, wsc = q_b[0], g_b[0], w_b[0], ws_b[0]
                got = pallas_ulysses_xor_a2a_gate_wo(
                    q3, gk, wo, wsc, tp_axis="model", act_scale=1.0 / 32.0, interpret=ip_eager
                )
                attn_3d = lax.all_to_all(
                    q3, "model", split_axis=0, concat_axis=0, tiled=True
                ).reshape(_tp, _ck, _ql)
                me = lax.axis_index("model").astype(jnp.int32)
                if _tp == 16:
                    d_pair = jnp.where(
                        (me & jnp.int32(1)) == jnp.int32(0),
                        jnp.asarray((0, 2, 4, 8, 6, 10, 12, 14), jnp.int32),
                        jnp.asarray((0, 2, 8, 4, 10, 6, 12, 14), jnp.int32),
                    )

                    def _pair_body(s, acc):
                        p0 = lax.bitwise_xor(me, d_pair[s])
                        k_off = lax.bitwise_and(p0, jnp.int32(-2)) * _ql
                        peer_even = lax.bitwise_and(p0, jnp.int32(-2))
                        peer_odd = peer_even + jnp.int32(1)
                        a_even = lax.dynamic_index_in_dim(attn_3d, peer_even, axis=0, keepdims=False)
                        a_odd = lax.dynamic_index_in_dim(attn_3d, peer_odd, axis=0, keepdims=False)
                        a_full = jnp.concatenate([a_even, a_odd], axis=1).astype(jnp.bfloat16)
                        g_sl = lax.dynamic_slice(gk, (0, k_off), (_ck, 2 * _ql))
                        w_sl = lax.dynamic_slice(wo, (k_off, 0), (2 * _ql, _nd))
                        gs = jax.nn.sigmoid(g_sl.astype(jnp.float32)).astype(jnp.bfloat16)
                        qp = jnp.clip(
                            (gs * a_full).astype(jnp.float32), -448.0, 448.0
                        ).astype(jnp.float8_e4m3fn)
                        return acc + jnp.dot(qp, w_sl, preferred_element_type=jnp.float32)

                    acc_ref = lax.fori_loop(0, 8, _pair_body, jnp.zeros((_ck, _nd), jnp.float32))
                else:
                    d_ord = jnp.asarray((0, 1, 2, 4, 3, 5, 6, 7), jnp.int32)

                    def _hop_body(s, acc):
                        peer = lax.bitwise_xor(me, d_ord[s])
                        k_off = peer * _ql
                        g_sl = lax.dynamic_slice(gk, (0, k_off), (_ck, _ql))
                        a_sl = lax.dynamic_index_in_dim(attn_3d, peer, axis=0, keepdims=False)
                        w_sl = lax.dynamic_slice(wo, (k_off, 0), (_ql, _nd))
                        gs = jax.nn.sigmoid(g_sl.astype(jnp.float32)).astype(jnp.bfloat16)
                        qp = jnp.clip(
                            (gs * a_sl.astype(jnp.bfloat16)).astype(jnp.float32), -448.0, 448.0
                        ).astype(jnp.float8_e4m3fn)
                        return acc + jnp.dot(qp, w_sl, preferred_element_type=jnp.float32)

                    acc_ref = lax.fori_loop(0, 8, _hop_body, jnp.zeros((_ck, _nd), jnp.float32))
                ref = (acc_ref * (wsc * jnp.float32(1.0 / 32.0))).astype(jnp.bfloat16)
                return ref[None], got[None]

            with jax.default_device(devs[0]):
                ref_o, got_o = jax.block_until_ready(
                    jax.shard_map(
                        _cmp,
                        mesh=mesh_cpu,
                        in_specs=(P("model"),) * 4,
                        out_specs=(P("model"),) * 2,
                        check_vma=False,
                    )(q3_i, g_i, w_i, ws_i)
                )
                np.testing.assert_array_equal(
                    np.asarray(lax.bitcast_convert_type(got_o, jnp.uint16)),
                    np.asarray(lax.bitcast_convert_type(ref_o, jnp.uint16)),
                )

    def test_a3_sub_n512_tpu7x_aot(self) -> None:
        from unittest.mock import patch
        from sglang_tpu.kernels.xor1_bridge_all_gather import (
            pallas_ulysses_xor_a2a_gate_wo,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        devs = jax.devices("cpu")
        sd = jax.ShapeDtypeStruct
        with (
            patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            jax.default_device(devs[0]),
        ):
            for topo_name, tp_i, q_loc_i, ck_list in (
                ("tpu7x=2x2x1", 8, 1024, (1024, 3072)),
                ("tpu7x=2x2x2", 16, 512, (1024, 3072)),
            ):
                try:
                    topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                except Exception as exc:
                    self.skipTest(f"{topo_name} topology unavailable: {exc}")
                mesh_aot = Mesh(np.array(topo.devices).reshape(tp_i), ("model",))
                sh_m = NamedSharding(mesh_aot, P("model"))
                for ck_val in ck_list:
                    with jax.set_mesh(mesh_aot):
                        comp = (
                            jax.jit(
                                jax.shard_map(
                                    lambda q, g, w, ws: pallas_ulysses_xor_a2a_gate_wo(
                                        q[0], g[0], w[0], ws[0], tp_axis="model", act_scale=1.0 / 32.0
                                    )[None],
                                    mesh=mesh_aot,
                                    in_specs=(P("model"),) * 4,
                                    out_specs=P("model"),
                                    check_vma=False,
                                )
                            )
                            .trace(
                                sd((tp_i, tp_i, ck_val, q_loc_i), jnp.float8_e4m3fn, sharding=sh_m),
                                sd((tp_i, ck_val, 8192), jnp.bfloat16, sharding=sh_m),
                                sd((tp_i, 8192, 8192), jnp.float8_e4m3fn, sharding=sh_m),
                                sd((tp_i, 1, 8192), jnp.float32, sharding=sh_m),
                            )
                            .lower(lowering_platforms=("tpu",))
                            .compile()
                        )
                    imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
                    self.assertGreater(imem, 0)
                    self.assertLess(imem, 1_000_000, f"tp={tp_i} ck={ck_val} imem={imem}")
                    del comp
                    gc.collect()


if __name__ == "__main__":
    unittest.main()
