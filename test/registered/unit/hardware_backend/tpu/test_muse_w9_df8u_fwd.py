# SPDX-License-Identifier: Apache-2.0
"""Wave-9 k-pre-other tests for forwarding d_fp8_unpool from integration/eplb to pipeline."""

from __future__ import annotations

import ast
import builtins
import gc
import inspect
import os
import symtable
import unittest
from unittest.mock import patch

import jax
from jax.experimental import pallas as pl
from jax.experimental import topologies
from jax.experimental.pallas import tpu as pltpu
from jax.sharding import Mesh, PartitionSpec as P
import jax.numpy as jnp
import numpy as np


class TestMuseW9Df8uFwd(unittest.TestCase):
    def test_ast_compile_symtable_and_no_bare_env(self) -> None:
        """Verify integration.py and eplb.py compile with 0 unbound globals across all symtables."""
        from sglang_tpu.muse_prefill_kernels import eplb, integration

        built = set(dir(builtins)) | {
            "__name__", "__file__", "__doc__", "__package__", "__spec__", "__annotations__", "__class__"
        }
        for mod in (integration, eplb):
            src = inspect.getsource(mod)
            fp = inspect.getfile(mod)
            compile(ast.parse(src, filename=fp), fp, "exec")
            st = symtable.symtable(src, fp, "exec")
            mod_defs = {s.get_name() for s in st.get_symbols() if not s.is_free()}
            unbound: list[tuple[str, int, str]] = []

            def _walk(tbl: symtable.SymbolTable, outer: set[str]) -> None:
                loc = {s.get_name() for s in tbl.get_symbols() if not s.is_free() and not s.is_global()}
                defs = outer | loc
                for sym in tbl.get_symbols():
                    if (
                        (sym.is_free() or sym.is_global())
                        and sym.get_name() not in defs
                        and sym.get_name() not in built
                        and sym.is_referenced()
                    ):
                        unbound.append((tbl.get_name(), tbl.get_lineno(), sym.get_name()))
                for ch in tbl.get_children():
                    _walk(ch, defs)

            for ch in st.get_children():
                _walk(ch, mod_defs)
            self.assertEqual(unbound, [], f"Unbound globals in {fp}: {unbound}")

    def test_integration_and_eplb_forward_d_fp8_unpool(self) -> None:
        """Verify integration._ops and eplb.build_eplb_moe_op forward d_fp8_unpool accurately."""
        import sglang_tpu.pallas_jax_op as _pjo
        from sglang_tpu.muse_prefill_kernels import eplb, integration
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        seen_kwargs: list[dict] = []
        captured_fns: dict[str, object] = {}

        def _spy_fused(*args, **kwargs):
            seen_kwargs.append(dict(kwargs))
            t_loc = int(args[0].shape[0])
            h_dim = int(args[0].shape[1])
            rows0 = int(kwargs.get("next_in_gather_rows") or 0)
            new_s = jnp.zeros((t_loc, h_dim), jnp.float32)
            raw_ids = jnp.zeros((t_loc, 8), jnp.uint8)
            tk_w = jnp.zeros((t_loc, 8), jnp.bfloat16)
            if rows0:
                next_rest = jnp.zeros((t_loc - rows0, h_dim), jnp.float8_e4m3fn)
                gathered = jnp.zeros((8, rows0, h_dim), jnp.float8_e4m3fn)
                return new_s, next_rest, raw_ids, tk_w, gathered
            next_full = jnp.zeros((t_loc, h_dim), jnp.float8_e4m3fn)
            return new_s, next_full, raw_ids, tk_w

        def _spy_export(name, fn, *args, **kwargs):
            captured_fns[str(name)] = fn
            return object()

        _orig_export = _pjo.cpu_export_jax_op
        _ = _orig_export
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh = Mesh(np.array(topo.devices), ("model",))
        sh_m = jax.sharding.NamedSharding(mesh, P("model"))
        sd = jax.ShapeDtypeStruct
        jax_specs = (
            sd((8 * 1024, 8192), jnp.bfloat16, sharding=sh_m),
            sd((8 * 1024, 8192), jnp.bfloat16, sharding=sh_m),
            sd((8 * 8192,), jnp.float32, sharding=sh_m),
            sd((8 * 8192,), jnp.float32, sharding=sh_m),
            sd((8 * 8192,), jnp.float32, sharding=sh_m),
            sd((8 * 16384, 256), jnp.bfloat16, sharding=sh_m),
            sd((8 * 256,), jnp.float32, sharding=sh_m),
            sd((8 * 8192, 4096), jnp.float8_e4m3fn, sharding=sh_m),
            sd((8 * 4096,), jnp.float32, sharding=sh_m),
            sd((8 * 4096,), jnp.bfloat16, sharding=sh_m),
            sd((8 * 32, 4096, 8192), jnp.float8_e4m3fn, sharding=sh_m),
            sd((8 * 32, 4096, 4096), jnp.float8_e4m3fn, sharding=sh_m),
            sd((8 * 32, 8, 8192), jnp.float32, sharding=sh_m),
            sd((8 * 32, 8, 4096), jnp.float32, sharding=sh_m),
            sd((8 * 4096,), jnp.bfloat16, sharding=sh_m),
            sd((8 * 1,), jnp.int32, sharding=sh_m),
            sd((8 * 8192,), jnp.float32, sharding=sh_m),
            sd((8 * 8192,), jnp.float32, sharding=sh_m),
            sd((8 * 8192,), jnp.float32, sharding=sh_m),
            sd((8 * 8192,), jnp.float32, sharding=sh_m),
            sd((8 * 8192,), jnp.bfloat16, sharding=sh_m),
            sd((8 * 1,), jnp.int32, sharding=sh_m),
        )
        try:
            with (
                patch("sglang_tpu.moe.pallas.fused_moe_rs_op._get_mesh", return_value=mesh),
                patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
                patch("sglang_tpu.pallas_jax_op.cpu_export_jax_op", side_effect=_spy_export),
                patch.object(pipeline, "fused_moe_full_bridge_and_ffn", side_effect=_spy_fused),
                tpu_info_for_cpu_export(),
            ):
                for df8u_int, want_bool in ((4096, True), (0, False)):
                    integration._ops.cache_clear()
                    captured_fns.clear()
                    integration._ops(
                        16, 1, "v6", "v16", True, 1e-8,
                        a1_rpa_layout=True, router_hilo_pre=True, gmm_layout_deq=True,
                        fp8_layers=True, d_tok_tile=128, d_prepack_vecs=True,
                        d_fp8_unpool=df8u_int, a1_ag_under_d=True,
                    )
                    agd_keys = [
                        k for k in captured_fns
                        if "muse_prefill_moe" in k and "_agd" in k and "_4d_" not in k
                    ]
                    self.assertTrue(agd_keys, f"Missing moe_agd export in {list(captured_fns)}")
                    seen_kwargs.clear()
                    jax.jit(captured_fns[agd_keys[0]]).trace(*jax_specs)
                    self.assertTrue(seen_kwargs)
                    self.assertIs(seen_kwargs[-1]["d_fp8_unpool"], want_bool)

                    captured_fns.clear()
                    eplb.build_eplb_moe_op(
                        h_q_local=16, h_kv_local=1, fused_glue=True, eplb_mode="q_block",
                        eplb_calib=False, router_hilo_pre=True, d_tok_tile=128,
                        d_fp8_unpool=want_bool,
                        op_extra_tag=f"_df8utest_{df8u_int}",
                    )
                    eplb_keys = [k for k in captured_fns if f"_df8utest_{df8u_int}" in k]
                    self.assertTrue(eplb_keys, f"Missing eplb export in {list(captured_fns)}")
                    seen_kwargs.clear()
                    jax.jit(captured_fns[eplb_keys[0]]).trace(*jax_specs)
                    self.assertTrue(seen_kwargs)
                    self.assertIs(seen_kwargs[-1]["d_fp8_unpool"], want_bool)
        finally:
            integration._ops.cache_clear()
            jax.clear_caches()
            gc.collect()

    def test_unsplit_xor1_d_with_next_in_gather_0ulp_and_aot(self) -> None:
        """Verify _should_unsplit_d_with_next_in_gather + race-checked NaN Interpret 0-ULP + AOT."""
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
            _d_with_next_in_gather,
            _should_unsplit_d_with_next_in_gather,
        )
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        self.assertTrue(
            _should_unsplit_d_with_next_in_gather(
                ep_size=8, d_layout="4slab", d_tok_tile=128, d_fp8_unpool=True,
                d_coal=False, d_ik_ag=False, has_w4_wu=False, t_local=1024, next_in_gather_rows=256,
            )
        )
        self.assertFalse(
            _should_unsplit_d_with_next_in_gather(
                ep_size=8, d_layout="4slab", d_tok_tile=128, d_fp8_unpool=False,
                d_coal=False, d_ik_ag=False, has_w4_wu=False, t_local=1024, next_in_gather_rows=256,
            )
        )

        real_pc = pl.pallas_call

        def _interp(*args, **kwargs):
            kwargs["interpret"] = pltpu.InterpretParams(
                detect_races=True, uninitialized_memory="nan"
            )
            return real_pc(*args, **kwargs)

        tp, t_loc, topk, n2, lanes, h_dim, he_dim = 8, 256, 8, 32, 128, 8192, 4096
        rng = np.random.default_rng(20261217)
        try:
            with (
                patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_D_OPT": "4", "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096"}),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
                patch.object(pl, "pallas_call", _interp),
            ):
                mesh = Mesh(np.array(jax.devices("cpu")[:tp]), ("model",))
                out_sh = jax.device_put(
                    jnp.asarray(rng.normal(0.0, 0.4, (tp, t_loc * topk, n2, lanes)), jnp.bfloat16),
                    jax.sharding.NamedSharding(mesh, P("model")),
                )
                perms = []
                for _ in range(tp):
                    p_i = np.arange(t_loc * topk, dtype=np.int32)
                    rng.shuffle(p_i)
                    perms.append(p_i.reshape(t_loc, topk))
                inv_sh = jax.device_put(jnp.asarray(np.stack(perms), jnp.int32), jax.sharding.NamedSharding(mesh, P("model")))
                tw_sh = jax.device_put(jnp.asarray(rng.uniform(0.05, 0.3, (tp, t_loc, topk)), jnp.bfloat16), jax.sharding.NamedSharding(mesh, P("model")))
                sm_sh = jax.device_put(jnp.asarray(rng.normal(0.0, 0.8, (tp, t_loc, h_dim)), jnp.float32), jax.sharding.NamedSharding(mesh, P("model")))
                wu = jnp.asarray(rng.normal(0.0, 0.35, (he_dim, h_dim)), jnp.float8_e4m3fn)
                wusc = jnp.asarray(rng.uniform(0.01, 0.08, (h_dim,)), jnp.float32)
                pf = jnp.asarray(rng.normal(0.0, 0.1, (h_dim,)), jnp.float32)
                af = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
                bf = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
                ni = jnp.asarray(rng.normal(0.0, 0.1, (h_dim,)), jnp.float32)

                def _run(prefer_xor1: bool, split: bool):
                    def _body(o, ip, w, sm, *st):
                        return _d_with_next_in_gather(
                            d_fn=lambda *da, **dkw: kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                *da, tok_tile=128, fp8_unpool=True, emit_static_fp8_attn_in=True,
                                scrub_mxu_nan=False, stream_bf16=False, **dkw,
                            ),
                            d_args=(o.squeeze(0), ip.squeeze(0), w.squeeze(0), sm.squeeze(0), *st),
                            rows0=128, split=split, axis_name="model",
                            gather_static_fp8=True, prefer_unsplit_xor1=prefer_xor1,
                        )
                    return jax.shard_map(
                        _body, mesh=mesh,
                        in_specs=(P("model"),) * 4 + (P(),) * 6,
                        out_specs=(P("model"), P("model"), P("model")),
                        check_vma=False,
                    )(out_sh, inv_sh, tw_sh, sm_sh, wu, wusc, pf, af, bf, ni)

                ref_out = _run(False, True)
                got_out = _run(True, False)
                for r, g in zip(ref_out, got_out):
                    dt_u = jnp.uint32 if r.dtype == jnp.float32 else (jnp.uint16 if r.dtype == jnp.bfloat16 else jnp.uint8)
                    ru = np.asarray(jax.lax.bitcast_convert_type(r, dt_u))
                    gu = np.asarray(jax.lax.bitcast_convert_type(g, dt_u))
                    self.assertEqual(int(np.count_nonzero(ru != gu)), 0)

            topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh_tpu = Mesh(np.array(topo.devices), ("model",))
            sd = jax.ShapeDtypeStruct
            with (
                patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
                patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_D_OPT": "4", "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096"}),
                tpu_info_for_cpu_export(),
            ):
                def _aot_body(o, ip, w, sm, *st):
                    return _d_with_next_in_gather(
                        d_fn=lambda *da, **dkw: kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            *da, tok_tile=128, fp8_unpool=True, emit_static_fp8_attn_in=True,
                            scrub_mxu_nan=False, stream_bf16=False, **dkw,
                        ),
                        d_args=(o, ip, w, sm, *st),
                        rows0=256, split=True, axis_name="model",
                        gather_static_fp8=True, prefer_unsplit_xor1=True,
                    )
                sh_m = jax.sharding.NamedSharding(mesh_tpu, P("model"))
                sh_r = jax.sharding.NamedSharding(mesh_tpu, P())
                low = jax.jit(
                    jax.shard_map(
                        _aot_body, mesh=mesh_tpu,
                        in_specs=(P("model"),) * 4 + (P(),) * 6,
                        out_specs=(P("model"), P("model"), P("model")),
                        check_vma=False,
                    )
                ).trace(
                    sd((tp * 1024 * topk, n2, lanes), jnp.bfloat16, sharding=sh_m),
                    sd((tp * 1024, topk), jnp.int32, sharding=sh_m),
                    sd((tp * 1024, topk), jnp.bfloat16, sharding=sh_m),
                    sd((tp * 1024, h_dim), jnp.float32, sharding=sh_m),
                    sd((he_dim, h_dim), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((h_dim,), jnp.float32, sharding=sh_r),
                    sd((h_dim,), jnp.float32, sharding=sh_r),
                    sd((h_dim,), jnp.float32, sharding=sh_r),
                    sd((h_dim,), jnp.float32, sharding=sh_r),
                    sd((h_dim,), jnp.float32, sharding=sh_r),
                ).lower(lowering_platforms=("tpu",))
                imem = int(getattr(low.compile().memory_analysis(), "generated_code_size_in_bytes", -1))
                self.assertGreater(imem, 0)
        finally:
            jax.clear_caches()
            gc.collect()


if __name__ == "__main__":
    unittest.main()
