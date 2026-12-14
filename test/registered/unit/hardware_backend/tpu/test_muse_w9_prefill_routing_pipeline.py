"""Tests for Wave-9 prefill pipeline routing fusion (w34)."""
from __future__ import annotations

import contextlib
import gc as py_gc
import os
from unittest import mock

import numpy as np
import pytest

from sglang_tpu.pallas_export import tpu_info_for_cpu_export


@contextlib.contextmanager
def _tpu7x_cpu_context(*, interpret: bool = False):
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    real_pallas_call = pl.pallas_call

    def _wrapped_pallas_call(*args, **kwargs):
        if interpret:
            kwargs["interpret"] = pltpu.InterpretParams()
        return real_pallas_call(*args, **kwargs)

    with (
        mock.patch(
            "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
            return_value="TPU v7",
        ),
        tpu_info_for_cpu_export(),
        mock.patch.object(
            pl, "pallas_call", _wrapped_pallas_call if interpret else real_pallas_call
        ),
        jax.default_device(jax.devices("cpu")[0]),
    ):
        yield


def test_w34_routing_pallas_bpm16_and_return_rank_cnts_parity() -> None:
    """Verify blks_per_macro=16 and return_rank_cnts=False bit-exact parity (0-ULP)."""
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        pallas_compact_local_packed_keys,
        pallas_fused_qblock_sortfree_route,
        pallas_local_inv_perm_and_counts,
        pallas_qblock_remap_virtual_ids,
    )

    eager_interp = pltpu.InterpretParams()
    rng = np.random.default_rng(20261209)

    try:
        with _tpu7x_cpu_context(interpret=False):
            ep = 16
            t_loc = 512
            n_base = 16
            n_rep = 6
            n_loc = n_base + n_rep
            tg = ep * t_loc
            probs = np.ones((ep * n_base,), dtype=np.float64)
            probs[:8] = 3.5
            probs /= probs.sum()
            g_np = rng.choice(ep * n_base, size=(tg, 8), p=probs).astype(np.uint8)
            vt_val = tg - 33
            me_val = 5

            from jax.experimental import pallas as pl

            real_pc = pl.pallas_call

            def _eager_pc(*args, **kwargs):
                kwargs["interpret"] = eager_interp
                return real_pc(*args, **kwargs)

            with mock.patch.object(pl, "pallas_call", _eager_pc):
                ug = jnp.asarray(g_np)
                ul = jnp.asarray(g_np[me_val * t_loc : (me_val + 1) * t_loc])
                go = jnp.int32(me_val * n_loc)
                me = jnp.int32(me_val)
                vt = jnp.array([vt_val], jnp.int32)

                g_rem, l_rem = pallas_qblock_remap_virtual_ids(
                    ug,
                    me,
                    ep_size=ep,
                    num_local_experts=n_loc,
                    num_base_local=n_base,
                    topk=8,
                    quantum=128,
                    valid_tokens=vt,
                )
                g_act = (jnp.arange(tg, dtype=jnp.int32)[:, None] < vt_val)
                sent_b = jnp.int32(ep * n_base)
                mg = jnp.where(g_act, ug.astype(jnp.int32), sent_b)
                g_ref, l_ref = pipeline.remap_zeroglue_virtual_ids(
                    mg,
                    me,
                    ep_size=ep,
                    num_local_experts=n_loc,
                    num_base_local=n_base,
                    mode="q_block",
                    quantum=128,
                )
                sent_e = jnp.int32(ep * n_loc)
                g_ref = jnp.where(g_act, g_ref, sent_e)
                l_act = (
                    me_val * t_loc + jnp.arange(t_loc, dtype=jnp.int32)
                )[:, None] < vt_val
                l_ref = jnp.where(l_act, l_ref, sent_e)
                np.testing.assert_array_equal(np.asarray(g_rem), np.asarray(g_ref))
                np.testing.assert_array_equal(np.asarray(l_rem), np.asarray(l_ref))

                inv_ref, gs_ref, gst_ref, trecv_ref, (o32_ref, omid_ref, flag_ref) = (
                    pallas_local_inv_perm_and_counts(
                        l_ref,
                        g_ref,
                        go,
                        me,
                        ep_size=ep,
                        num_local_experts=n_loc,
                        total_id_buckets=ep * n_loc + 1,
                        has_pad_sentinel=True,
                        zero_local_start=True,
                        emit_compact_keys=True,
                        compact_rotate_rs=True,
                        skip_sentinel_bucket=True,
                    )
                )

                fq_rk1 = pallas_fused_qblock_sortfree_route(
                    ug,
                    ul,
                    go,
                    me,
                    vt,
                    ep_size=ep,
                    num_local_experts=n_loc,
                    num_base_local=n_base,
                    topk=8,
                    quantum=128,
                    has_pad_sentinel=True,
                    zero_local_start=True,
                    native_pack=True,
                    compact_rotate_rs=True,
                    skip_sentinel_bucket=True,
                    return_rank_cnts=True,
                )
                fq_rk0 = pallas_fused_qblock_sortfree_route(
                    ug,
                    ul,
                    go,
                    me,
                    vt,
                    ep_size=ep,
                    num_local_experts=n_loc,
                    num_base_local=n_base,
                    topk=8,
                    quantum=128,
                    has_pad_sentinel=True,
                    zero_local_start=True,
                    native_pack=True,
                    compact_rotate_rs=True,
                    skip_sentinel_bucket=True,
                    return_rank_cnts=False,
                )
                for fq_out in (fq_rk1, fq_rk0):
                    inv_f, gs_f, gst_f, trecv_f, _rc_f, (o32_f, omid_f, flag_f) = fq_out
                    np.testing.assert_array_equal(
                        np.asarray(jnp.where(l_act, inv_f, 0)),
                        np.asarray(jnp.where(l_act, inv_ref, 0)),
                    )
                    np.testing.assert_array_equal(np.asarray(gs_f), np.asarray(gs_ref))
                    np.testing.assert_array_equal(np.asarray(gst_f), np.asarray(gst_ref))
                    assert int(trecv_f) == int(trecv_ref)
                    np.testing.assert_array_equal(np.asarray(o32_f), np.asarray(o32_ref))
                    np.testing.assert_array_equal(np.asarray(omid_f), np.asarray(omid_ref))
                    assert int(flag_f) == int(flag_ref)
                assert np.all(np.asarray(fq_rk0[4]) == 0)
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_w34_pipeline_routing_aot_contracts_and_guards() -> None:
    """Verify TPU7x AOT contracts for PR #2 routing fusion and EP=8/C16K guards."""
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline

    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
        "SGLANG_TPU_MUSE_KERNEL_SHORT_PREFILL_TILES": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP8_LAYERS": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_ROUTER_HILO_PRE": "1",
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER": "1",
        "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_MODE": "q_block",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
        "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_B1_B2_PREPACK": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_FP8_LHS": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_SINGLE_WRITE": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "auto",
        "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
        "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
        "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
        "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
        "SGLANG_TPU_MUSE_KERNEL_VECTORIZED_DEQUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_REBALANCE": "0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "131072",
    }

    sd = jax.ShapeDtypeStruct
    try:
        topo_8c = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        topo_4c = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
    except Exception as exc:
        pytest.skip(f"tpu7x AOT topology unavailable: {exc}")

    cases = [
        (topo_8c, 16, 22, 128, False, ["pallas_qblock_eplb_remap_tg2048_ep16_el22_nb64"], ["pallas_fused_qb_sf_"]),
        (topo_8c, 16, 22, 512, False, ["pallas_fused_qb_sf_tg8192_ep16_el22"], ["pallas_qblock_eplb_remap", "pallas_count_ranks"]),
        (topo_8c, 16, 24, 1024, False, ["pallas_fused_qb_sf_tg16384_ep16_el24"], ["pallas_qblock_eplb_remap", "pallas_count_ranks"]),
        (topo_8c, 16, 22, 2048, False, ["pallas_fused_qb_sf_tg32768_ep16_el22"], ["pallas_qblock_eplb_remap", "pallas_count_ranks"]),
        (topo_8c, 16, 24, 4096, True, ["pallas_fused_qb_sf_tg32768_ep16_el24"], ["pallas_qblock_eplb_remap", "pallas_count_ranks"]),
        (topo_8c, 16, 24, 8192, True, ["pallas_fused_qb_sf_tg32768_ep16_el24", "pallas_fused_qb_sf_tg49152_ep16_el24"], ["pallas_count_ranks"]),
        (topo_4c, 8, 36, 2048, False, ["pallas_qblock_eplb_remap_tg16384_ep8_el36"], ["pallas_fused_qb_sf_"]),
        (topo_4c, 8, 38, 8192, True, ["pallas_fused_qb_sf_tg32768_ep8_el38_o32r256"], ["pallas_count_ranks"]),
    ]

    try:
        with _tpu7x_cpu_context(interpret=False):
            for topo, ep, e_loc, t_loc, ccs, must_in, must_not in cases:
                mesh = Mesh(np.array(topo.devices).reshape(ep), ("model",))
                sh_r = NamedSharding(mesh, P())
                sh_m = NamedSharding(mesh, P("model"))
                sh_m0 = NamedSharding(mesh, P("model", None))
                specs = (
                    sd((ep * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                    sd((ep * t_loc, 8192), jnp.float32, sharding=sh_m0),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep * e_loc, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 8, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((ep * e_loc, 8, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep,), jnp.int32, sharding=sh_m),
                    sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((1,), jnp.int32, sharding=sh_r),
                )
                in_sp = (
                    P("model", None), P("model", None), *((P(),) * 8),
                    *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
                )

                def _run_loop(*a):
                    def _step(_, carry):
                        att_c, st_c = carry
                        ns, nai, _, _ = jax.shard_map(
                            lambda *x: pipeline.fused_moe_full_bridge_and_ffn(
                                *x[:22],
                                mesh=mesh,
                                router_mode="bf16_hilo_pre",
                                b2_layout="nstream",
                                b2_two_half=True,
                                b2_deq0_first=True,
                                hoist_routing=True,
                                d_layout="4slab",
                                d_tok_tile=128,
                                d_fp8_unpool=True,
                                d_emit_static_fp8_attn_in=True,
                                in_shard_map=True,
                                b2_deq0_new_buffer=True,
                                valid_tokens=x[22],
                                topk_prune_cfg=None,
                                eplb_mode="q_block",
                                causal_chunk_stream=ccs,
                                causal_chunk_spec=("1" if ccs else ""),
                            ),
                            mesh=mesh,
                            in_specs=in_sp,
                            out_specs=(P("model", None),) * 4,
                            check_vma=False,
                        )(att_c, st_c, *a[2:])
                        return (nai.astype(jnp.bfloat16) * jnp.bfloat16(0.03125), ns)

                    return lax.fori_loop(0, 2, _step, (a[0], a[1]))

                n_rep = e_loc - (16 if ep == 16 else 32)
                env_case = {
                    **base_env,
                    "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": (
                        "fused" if (ep == 16 and t_loc == 2048) else "auto"
                    ),
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS": str(n_rep),
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": ("1" if ccs else "0"),
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_SPEC": ("1" if ccs else ""),
                }
                with mock.patch.dict(os.environ, env_case):
                    comp = jax.jit(_run_loop).lower(*specs).compile()
                txt = comp.as_text()
                assert comp.memory_analysis().generated_code_size_in_bytes > 0
                for tag in must_in:
                    assert tag in txt, f"EP={ep} T={t_loc} ccs={ccs} missing {tag}"
                for tag in must_not:
                    assert tag not in txt, f"EP={ep} T={t_loc} ccs={ccs} unexpected {tag}"
                del comp
                jax.clear_caches()
                py_gc.collect()
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_w34_negative_guards_macro_align_topk_sortfree_and_fb_rep_cap() -> None:
    """Verify #17777/#17779 negative guards prevent AssertionError on non-macro, topk!=8, SF=0, rep>12."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline

    assert not pipeline._allow_fused_qblock_sortfree_route(
        1, sortfree_prefill=True, compact_local_sort=1, has_topk_prune=False,
        needs_moe_micro_chunk=False, eff_cm_pipe=False, ccs_ok=True,
        eplb_mode="q_block", num_local_experts=24, num_base_local=16,
        ep_size=16, t_tok=2560, topk=8, quantum=128, eff_hoist_routing=True,
    )
    assert not pipeline._allow_fused_qblock_sortfree_route(
        1, sortfree_prefill=True, compact_local_sort=1, has_topk_prune=False,
        needs_moe_micro_chunk=False, eff_cm_pipe=False, ccs_ok=True,
        eplb_mode="q_block", num_local_experts=24, num_base_local=16,
        ep_size=16, t_tok=3840, topk=8, quantum=128, eff_hoist_routing=True,
    )
    assert not pipeline._allow_fused_qblock_sortfree_route(
        1, sortfree_prefill=True, compact_local_sort=1, has_topk_prune=False,
        needs_moe_micro_chunk=False, eff_cm_pipe=False, ccs_ok=True,
        eplb_mode="q_block", num_local_experts=24, num_base_local=16,
        ep_size=16, t_tok=2048, topk=4, quantum=128, eff_hoist_routing=True,
    )
    assert not pipeline._allow_fused_qblock_sortfree_route(
        1, sortfree_prefill=False, compact_local_sort=1, has_topk_prune=False,
        needs_moe_micro_chunk=False, eff_cm_pipe=False, ccs_ok=True,
        eplb_mode="q_block", num_local_experts=24, num_base_local=16,
        ep_size=16, t_tok=2048, topk=8, quantum=128, eff_hoist_routing=True,
    )
    assert not pipeline._allow_fused_qblock_sortfree_route(
        1, sortfree_prefill=True, compact_local_sort=0, has_topk_prune=False,
        needs_moe_micro_chunk=False, eff_cm_pipe=False, ccs_ok=True,
        eplb_mode="q_block", num_local_experts=24, num_base_local=16,
        ep_size=16, t_tok=2048, topk=8, quantum=128, eff_hoist_routing=True,
    )
    assert not pipeline._allow_fused_qblock_sortfree_route(
        1, sortfree_prefill=True, compact_local_sort=1, has_topk_prune=False,
        needs_moe_micro_chunk=False, eff_cm_pipe=False, ccs_ok=True,
        eplb_mode="q_block", num_local_experts=30, num_base_local=16,
        ep_size=16, t_tok=6144, topk=8, quantum=128, eff_hoist_routing=True,
        check_smem_fb_rep_cap=True,
    )

    try:
        topo_8c = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
    except Exception as exc:
        pytest.skip(f"tpu7x AOT topology unavailable: {exc}")

    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
        "SGLANG_TPU_MUSE_KERNEL_SHORT_PREFILL_TILES": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP8_LAYERS": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_ROUTER_HILO_PRE": "1",
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER": "1",
        "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_MODE": "q_block",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS": "8",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
        "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_B1_B2_PREPACK": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_FP8_LHS": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_SINGLE_WRITE": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "auto",
        "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
        "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
        "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
        "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
        "SGLANG_TPU_MUSE_KERNEL_VECTORIZED_DEQUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_REBALANCE": "0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "131072",
    }
    sd = jax.ShapeDtypeStruct
    mesh = Mesh(np.array(topo_8c.devices).reshape(16), ("model",))
    sh_r, sh_m, sh_m0 = NamedSharding(mesh, P()), NamedSharding(mesh, P("model")), NamedSharding(mesh, P("model", None))
    in_sp = (
        P("model", None), P("model", None), *((P(),) * 8),
        *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
    )

    guard_cases = [
        (2560, 8, False, {}),
        (2048, 4, False, {}),
        (2048, 8, False, {"SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "0"}),
        (4096, 8, True, {"SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "0"}),
    ]
    try:
        with _tpu7x_cpu_context(interpret=False):
            for t_loc, tk, ccs, ov_env in guard_cases:
                e_loc = 24
                wr_shape = (8192, 256) if tk == 8 else (8192, 256)
                specs = (
                    sd((16 * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                    sd((16 * t_loc, 8192), jnp.float32, sharding=sh_m0),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd(wr_shape, jnp.bfloat16, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((16 * e_loc, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((16 * e_loc, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((16 * e_loc, 8, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((16 * e_loc, 8, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((16,), jnp.int32, sharding=sh_m),
                    sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((1,), jnp.int32, sharding=sh_r),
                )
                env_c = {
                    **base_env,
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": ("1" if ccs else "0"),
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_SPEC": ("1" if ccs else ""),
                    **ov_env,
                }
                with mock.patch.dict(os.environ, env_c):
                    comp = jax.jit(
                        jax.shard_map(
                            lambda *x: pipeline.fused_moe_full_bridge_and_ffn(
                                *x[:22],
                                mesh=mesh,
                                router_mode="bf16_hilo_pre",
                                b2_layout="nstream",
                                b2_two_half=True,
                                b2_deq0_first=True,
                                hoist_routing=True,
                                d_layout="4slab",
                                d_tok_tile=128,
                                d_fp8_unpool=True,
                                d_emit_static_fp8_attn_in=True,
                                in_shard_map=True,
                                b2_deq0_new_buffer=True,
                                topk=tk,
                                valid_tokens=x[22],
                                topk_prune_cfg=None,
                                eplb_mode="q_block",
                                causal_chunk_stream=ccs,
                                causal_chunk_spec=("1" if ccs else ""),
                            ),
                            mesh=mesh,
                            in_specs=in_sp,
                            out_specs=(P("model", None),) * 4,
                            check_vma=False,
                        )
                    ).lower(*specs).compile()
                txt = comp.as_text()
                assert "pallas_fused_qb_sf_" not in txt, f"Unexpected pallas_fused_qb_sf_ for t={t_loc} topk={tk} ov={ov_env}"
                del comp
                jax.clear_caches()
                py_gc.collect()
            topo_4c = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh4 = Mesh(np.array(topo_4c.devices).reshape(8), ("model",))
            sh4_r, sh4_m, sh4_m0 = NamedSharding(mesh4, P()), NamedSharding(mesh4, P("model")), NamedSharding(mesh4, P("model", None))
            specs4 = (
                sd((8 * 2048, 8192), jnp.bfloat16, sharding=sh4_m0),
                sd((8 * 2048, 8192), jnp.float32, sharding=sh4_m0),
                sd((8192,), jnp.float32, sharding=sh4_r),
                sd((8192,), jnp.float32, sharding=sh4_r),
                sd((8192,), jnp.bfloat16, sharding=sh4_r),
                sd((8192, 256), jnp.bfloat16, sharding=sh4_r),
                sd((256,), jnp.float32, sharding=sh4_r),
                sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh4_r),
                sd((4096,), jnp.float32, sharding=sh4_r),
                sd((4096,), jnp.bfloat16, sharding=sh4_r),
                sd((8 * 36, 4096, 8192), jnp.float4_e2m1fn, sharding=sh4_m),
                sd((8 * 36, 4096, 4096), jnp.float4_e2m1fn, sharding=sh4_m),
                sd((8 * 36, 8, 8192), jnp.bfloat16, sharding=sh4_m),
                sd((8 * 36, 8, 4096), jnp.bfloat16, sharding=sh4_m),
                sd((4096,), jnp.bfloat16, sharding=sh4_r),
                sd((8,), jnp.int32, sharding=sh4_m),
                sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh4_r),
                sd((8192,), jnp.float32, sharding=sh4_r),
                sd((8192,), jnp.bfloat16, sharding=sh4_r),
                sd((8192,), jnp.float32, sharding=sh4_r),
                sd((8192,), jnp.float32, sharding=sh4_r),
                sd((8192,), jnp.bfloat16, sharding=sh4_r),
                sd((1,), jnp.int32, sharding=sh4_r),
            )
            with mock.patch.dict(os.environ, {**base_env, "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS": "4", "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "0", "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_SPEC": ""}):
                comp4 = jax.jit(
                    jax.shard_map(
                        lambda *x: pipeline.fused_moe_full_bridge_and_ffn(
                            *x[:22],
                            mesh=mesh4,
                            router_mode="bf16_hilo_pre",
                            b2_layout="nstream",
                            b2_two_half=True,
                            b2_deq0_first=True,
                            hoist_routing=True,
                            d_layout="4slab",
                            d_tok_tile=128,
                            d_fp8_unpool=True,
                            d_emit_static_fp8_attn_in=True,
                            in_shard_map=True,
                            b2_deq0_new_buffer=True,
                            topk=4,
                            valid_tokens=x[22],
                            topk_prune_cfg=None,
                            eplb_mode="q_block",
                            causal_chunk_stream=False,
                            causal_chunk_spec="",
                        ),
                        mesh=mesh4,
                        in_specs=in_sp,
                        out_specs=(P("model", None),) * 4,
                        check_vma=False,
                    )
                ).lower(*specs4).compile()
            assert "pallas_fused_qb_sf_" not in comp4.as_text()
            del comp4
            jax.clear_caches()
            py_gc.collect()
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_w35_compact_bitonic_pad_lowreg_and_1k_c16k_parity() -> None:
    """Verify w35 bitonic pad_out_len/lowreg, 1K qblock remap, and allow_t1024 guards."""
    import jax
    import jax.numpy as jnp
    from jax import export
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.kernels.xor1_bridge_all_gather import (
        pallas_bitonic_sort_decode_compact_keys,
    )
    from sglang_tpu.muse_prefill_kernels.eplb import remap_zeroglue_virtual_ids
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        pallas_qblock_remap_virtual_ids,
    )

    assert not pipeline._allow_fused_qblock_sortfree_route(
        1, sortfree_prefill=True, compact_local_sort=1, has_topk_prune=False,
        needs_moe_micro_chunk=False, eff_cm_pipe=False, ccs_ok=True,
        eplb_mode="q_block", num_local_experts=22, num_base_local=16,
        ep_size=16, t_tok=1024, topk=8, quantum=128, eff_hoist_routing=True,
        allow_t1024=False,
    )
    assert pipeline._allow_fused_qblock_sortfree_route(
        1, sortfree_prefill=True, compact_local_sort=1, has_topk_prune=False,
        needs_moe_micro_chunk=False, eff_cm_pipe=False, ccs_ok=True,
        eplb_mode="q_block", num_local_experts=24, num_base_local=16,
        ep_size=16, t_tok=1024, topk=8, quantum=128, eff_hoist_routing=True,
        allow_t1024=True,
    )
    assert not pipeline._allow_fused_qblock_sortfree_route(
        1, sortfree_prefill=True, compact_local_sort=1, has_topk_prune=False,
        needs_moe_micro_chunk=False, eff_cm_pipe=False, ccs_ok=True,
        eplb_mode="q_block", num_local_experts=24, num_base_local=16,
        ep_size=16, t_tok=1024, topk=4, quantum=128, eff_hoist_routing=True,
        allow_t1024=True,
    )

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(2026120935)
    try:
        with jax.default_device(jax.devices("cpu")[0]):
            for n_keys, pad_len, lowreg, rot in (
                (16384, 65536, True, True),
                (16384, 131072, True, False),
                (32768, 262144, False, True),
                (32768, 65536, True, True),
            ):
                tg, cs, ep, e_loc, me_py = (16 * 1024, 1024, 16, 22, 5)
                tok_bits = max(1, (tg - 1).bit_length())
                tok_mask = (1 << tok_bits) - 1
                sentinel = e_loc << tok_bits
                n_val = int(n_keys * 0.7)
                keys = np.concatenate([
                    ((rng.integers(0, e_loc, size=n_val, dtype=np.int32) << tok_bits)
                     | rng.integers(0, tg, size=n_val, dtype=np.int32)),
                    np.full(n_keys - n_val, sentinel, dtype=np.int32),
                ])
                rng.shuffle(keys)
                got = pallas_bitonic_sort_decode_compact_keys(
                    jnp.asarray(keys), jnp.int32(me_py),
                    num_tokens=tg, chunk_size=cs, ep_size=ep, num_local_experts=e_loc,
                    rotate_rs=rot, pad_out_len=pad_len, lowreg=lowreg, interpret=eager_interp,
                )
                sk = np.sort(keys)
                if not rot:
                    ref_head = (sk & tok_mask).astype(np.int32)
                else:
                    rt = sk & tok_mask
                    ref_head = np.where(
                        sk < sentinel, ((rt // cs + me_py + 1) % ep) * cs + (rt % cs), 0
                    ).astype(np.int32)
                ref = np.pad(ref_head, (0, max(0, pad_len - n_keys)))
                np.testing.assert_array_equal(np.asarray(got), ref)

            g_1k = rng.integers(0, 16 * 16, size=(16 * 128, 8), dtype=np.uint8)
            vt_1k = jnp.array([16 * 128 - 17], jnp.int32)
            me_1k = jnp.int32(4)
            real_pc = pl.pallas_call
            with mock.patch.object(
                pl, "pallas_call", lambda *a, **kw: real_pc(*a, **{**kw, "interpret": pltpu.InterpretParams()})
            ):
                got_g, got_l = pallas_qblock_remap_virtual_ids(
                    jnp.asarray(g_1k), me_1k, ep_size=16, num_local_experts=22,
                    num_base_local=16, topk=8, quantum=128, valid_tokens=vt_1k,
                )
                g_act = jnp.arange(16 * 128, dtype=jnp.int32)[:, None] < vt_1k[0]
                g_m = jnp.where(g_act, jnp.asarray(g_1k, jnp.int32), jnp.int32(16 * 16))
                l_m = jax.lax.dynamic_slice_in_dim(g_m, me_1k * 128, 128, axis=0)
                ref_g, ref_l = remap_zeroglue_virtual_ids(
                    g_m, me_1k, ep_size=16, num_local_experts=22, num_base_local=16, mode="q_block", quantum=128,
                )
                ref_l = jax.lax.dynamic_slice_in_dim(ref_g, me_1k * 128, 128, axis=0)
                np.testing.assert_array_equal(np.asarray(got_g), np.asarray(ref_g))
                np.testing.assert_array_equal(np.asarray(got_l), np.asarray(ref_l))

        topo_8c = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        shd0 = jax.sharding.SingleDeviceSharding(topo_8c.devices[0])
        with _tpu7x_cpu_context(interpret=False):
            exp = export.export(
                jax.jit(
                    lambda x, me: pallas_bitonic_sort_decode_compact_keys(
                        x, me, num_tokens=16384, chunk_size=1024, ep_size=16,
                        num_local_experts=24, rotate_rs=True, pad_out_len=131072, lowreg=True,
                    )
                ),
                platforms=("tpu",),
            )(
                jax.ShapeDtypeStruct((16384,), jnp.int32, sharding=shd0),
                jax.ShapeDtypeStruct((), jnp.int32, sharding=shd0),
            )
            assert "stablehlo.scatter" not in exp.mlir_module()
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_w36_o256_ep8_8k_bitonic_stagea_and_xor1_u8_c16k() -> None:
    """Verify w36 O256 direct_out32 (EP=16 1024), EP=8 8K QBSF bitonic+fast_b parity, and XOR1_U8 C16K."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        _compact_keys_cfg,
        pallas_fused_qblock_sortfree_route,
    )

    cfg16 = _compact_keys_cfg(
        t_global=16384, topk=8, ep_size=16, num_local_experts=24
    )
    assert cfg16["out32_rows"] == 256
    assert cfg16["r_keep1"] == 32
    assert cfg16["direct_out32"] is True
    cfg8 = _compact_keys_cfg(
        t_global=16384, topk=8, ep_size=8, num_local_experts=34
    )
    assert cfg8["out32_rows"] == 256
    assert cfg8["direct_out32"] is False

    assert not pipeline._allow_fused_qblock_sortfree_route(
        1, sortfree_prefill=True, compact_local_sort=1, has_topk_prune=False,
        needs_moe_micro_chunk=False, eff_cm_pipe=False, ccs_ok=True,
        eplb_mode="q_block", num_local_experts=38, num_base_local=32,
        ep_size=8, t_tok=1024, topk=8, quantum=128, eff_hoist_routing=True,
        allow_t1024=True, allow_ep8_t1024=False,
    )
    assert pipeline._allow_fused_qblock_sortfree_route(
        1, sortfree_prefill=True, compact_local_sort=1, has_topk_prune=False,
        needs_moe_micro_chunk=False, eff_cm_pipe=False, ccs_ok=True,
        eplb_mode="q_block", num_local_experts=38, num_base_local=32,
        ep_size=8, t_tok=1024, topk=8, quantum=128, eff_hoist_routing=True,
        allow_t1024=True, allow_ep8_t1024=True,
    )
    assert pipeline._allow_fused_qblock_sortfree_route(
        1, sortfree_prefill=True, compact_local_sort=1, has_topk_prune=False,
        needs_moe_micro_chunk=False, eff_cm_pipe=False, ccs_ok=True,
        eplb_mode="q_block", num_local_experts=36, num_base_local=32,
        ep_size=8, t_tok=2048, topk=8, quantum=128, eff_hoist_routing=True,
        allow_t1024=True, allow_ep8_t1024=True,
    )
    assert not pipeline._allow_fused_qblock_sortfree_route(
        1, sortfree_prefill=True, compact_local_sort=1, has_topk_prune=False,
        needs_moe_micro_chunk=False, eff_cm_pipe=False, ccs_ok=True,
        eplb_mode="q_block", num_local_experts=36, num_base_local=32,
        ep_size=8, t_tok=3072, topk=8, quantum=128, eff_hoist_routing=True,
        allow_t1024=True, allow_ep8_t1024=True,
    )

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(2026120936)
    try:
        with jax.default_device(jax.devices("cpu")[0]):
            for ep_sz, nb, nr, tl in (
                (16, 16, 8, 1024),
                (8, 32, 4, 1024),
                (8, 32, 6, 1024),
                (8, 32, 8, 1024),
            ):
                nl = nb + nr
                tg = ep_sz * tl
                ug = jnp.asarray(rng.integers(0, ep_sz * nb, size=(tg, 8), dtype=np.uint8))
                me = jnp.int32(3)
                go = me * jnp.int32(nl)
                ul = ug[int(me) * tl : (int(me) + 1) * tl]
                vt = jnp.array([tg - 25], jnp.int32)
                ref = pallas_fused_qblock_sortfree_route(
                    ug, ul, go, me, vt,
                    ep_size=ep_sz, num_local_experts=nl, num_base_local=nb,
                    topk=8, quantum=128, has_pad_sentinel=True, zero_local_start=True,
                    native_pack=True, compact_rotate_rs=True, skip_sentinel_bucket=True,
                    return_rank_cnts=False, interpret=eager_interp,
                )
                got = pallas_fused_qblock_sortfree_route(
                    ug, ul, go, me, vt,
                    ep_size=ep_sz, num_local_experts=nl, num_base_local=nb,
                    topk=8, quantum=128, has_pad_sentinel=True, zero_local_start=True,
                    native_pack=True, compact_rotate_rs=True, skip_sentinel_bucket=True,
                    return_rank_cnts=False, bitonic_stage_a=True, fast_stage_b=True,
                    interpret=eager_interp,
                )
                np.testing.assert_array_equal(np.asarray(got[0]), np.asarray(ref[0]))
                np.testing.assert_array_equal(np.asarray(got[1]), np.asarray(ref[1]))
                np.testing.assert_array_equal(np.asarray(got[2]), np.asarray(ref[2]))
                assert int(got[3]) == int(ref[3])
                np.testing.assert_array_equal(np.asarray(got[5][0]), np.asarray(ref[5][0]))
                assert int(got[5][2]) == int(ref[5][2])

        topo_8c = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        topo_4c = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        sd = jax.ShapeDtypeStruct
        base_env = {
            "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
            "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
            "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
            "SGLANG_TPU_MUSE_KERNEL_SHORT_PREFILL_TILES": "1",
            "SGLANG_TPU_MUSE_KERNEL_FP8_LAYERS": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_ROUTER_HILO_PRE": "1",
            "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
            "SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER": "1",
            "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_MODE": "q_block",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
            "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_B1_B2_PREPACK": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_FP8_LHS": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_SINGLE_WRITE": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "auto",
            "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
            "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
            "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
            "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
            "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
            "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
            "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
            "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
            "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
            "SGLANG_TPU_MUSE_KERNEL_VECTORIZED_DEQUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_REBALANCE": "0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "131072",
        }
        in_sp = (
            P("model", None), P("model", None), *((P(),) * 8),
            *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
        )
        with _tpu7x_cpu_context(interpret=False):
            for topo, ep, e_loc, t_loc, ccs, must_in in (
                (topo_8c, 16, 24, 1024, False, ["pallas_fused_qb_sf_tg16384_ep16_el24_o32r256", "ag_1stage_hh_tp16_64x128_uint8"]),
                (topo_4c, 8, 38, 1024, True, ["pallas_fused_qb_sf_tg8192_ep8_el38_o32r128"]),
            ):
                mesh = Mesh(np.array(topo.devices).reshape(ep), ("model",))
                sh_r, sh_m, sh_m0 = NamedSharding(mesh, P()), NamedSharding(mesh, P("model")), NamedSharding(mesh, P("model", None))
                specs = (
                    sd((ep * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                    sd((ep * t_loc, 8192), jnp.float32, sharding=sh_m0),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep * e_loc, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 8, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((ep * e_loc, 8, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep,), jnp.int32, sharding=sh_m),
                    sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((1,), jnp.int32, sharding=sh_r),
                )
                n_rep = e_loc - (16 if ep == 16 else 32)
                env_c = {
                    **base_env,
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS": str(n_rep),
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": ("1" if ccs else "0"),
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_SPEC": ("1" if ccs else ""),
                }
                with mock.patch.dict(os.environ, env_c):
                    comp = jax.jit(
                        jax.shard_map(
                            lambda *x: pipeline.fused_moe_full_bridge_and_ffn(
                                *x[:22],
                                mesh=mesh,
                                router_mode="bf16_hilo_pre",
                                b2_layout="nstream",
                                b2_two_half=True,
                                b2_deq0_first=True,
                                hoist_routing=True,
                                d_layout="4slab",
                                d_tok_tile=128,
                                d_fp8_unpool=True,
                                d_emit_static_fp8_attn_in=True,
                                in_shard_map=True,
                                b2_deq0_new_buffer=True,
                                valid_tokens=x[22],
                                topk_prune_cfg=None,
                                eplb_mode="q_block",
                                causal_chunk_stream=ccs,
                                causal_chunk_spec=("1" if ccs else ""),
                            ),
                            mesh=mesh,
                            in_specs=in_sp,
                            out_specs=(P("model", None),) * 4,
                            check_vma=False,
                        )
                    ).lower(*specs).compile()
                txt = comp.as_text()
                for tag in must_in:
                    assert tag in txt, f"EP={ep} T={t_loc} missing {tag}"
                del comp
                jax.clear_caches()
                py_gc.collect()
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_w37_vwf1_1mm_q1_swar_compact_pack_and_bitonic_lr0() -> None:
    """Verify w37 VWF1_1MM (Barrett + lax.div fallback), Q1 2-half/2-grp SWAR-8, compact pack, and bitonic LR0."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        _qblock_waterfill_lut,
        _qblock_waterfill_lut_vreg,
        pallas_bitonic_sort_decode_large_keys,
        pallas_compact_local_packed_keys,
        pallas_fused_qblock_sortfree_route,
        pallas_local_inv_perm_and_counts,
        pallas_qblock_remap_virtual_ids,
    )

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(2026121037)
    try:
        with _tpu7x_cpu_context(interpret=False):
            with jax.default_device(jax.devices("cpu")[0]):
                l_128 = jnp.arange(128, dtype=jnp.int32)
                r_128 = jnp.arange(128, dtype=jnp.int32)
                u_128 = (r_128[:, None] < l_128[None, :]).astype(jnp.bfloat16)
                for n_rep, two_h, max_t in ((8, False, 4096), (12, True, 20000)):
                    n_g = (n_rep + 7) // 8
                    base_r = [jnp.int32(rng.integers(0, 3000)) for _ in range(16)]
                    bcs_lo = tuple(
                        jnp.asarray(rng.integers(0, 48, size=(8, 128), dtype=np.int32))
                        for _ in range(n_g)
                    )
                    bcs_hi = (
                        tuple(
                            jnp.asarray(rng.integers(0, 48, size=(8, 128), dtype=np.int32))
                            for _ in range(n_g)
                        )
                        if two_h
                        else None
                    )

                    def _pair_fn(k: int, _blo=bcs_lo, _bhi=bcs_hi, _th=two_h):
                        rg, rk = k >> 3, k & 7
                        lo = jnp.broadcast_to(_blo[rg][rk : rk + 1, :], (8, 128))
                        hi = jnp.broadcast_to(_bhi[rg][rk : rk + 1, :], (8, 128)) if _th else None
                        return lo, hi

                    ref_lo, ref_hi = _qblock_waterfill_lut(
                        base_r=base_r, bcs_pair_fn=_pair_fn, ep_size=16,
                        num_replicas=n_rep, num_local_experts=16 + n_rep,
                        num_base_local=16, q_eff=128, use_two_halves=two_h, u_128=u_128,
                    )
                    got_lo, got_hi = _qblock_waterfill_lut_vreg(
                        base_r=base_r, bcs_lo_mats=bcs_lo, bcs_hi_mats=bcs_hi,
                        ep_size=16, num_replicas=n_rep, num_local_experts=16 + n_rep,
                        num_base_local=16, q_eff=128, use_two_halves=two_h,
                        u_128=u_128, max_tiles=max_t,
                    )
                    for k in range(n_rep):
                        np.testing.assert_array_equal(np.asarray(got_lo[k]), np.asarray(ref_lo[k]))
                        if two_h:
                            np.testing.assert_array_equal(np.asarray(got_hi[k]), np.asarray(ref_hi[k]))

                real_pc = pl.pallas_call
                with mock.patch.object(
                    pl, "pallas_call", lambda *a, **kw: real_pc(*a, **{**kw, "interpret": eager_interp})
                ):
                    for t_loc, n_rep, use_mb in ((1024, 8, True), (1536, 12, False)):
                        ep, n_base, me_v = 16, 16, 6
                        n_loc = n_base + n_rep
                        tg = ep * t_loc
                        probs = np.ones((ep * n_base,), dtype=np.float64)
                        probs[:8] = 4.0
                        probs /= probs.sum()
                        ug_np = rng.choice(ep * n_base, size=(tg, 8), p=probs).astype(np.uint8)
                        ug = jnp.asarray(ug_np)
                        vt = jnp.array([tg - 29], jnp.int32)
                        me = jnp.int32(me_v)
                        mb = (
                            jnp.asarray(rng.integers(1, 256, size=(tg,), dtype=np.uint8))
                            if use_mb
                            else None
                        )
                        g_got, l_got = pallas_qblock_remap_virtual_ids(
                            ug, me, ep_size=ep, num_local_experts=n_loc,
                            num_base_local=n_base, topk=8, quantum=128,
                            global_mask_bytes=mb, valid_tokens=vt,
                        )
                        act = (jnp.arange(tg, dtype=jnp.int32)[:, None] < int(vt[0]))
                        if mb is not None:
                            bits = (jnp.uint8(1) << jnp.arange(8, dtype=jnp.uint8))[None, :]
                            act = act & ((mb[:, None] & bits) != 0)
                        mg = jnp.where(act, ug.astype(jnp.int32), jnp.int32(ep * n_base))
                        g_ref, l_ref = pipeline.remap_zeroglue_virtual_ids(
                            mg, me, ep_size=ep, num_local_experts=n_loc,
                            num_base_local=n_base, mode="q_block", quantum=128,
                        )
                        np.testing.assert_array_equal(np.asarray(g_got), np.asarray(g_ref))
                        np.testing.assert_array_equal(np.asarray(l_got), np.asarray(l_ref))

                        if mb is None:
                            ul = ug[me_v * t_loc : (me_v + 1) * t_loc]
                            go = jnp.int32(me_v * n_loc)
                            inv_ref, gs_ref, gst_ref, trecv_ref, (o32_ref, omid_ref, flag_ref) = (
                                pallas_local_inv_perm_and_counts(
                                    l_ref, g_ref, go, me, ep_size=ep,
                                    num_local_experts=n_loc, total_id_buckets=ep * n_loc + 1,
                                    has_pad_sentinel=True, zero_local_start=True,
                                    emit_compact_keys=True, compact_rotate_rs=True,
                                    skip_sentinel_bucket=True,
                                )
                            )
                            inv_f, gs_f, gst_f, trecv_f, _rc_f, (o32_f, omid_f, flag_f) = (
                                pallas_fused_qblock_sortfree_route(
                                    ug, ul, go, me, vt, ep_size=ep,
                                    num_local_experts=n_loc, num_base_local=n_base,
                                    topk=8, quantum=128, has_pad_sentinel=True,
                                    zero_local_start=True, native_pack=True,
                                    compact_rotate_rs=True, skip_sentinel_bucket=True,
                                    return_rank_cnts=False,
                                )
                            )
                            l_act = (me_v * t_loc + jnp.arange(t_loc, dtype=jnp.int32))[:, None] < int(vt[0])
                            np.testing.assert_array_equal(
                                np.asarray(jnp.where(l_act, inv_f, 0)),
                                np.asarray(jnp.where(l_act, inv_ref, 0)),
                            )
                            np.testing.assert_array_equal(np.asarray(gs_f), np.asarray(gs_ref))
                            np.testing.assert_array_equal(np.asarray(gst_f), np.asarray(gst_ref))
                            assert int(trecv_f) == int(trecv_ref)
                            np.testing.assert_array_equal(np.asarray(o32_f), np.asarray(o32_ref))
                            np.testing.assert_array_equal(np.asarray(omid_f), np.asarray(omid_ref))
                            assert int(flag_f) == int(flag_ref)

                for tg_c, n_loc_c, dense_skew in ((16384, 24, False), (24576, 22, True)):
                    ep_c, me_c = 16, 4
                    go_c = jnp.int32(me_c * n_loc_c)
                    g_c = rng.integers(0, ep_c * n_loc_c, size=(tg_c, 8), dtype=np.int32)
                    if dense_skew:
                        g_c[:16384:16, :] = me_c * n_loc_c + 1
                    o32_c, omid_c, tier_c = pallas_compact_local_packed_keys(
                        jnp.asarray(g_c), go_c, jnp.int32(me_c),
                        num_local_experts=n_loc_c, ep_size=ep_c, rotate_rs=True,
                        interpret=eager_interp,
                    )
                    assert int(tier_c) in (0, 1)
                    tok_bits = max(1, (tg_c - 1).bit_length())
                    sent = n_loc_c << tok_bits
                    cs_c = tg_c // ep_c
                    tids = np.arange(tg_c, dtype=np.int32)[:, None]
                    chip_r = ((tids // cs_c) + (ep_c - 1) - me_c) % ep_c
                    stoks = np.broadcast_to(chip_r * cs_c + (tids % cs_c), (tg_c, 8))
                    rel = g_c - int(go_c)
                    mask = (rel >= 0) & (rel < n_loc_c)
                    exp_full = np.where(mask, (rel << tok_bits) | stoks, sent).reshape(-1)
                    got_buf = np.asarray(o32_c if int(tier_c) == 0 else omid_c)
                    np.testing.assert_array_equal(
                        np.sort(got_buf[got_buf < sent]),
                        np.sort(exp_full[exp_full < sent]),
                    )

                for n_k, pad_l in ((65536, 262144), (65536, 524288), (131072, 131072)):
                    tg_b, cs_b, ep_b, el_b, me_b = 131072, 8192, 16, 24, 3
                    tb_b = max(1, (tg_b - 1).bit_length())
                    tm_b = (1 << tb_b) - 1
                    sent_b = el_b << tb_b
                    n_val = int(n_k * 0.65)
                    keys_b = np.concatenate([
                        ((rng.integers(0, el_b, size=n_val, dtype=np.int32) << tb_b)
                         | rng.integers(0, tg_b, size=n_val, dtype=np.int32)),
                        np.full(n_k - n_val, sent_b, dtype=np.int32),
                    ])
                    rng.shuffle(keys_b)
                    got_b = pallas_bitonic_sort_decode_large_keys(
                        jnp.asarray(keys_b), jnp.int32(me_b),
                        num_tokens=tg_b, chunk_size=cs_b, ep_size=ep_b,
                        num_local_experts=el_b, rotate_rs=True, pad_out_len=pad_l,
                        interpret=eager_interp,
                    )
                    sk_b = np.sort(keys_b)
                    rt_b = sk_b & tm_b
                    ref_h = np.where(
                        sk_b < sent_b,
                        ((rt_b // cs_b + me_b + 1) % ep_b) * cs_b + (rt_b % cs_b),
                        0,
                    ).astype(np.int32)
                    ref_b = np.pad(ref_h, (0, max(0, pad_l - n_k)))
                    np.testing.assert_array_equal(np.asarray(got_b), ref_b)

        topo_8c = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        sd = jax.ShapeDtypeStruct
        base_env = {
            "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
            "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
            "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
            "SGLANG_TPU_MUSE_KERNEL_SHORT_PREFILL_TILES": "1",
            "SGLANG_TPU_MUSE_KERNEL_FP8_LAYERS": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_ROUTER_HILO_PRE": "1",
            "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
            "SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER": "1",
            "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_MODE": "q_block",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
            "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_B1_B2_PREPACK": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_FP8_LHS": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_SINGLE_WRITE": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "auto",
            "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
            "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
            "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
            "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
            "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
            "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
            "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
            "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
            "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
            "SGLANG_TPU_MUSE_KERNEL_VECTORIZED_DEQUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_REBALANCE": "0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "131072",
            "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
            "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_SPEC": "1",
        }
        in_sp = (
            P("model", None), P("model", None), *((P(),) * 8),
            *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
        )
        mesh = Mesh(np.array(topo_8c.devices).reshape(16), ("model",))
        sh_r, sh_m, sh_m0 = NamedSharding(mesh, P()), NamedSharding(mesh, P("model")), NamedSharding(mesh, P("model", None))
        with _tpu7x_cpu_context(interpret=False):
            for e_loc, t_loc, must_in in (
                (24, 4096, ["pallas_fused_qb_sf_tg32768_ep16_el24", "pallas_bitonic_sort_decode_65536_rot"]),
                (28, 8192, ["pallas_fused_qb_sf_tg32768_ep16_el28", "pallas_fused_qb_sf_tg49152_ep16_el28"]),
            ):
                specs = (
                    sd((16 * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                    sd((16 * t_loc, 8192), jnp.float32, sharding=sh_m0),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((16 * e_loc, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((16 * e_loc, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((16 * e_loc, 8, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((16 * e_loc, 8, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((16,), jnp.int32, sharding=sh_m),
                    sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((1,), jnp.int32, sharding=sh_r),
                )
                with mock.patch.dict(os.environ, {**base_env, "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS": str(e_loc - 16)}):
                    comp = jax.jit(
                        jax.shard_map(
                            lambda *x: pipeline.fused_moe_full_bridge_and_ffn(
                                *x[:22],
                                mesh=mesh,
                                router_mode="bf16_hilo_pre",
                                b2_layout="nstream",
                                b2_two_half=True,
                                b2_deq0_first=True,
                                hoist_routing=True,
                                d_layout="4slab",
                                d_tok_tile=128,
                                d_fp8_unpool=True,
                                d_emit_static_fp8_attn_in=True,
                                in_shard_map=True,
                                b2_deq0_new_buffer=True,
                                valid_tokens=x[22],
                                topk_prune_cfg=None,
                                eplb_mode="q_block",
                                causal_chunk_stream=True,
                                causal_chunk_spec="1",
                            ),
                            mesh=mesh,
                            in_specs=in_sp,
                            out_specs=(P("model", None),) * 4,
                            check_vma=False,
                        )
                    ).lower(*specs).compile()
                txt = comp.as_text()
                for tag in must_in:
                    assert tag in txt, f"T={t_loc} el={e_loc} missing {tag}"
                del comp
                jax.clear_caches()
                py_gc.collect()
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_w38_sc1d_lazy_rt_ep8_qbsf_bita32_and_ag_flat() -> None:
    """Verify w38 SC1D (+2D fallback), VWF own_tot/le_128, EP=8 QBSF_SWF+BITA32+AG128, AG_FLAT, fast_stage_b, and LAZY_RT."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        _compact_keys_cfg,
        _qblock_waterfill_lut,
        _qblock_waterfill_lut_vreg,
        pallas_compact_local_packed_keys,
        pallas_fused_qblock_sortfree_route,
        pallas_local_inv_perm_and_counts,
    )

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(2026121038)

    # 1. Static SC1D & EP=8 QBSF_SWF gating contracts (positive + negative guards).
    assert _compact_keys_cfg(t_global=32768, topk=8, ep_size=16, num_local_experts=24)["use_sc1d_s2"] is True
    assert _compact_keys_cfg(t_global=65536, topk=8, ep_size=16, num_local_experts=24)["use_sc1d_s2"] is True
    assert _compact_keys_cfg(t_global=24576, topk=8, ep_size=16, num_local_experts=24)["use_sc1d_s2"] is False
    assert _compact_keys_cfg(t_global=49152, topk=8, ep_size=16, num_local_experts=24)["use_sc1d_s2"] is False
    assert _compact_keys_cfg(t_global=32768, topk=8, ep_size=8, num_local_experts=34)["use_sc1d_s2"] is False
    assert _compact_keys_cfg(t_global=16384, topk=8, ep_size=16, num_local_experts=24)["use_sc1d_s2"] is False

    allow_kw = dict(
        sortfree_prefill=True,
        compact_local_sort=1,
        has_topk_prune=False,
        needs_moe_micro_chunk=False,
        eff_cm_pipe=False,
        ccs_ok=True,
        eplb_mode="q_block",
        num_local_experts=34,
        num_base_local=32,
        ep_size=8,
        topk=8,
        quantum=128,
        eff_hoist_routing=True,
    )
    assert pipeline._allow_fused_qblock_sortfree_route(1, t_tok=4096, allow_ep8_t1024=True, **allow_kw) is True
    assert pipeline._allow_fused_qblock_sortfree_route(1, t_tok=1024, allow_t1024=True, allow_ep8_t1024=True, **allow_kw) is True
    assert pipeline._allow_fused_qblock_sortfree_route(1, t_tok=1024, allow_t1024=False, allow_ep8_t1024=True, **allow_kw) is False
    assert pipeline._allow_fused_qblock_sortfree_route(1, t_tok=2048, allow_ep8_t1024=True, **allow_kw) is True
    assert pipeline._allow_fused_qblock_sortfree_route(1, t_tok=3072, allow_ep8_t1024=True, **allow_kw) is False
    assert pipeline._allow_fused_qblock_sortfree_route(1, t_tok=4096, allow_ep8_t1024=False, **allow_kw) is False

    try:
        with _tpu7x_cpu_context(interpret=False):
            with jax.default_device(jax.devices("cpu")[0]):
                # 2. VWF own_tot zero-V2S + le_128 exact parity vs scalar reference.
                l_128 = jnp.arange(128, dtype=jnp.int32)
                r_128 = jnp.arange(128, dtype=jnp.int32)
                u_128 = (r_128[:, None] < l_128[None, :]).astype(jnp.bfloat16)
                for n_rep, two_h, max_t in ((8, False, 4096), (12, True, 8192)):
                    n_g = (n_rep + 7) // 8
                    base_vals = rng.integers(0, 4000, size=(16,), dtype=np.int32)
                    base_r = [jnp.int32(int(v)) for v in base_vals]
                    own_tot = jnp.broadcast_to(jnp.asarray(base_vals)[:, None], (16, 128))
                    bcs_lo = tuple(
                        jnp.asarray(rng.integers(0, 48, size=(8, 128), dtype=np.int32))
                        for _ in range(n_g)
                    )
                    bcs_hi = (
                        tuple(
                            jnp.asarray(rng.integers(0, 48, size=(8, 128), dtype=np.int32))
                            for _ in range(n_g)
                        )
                        if two_h
                        else None
                    )

                    def _pair_fn(k: int, _blo=bcs_lo, _bhi=bcs_hi, _th=two_h):
                        rg, rk = k >> 3, k & 7
                        lo = jnp.broadcast_to(_blo[rg][rk : rk + 1, :], (8, 128))
                        hi = jnp.broadcast_to(_bhi[rg][rk : rk + 1, :], (8, 128)) if _th else None
                        return lo, hi

                    ref_lo, ref_hi = _qblock_waterfill_lut(
                        base_r=base_r, bcs_pair_fn=_pair_fn, ep_size=16,
                        num_replicas=n_rep, num_local_experts=16 + n_rep,
                        num_base_local=16, q_eff=128, use_two_halves=two_h, u_128=u_128,
                    )
                    got_lo, got_hi = _qblock_waterfill_lut_vreg(
                        own_tot=own_tot, bcs_lo_mats=bcs_lo, bcs_hi_mats=bcs_hi,
                        ep_size=16, num_replicas=n_rep, num_local_experts=16 + n_rep,
                        num_base_local=16, q_eff=128, use_two_halves=two_h,
                        u_128=u_128, max_tiles=max_t,
                    )
                    for k in range(n_rep):
                        np.testing.assert_array_equal(np.asarray(got_lo[k]), np.asarray(ref_lo[k]))
                        if two_h:
                            np.testing.assert_array_equal(np.asarray(got_hi[k]), np.asarray(ref_hi[k]))

                # 3. SC1D fast-path (uniform) & 2D fallback (column-skewed) exact multiset parity.
                for skew_col0 in (False, True):
                    tg_c, ep_c, n_loc_c, me_c = 32768, 16, 24, 3
                    go_c = jnp.int32(me_c * n_loc_c)
                    g_c = rng.integers(0, ep_c * n_loc_c, size=(tg_c, 8), dtype=np.int32)
                    if skew_col0:
                        # Force >64 active keys into column 0 across macros 0..3 so Stage-2 ovf2_1d triggers _fb2d.
                        g_c[:8192:16, 0] = me_c * n_loc_c + 2
                    o32_c, omid_c, tier_c = pallas_compact_local_packed_keys(
                        jnp.asarray(g_c), go_c, jnp.int32(me_c),
                        num_local_experts=n_loc_c, ep_size=ep_c, rotate_rs=True,
                        interpret=eager_interp,
                    )
                    assert int(tier_c) in (0, 1)
                    tok_bits = max(1, (tg_c - 1).bit_length())
                    sent = n_loc_c << tok_bits
                    cs_c = tg_c // ep_c
                    tids = np.arange(tg_c, dtype=np.int32)[:, None]
                    chip_r = ((tids // cs_c) + (ep_c - 1) - me_c) % ep_c
                    stoks = np.broadcast_to(chip_r * cs_c + (tids % cs_c), (tg_c, 8))
                    rel = g_c - int(go_c)
                    mask = (rel >= 0) & (rel < n_loc_c)
                    exp_full = np.where(mask, (rel << tok_bits) | stoks, sent).reshape(-1)
                    got_buf = np.asarray(o32_c if int(tier_c) == 0 else omid_c)
                    np.testing.assert_array_equal(
                        np.sort(got_buf[got_buf < sent]),
                        np.sort(exp_full[exp_full < sent]),
                    )

                # 4. Eager-interpret 0-ULP parity for EP=8 QBSF_SWF + BITA32 (T=4096) and EP=16 SC1D + fast_stage_b (T=2048).
                real_pc = pl.pallas_call
                with mock.patch.object(
                    pl, "pallas_call", lambda *a, **kw: real_pc(*a, **{**kw, "interpret": eager_interp})
                ):
                    for ep, n_base, n_rep, t_loc, bita, fast_b in (
                        (8, 32, 2, 4096, True, False),
                        (16, 16, 8, 2048, False, True),
                    ):
                        n_loc = n_base + n_rep
                        tg = ep * t_loc
                        me_v = 2
                        ug_np = rng.integers(0, ep * n_base, size=(tg, 8), dtype=np.uint8)
                        ug = jnp.asarray(ug_np)
                        ul = ug[me_v * t_loc : (me_v + 1) * t_loc]
                        vt = jnp.array([tg - 33], jnp.int32)
                        me = jnp.int32(me_v)
                        go = jnp.int32(me_v * n_loc)
                        act = jnp.arange(tg, dtype=jnp.int32)[:, None] < int(vt[0])
                        mg = jnp.where(act, ug.astype(jnp.int32), jnp.int32(ep * n_base))
                        g_ref, l_ref = pipeline.remap_zeroglue_virtual_ids(
                            mg, me, ep_size=ep, num_local_experts=n_loc,
                            num_base_local=n_base, mode="q_block", quantum=128,
                        )
                        inv_ref, gs_ref, gst_ref, trecv_ref, (o32_ref, omid_ref, flag_ref) = (
                            pallas_local_inv_perm_and_counts(
                                l_ref, g_ref, go, me, ep_size=ep,
                                num_local_experts=n_loc, total_id_buckets=ep * n_loc + 1,
                                has_pad_sentinel=True, zero_local_start=True,
                                emit_compact_keys=True, compact_rotate_rs=True,
                                skip_sentinel_bucket=True,
                            )
                        )
                        inv_f, gs_f, gst_f, trecv_f, _rc_f, (o32_f, omid_f, flag_f) = (
                            pallas_fused_qblock_sortfree_route(
                                ug, ul, go, me, vt, ep_size=ep,
                                num_local_experts=n_loc, num_base_local=n_base,
                                topk=8, quantum=128, has_pad_sentinel=True,
                                zero_local_start=True, native_pack=True,
                                compact_rotate_rs=True, skip_sentinel_bucket=True,
                                return_rank_cnts=False, bitonic_stage_a=bita,
                                fast_stage_b=fast_b,
                            )
                        )
                        l_act = (me_v * t_loc + jnp.arange(t_loc, dtype=jnp.int32))[:, None] < int(vt[0])
                        np.testing.assert_array_equal(
                            np.asarray(jnp.where(l_act, inv_f, 0)),
                            np.asarray(jnp.where(l_act, inv_ref, 0)),
                        )
                        np.testing.assert_array_equal(np.asarray(gs_f), np.asarray(gs_ref))
                        np.testing.assert_array_equal(np.asarray(gst_f), np.asarray(gst_ref))
                        assert int(trecv_f) == int(trecv_ref)
                        np.testing.assert_array_equal(np.asarray(o32_f), np.asarray(o32_ref))
                        np.testing.assert_array_equal(np.asarray(omid_f), np.asarray(omid_ref))
                        assert int(flag_f) == int(flag_ref)

        # 5. TPU7x AOT contracts across EP=16 (AG_FLAT, fast_stage_b, SC1D, LAZY_RT) and EP=8 (AG128, QBSF_SWF+BITA32).
        sd = jax.ShapeDtypeStruct
        base_env = {
            "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
            "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
            "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
            "SGLANG_TPU_MUSE_KERNEL_SHORT_PREFILL_TILES": "1",
            "SGLANG_TPU_MUSE_KERNEL_FP8_LAYERS": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_ROUTER_HILO_PRE": "1",
            "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
            "SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER": "1",
            "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_MODE": "q_block",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
            "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_B1_B2_PREPACK": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_FP8_LHS": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_SINGLE_WRITE": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "auto",
            "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
            "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
            "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
            "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
            "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
            "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
            "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
            "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
            "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
            "SGLANG_TPU_MUSE_KERNEL_VECTORIZED_DEQUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_REBALANCE": "0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "131072",
        }
        in_sp = (
            P("model", None), P("model", None), *((P(),) * 8),
            *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
        )
        with _tpu7x_cpu_context(interpret=False):
            for ep, topo_name, e_base, e_rep, t_loc, ccs, must_in, must_not in (
                (
                    16, "tpu7x=2x2x2", 16, 8, 2048, False,
                    ["pallas_fused_qb_sf_tg32768_ep16_el24_o32r256", "ag_1stage_hh_tp16_128x128_uint8"],
                    ["xor1_xyztorus_ag_tp16"],
                ),
                (
                    16, "tpu7x=2x2x2", 16, 8, 4096, True,
                    ["pallas_fused_qb_sf_tg32768_ep16_el24_o32r256", "ag_1stage_hh_tp16_128x128_uint8"],
                    ["xor1_xyztorus_ag_tp16"],
                ),
                (
                    8, "tpu7x=2x2x1", 32, 2, 2048, True,
                    ["xor1_bridge_ag_tp8_pipe_128x128_uint8", "pallas_fused_qb_sf_tg16384_ep8_el34"],
                    ["ag_1stage_hh_tp8_128x128_uint8", "xor1_xytorus_ag_tp8_128x128_uint8"],
                ),
                (
                    8, "tpu7x=2x2x1", 32, 2, 4096, True,
                    ["pallas_fused_qb_sf_tg32768_ep8_el34_o32r256"],
                    [],
                ),
                (
                    8, "tpu7x=2x2x1", 32, 2, 8192, True,
                    ["pallas_fused_qb_sf_tg32768_ep8_el34_o32r256"],
                    [],
                ),
            ):
                e_loc = e_base + e_rep
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                mesh = Mesh(np.array(topo.devices).reshape(ep), ("model",))
                sh_r, sh_m, sh_m0 = NamedSharding(mesh, P()), NamedSharding(mesh, P("model")), NamedSharding(mesh, P("model", None))
                specs = (
                    sd((ep * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                    sd((ep * t_loc, 8192), jnp.float32, sharding=sh_m0),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep * e_loc, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 8, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((ep * e_loc, 8, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep,), jnp.int32, sharding=sh_m),
                    sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((1,), jnp.int32, sharding=sh_r),
                )
                env = {
                    **base_env,
                    "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": (
                        "fused" if (ep == 16 and t_loc == 2048) else "auto"
                    ),
                    "SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK": ("1" if ep == 8 else "0"),
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS": str(e_rep),
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": ("1" if ccs else "0"),
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_SPEC": ("1" if ccs else ""),
                }
                with mock.patch.dict(os.environ, env):
                    comp = jax.jit(
                        jax.shard_map(
                            lambda *x, _ccs=ccs: pipeline.fused_moe_full_bridge_and_ffn(
                                *x[:22],
                                mesh=mesh,
                                router_mode="bf16_hilo_pre",
                                b2_layout="nstream",
                                b2_two_half=True,
                                b2_deq0_first=True,
                                hoist_routing=True,
                                d_layout="4slab",
                                d_tok_tile=128,
                                d_fp8_unpool=True,
                                d_emit_static_fp8_attn_in=True,
                                in_shard_map=True,
                                b2_deq0_new_buffer=True,
                                valid_tokens=x[22],
                                topk_prune_cfg=None,
                                eplb_mode="q_block",
                                causal_chunk_stream=_ccs,
                                causal_chunk_spec=("1" if _ccs else ""),
                            ),
                            mesh=mesh,
                            in_specs=in_sp,
                            out_specs=(P("model", None),) * 4,
                            check_vma=False,
                        )
                    ).lower(*specs).compile()
                txt = comp.as_text()
                for tag in must_in:
                    assert tag in txt, f"EP={ep} T={t_loc} missing {tag}"
                for tag in must_not:
                    assert tag not in txt, f"EP={ep} T={t_loc} unexpected {tag}"
                del comp
                jax.clear_caches()
                py_gc.collect()
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_w39_omit_omid_q2sb_b3_nospil_wfvec_ag1_and_lazy_rt() -> None:
    """Verify w39 0-ULP parity (OMIT_OMID tier0/tier1, Q2SB_B3_B6 rpb<=32, NOSPIL, WFVEC, AG1_HH, NBAR) & TPU7x AOT contracts."""
    import gc as py_gc
    import os
    from unittest import mock
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.kernels.xor1_bridge_all_gather import (
        xor1_bridge_all_gather,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        pallas_fused_qblock_sortfree_route,
    )

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261239)

    try:
        # 1. OMIT_OMID_HBM (tier==0 & forced tier==1), Q2SB_B3_B6(rpb<=32 vs rpb==64), NOSPIL, WFVEC, Q1 own_pk
        with _tpu7x_cpu_context(interpret=eager_interp):
            for ep, e_base, e_rep, t_loc, skew_t1, bita, fsb in (
                # C32K_c1: bpc=3, rows_per_blk=32 -> exercises Q2SB_B3_B6 + spiral Stage C + OMIT_OMID tier==0
                (16, 16, 8, 1536, False, True, False),
                # C48K_c1 / C64K_half: bpc=4 -> SC1D Stage C + OMIT_OMID tier==0 and forced tier==1 flush
                (16, 16, 8, 2048, False, True, True),
                (16, 16, 8, 2048, True, False, True),
                # C128K_c1: bpc=3, rows_per_blk=64 -> exercises fused Q2+SB rpb<=64 + OMIT_OMID
                (16, 16, 8, 3072, False, True, False),
                # EP=8 32K: bpc=8 -> exercises WFVEC EP=16-only guard + OMIT_OMID
                (8, 32, 2, 4096, False, True, False),
            ):
                e_loc = e_base + e_rep
                t_glob = ep * t_loc
                me_val = 2
                go = jnp.int32(me_val * e_loc)
                me = jnp.int32(me_val)
                vt = jnp.array([t_glob - 17], jnp.int32)
                if skew_t1:
                    # ~18% hits on chip me_val (~2950/macro < 4096 ovf1, ~47186 > 32768 ovf2 -> deterministic tier==1)
                    g_np = rng.integers(
                        me_val * e_base,
                        me_val * e_base + e_base,
                        size=(t_glob, 8),
                        dtype=np.uint8,
                    )
                    mask_other = rng.random(size=(t_glob, 8)) > 0.18
                    other_e = ((me_val + 1) % ep) * e_base
                    g_np = np.where(mask_other, np.uint8(other_e), g_np)
                else:
                    g_np = rng.integers(0, ep * e_base, size=(t_glob, 8), dtype=np.uint8)
                    if ep == 8:
                        # Uniform 1/8 hits ~32.4K == 32K tier-0 cap so 2D compaction overflows to tier==1; trim 25% of me_val hits for tier==0.
                        trim_me = ((g_np // e_base) == me_val) & (rng.random(size=(t_glob, 8)) < 0.25)
                        g_np = np.where(trim_me, np.uint8(((me_val + 1) % ep) * e_base), g_np)
                ug = jnp.asarray(g_np, dtype=jnp.uint8)
                ul = ug[me_val * t_loc : (me_val + 1) * t_loc]
                kw = dict(
                    ep_size=ep,
                    num_local_experts=e_loc,
                    num_base_local=e_base,
                    topk=8,
                    quantum=512,
                    has_pad_sentinel=True,
                    zero_local_start=True,
                    native_pack=True,
                    compact_rotate_rs=True,
                    skip_sentinel_bucket=True,
                    return_rank_cnts=False,
                    bitonic_stage_a=bita,
                    fast_stage_b=fsb,
                )
                ref = pallas_fused_qblock_sortfree_route(
                    ug, ul, go, me, vt, **kw, omit_omid_on_tier0=False
                )
                got = pallas_fused_qblock_sortfree_route(
                    ug, ul, go, me, vt, **kw, omit_omid_on_tier0=True
                )
                for idx in (0, 1, 2, 3, 4):
                    np.testing.assert_array_equal(np.asarray(got[idx]), np.asarray(ref[idx]))
                o32_r, omid_r, fl_r = ref[5]
                o32_g, omid_g, fl_g = got[5]
                assert int(fl_g) == int(fl_r)
                np.testing.assert_array_equal(np.asarray(o32_g), np.asarray(o32_r))
                if skew_t1:
                    assert int(fl_g) == 1, f"Expected forced tier==1, got {int(fl_g)}"
                    np.testing.assert_array_equal(np.asarray(omid_g), np.asarray(omid_r))
                else:
                    assert int(fl_g) == 0, f"Expected tier==0, got {int(fl_g)}"

        # 2. Direct 1-stage AG_HH interpret race-detect 0-ULP parity (EP=16 rows=64 & EP=8 rows=256)
        with _tpu7x_cpu_context(interpret=eager_interp):
            for ep, rows in ((16, 64), (8, 256)):
                devs = np.array(jax.devices()[:ep])
                mesh = Mesh(devs, ("model",))
                x_np = rng.integers(0, 256, size=(ep, rows, 128), dtype=np.uint8)
                x_sh = jax.device_put(jnp.asarray(x_np), NamedSharding(mesh, P("model", None, None)))

                def _run_ag(x_in):
                    return xor1_bridge_all_gather(
                        x_in[0],
                        axis_name="model",
                        tiled=False,
                        xy_torus=(ep == 8),
                        collective_id=29,
                    )

                out = jax.jit(
                    jax.shard_map(
                        _run_ag,
                        mesh=mesh,
                        in_specs=P("model", None, None),
                        out_specs=P(None, None, None),
                        check_vma=False,
                    )
                )(x_sh)
                np.testing.assert_array_equal(np.asarray(out), x_np)

        # 3. Full TPU7x AOT contracts (AG1_HH on EP16 & EP8 256, EP8 64/128 guarded off AG1)
        sd = jax.ShapeDtypeStruct
        base_env = {
            "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_D": "1",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_GMM_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
            "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "2",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
            "SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG": "3",
            "SGLANG_TPU_MUSE_KERNEL_XOR1_AG_MOE": "2",
            "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
            "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
            "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
            "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
            "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
            "SGLANG_TPU_MUSE_KERNEL_VECTORIZED_DEQUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_REBALANCE": "0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "131072",
        }
        in_sp = (
            P("model", None), P("model", None), *((P(),) * 8),
            *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
        )
        with _tpu7x_cpu_context(interpret=False):
            for ep, topo_name, e_base, e_rep, t_loc, ccs, must_in, must_not in (
                (
                    16, "tpu7x=2x2x2", 16, 8, 1024, False,
                    ["ag_1stage_hh_tp16_64x128_uint8", "pallas_fused_qb_sf_tg16384_ep16_el24_o32r256"],
                    ["xor1_xyztorus_ag_tp16"],
                ),
                (
                    16, "tpu7x=2x2x2", 16, 8, 8192, True,
                    ["ag_1stage_hh_tp16_128x128_uint8", "ag_1stage_hh_tp16_192x128_uint8", "pallas_fused_qb_sf_tg49152_ep16_el24"],
                    ["xor1_bridge_ag_tp16_pipe_192x128_uint8"],
                ),
                (
                    8, "tpu7x=2x2x1", 32, 6, 1024, False,
                    ["pallas_fused_qb_sf_tg8192_ep8_el38_o32r128", "ag_1stage_hh_tp8_64x128_uint8"],
                    [],
                ),
                (
                    8, "tpu7x=2x2x1", 32, 2, 2048, False,
                    ["ag_1stage_hh_tp8_128x128_uint8", "pallas_fused_qb_sf_tg16384_ep8_el34"],
                    ["xor1_bridge_ag_tp8_pipe_128x128_uint8", "xor1_xytorus_ag_tp8_128x128_uint8"],
                ),
                (
                    8, "tpu7x=2x2x1", 32, 2, 8192, False,
                    ["ag_1stage_vh_tp8_256x128_uint8", "pallas_fused_qb_sf_tg32768_ep8_el34_o32r256"],
                    ["ag_1stage_hh_tp8_256x128_uint8"],
                ),
            ):
                e_loc = e_base + e_rep
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                mesh = Mesh(np.array(topo.devices).reshape(ep), ("model",))
                sh_r, sh_m, sh_m0 = NamedSharding(mesh, P()), NamedSharding(mesh, P("model")), NamedSharding(mesh, P("model", None))
                specs = (
                    sd((ep * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                    sd((ep * t_loc, 8192), jnp.float32, sharding=sh_m0),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep * e_loc, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 8, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((ep * e_loc, 8, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep,), jnp.int32, sharding=sh_m),
                    sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((1,), jnp.int32, sharding=sh_r),
                )
                env = {
                    **base_env,
                    "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "auto",
                    "SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK": ("1" if ep == 8 else "0"),
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS": str(e_rep),
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": ("1" if ccs else "0"),
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_SPEC": ("1" if ccs else ""),
                }
                with mock.patch.dict(os.environ, env):
                    comp = jax.jit(
                        jax.shard_map(
                            lambda *x, _ccs=ccs: pipeline.fused_moe_full_bridge_and_ffn(
                                *x[:22],
                                mesh=mesh,
                                router_mode="bf16_hilo_pre",
                                b2_layout="nstream",
                                b2_two_half=True,
                                b2_deq0_first=True,
                                hoist_routing=True,
                                d_layout="4slab",
                                d_tok_tile=128,
                                d_fp8_unpool=True,
                                d_emit_static_fp8_attn_in=True,
                                in_shard_map=True,
                                b2_deq0_new_buffer=True,
                                valid_tokens=x[22],
                                topk_prune_cfg=None,
                                eplb_mode="q_block",
                                causal_chunk_stream=_ccs,
                                causal_chunk_spec=("1" if _ccs else ""),
                            ),
                            mesh=mesh,
                            in_specs=in_sp,
                            out_specs=(P("model", None),) * 4,
                            check_vma=False,
                        )
                    ).lower(*specs).compile()
                txt = comp.as_text()
                for tag in must_in:
                    assert tag in txt, f"EP={ep} T={t_loc} missing {tag}"
                for tag in must_not:
                    assert tag not in txt, f"EP={ep} T={t_loc} unexpected {tag}"
                del comp
                jax.clear_caches()
                py_gc.collect()
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_w45_ep16_qbsf_rpb64_and_bita_routes() -> None:
    """Verify w45 EP=16 QBSF rpb<=64 fused Q2+SB & chunk bitonic/fast_stage_b 0-ULP parity."""
    import gc as py_gc
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        pallas_fused_qblock_sortfree_route,
    )

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261245)
    try:
        with _tpu7x_cpu_context(interpret=eager_interp):
            for t_loc, bita, fsb, qtm in (
                (512, False, False, 256),
                (1024, False, False, 256),
                (1536, False, False, 256),
                (3072, True, True, 512),
                (4096, True, True, 512),
            ):
                ep, e_base, e_rep = 16, 16, 8
                e_loc = e_base + e_rep
                t_glob = ep * t_loc
                me_val = 1
                go = jnp.int32(me_val * e_loc)
                me = jnp.int32(me_val)
                vt = jnp.array([t_glob - 19], jnp.int32)
                g_np = rng.integers(0, ep * e_base, size=(t_glob, 8), dtype=np.uint8)
                ug = jnp.asarray(g_np, dtype=jnp.uint8)
                ul = ug[me_val * t_loc : (me_val + 1) * t_loc]
                base_kw = dict(
                    ep_size=ep,
                    num_local_experts=e_loc,
                    num_base_local=e_base,
                    topk=8,
                    quantum=qtm,
                    has_pad_sentinel=True,
                    zero_local_start=True,
                    native_pack=True,
                    compact_rotate_rs=True,
                    skip_sentinel_bucket=True,
                    return_rank_cnts=False,
                    omit_omid_on_tier0=True,
                )
                ref = pallas_fused_qblock_sortfree_route(
                    ug, ul, go, me, vt, **base_kw, bitonic_stage_a=False, fast_stage_b=False
                )
                got = pallas_fused_qblock_sortfree_route(
                    ug, ul, go, me, vt, **base_kw, bitonic_stage_a=bita, fast_stage_b=fsb
                )
                for idx in (0, 1, 2, 3, 4):
                    np.testing.assert_array_equal(np.asarray(got[idx]), np.asarray(ref[idx]))
                assert int(got[5][2]) == int(ref[5][2])
                np.testing.assert_array_equal(np.asarray(got[5][0]), np.asarray(ref[5][0]))
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_w46_ep8_pow2_b2_pipe_and_ep16_hbm393_parity() -> None:
    """Verify w46 EP=8 pow2 B2_PIPE_CHUNKS & EP=16 C128K hbm_stream<=393216 0-ULP parity and AOT."""
    import gc as py_gc
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.kernels.xor1_bridge_all_gather import (
        pallas_bitonic_sort_decode_compact_keys,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline

    # 1. Resolver contract: 'auto' preserved for EP=8; 'pow2' upgrades EP=8 2048/4096.
    assert pipeline._resolve_b2_pipe_chunks("auto", 2048, ep_size=8) == (512, 512, 512, 512)
    assert pipeline._resolve_b2_pipe_chunks("auto", 4096, ep_size=8) == (512, 1536, 1536, 512)
    assert pipeline._resolve_b2_pipe_chunks("pow2", 2048, ep_size=8) == (512, 1024, 512)
    assert pipeline._resolve_b2_pipe_chunks("pow2", 4096, ep_size=8) == (512, 1024, 2048, 512)
    assert pipeline._resolve_b2_pipe_chunks("pow2", 8192, ep_size=8) == (1024, 2048, 2048, 2048, 1024)
    assert pipeline._resolve_b2_pipe_chunks("auto", 4096, ep_size=16) == (512, 1536, 1536, 512)

    # 2. Race-detecting eager Interpret 0-ULP parity for 393216-elem HBM streaming compact sort.
    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261246)
    try:
        with _tpu7x_cpu_context(interpret=eager_interp):
            ep, c_tok, n_loc = 16, 3072, 24
            t_glob = ep * c_tok
            n_flat = t_glob * 8
            tok_bits = (t_glob - 1).bit_length()
            sentinel = n_loc << tok_bits
            x_np = rng.integers(0, sentinel + 1, size=(32768,), dtype=np.int32)
            x_np[-256:] = sentinel
            x_arr = jnp.asarray(x_np, dtype=jnp.int32)
            me = jnp.int32(3)
            ref = pallas_bitonic_sort_decode_compact_keys(
                x_arr,
                me,
                num_tokens=t_glob,
                chunk_size=c_tok,
                ep_size=ep,
                num_local_experts=n_loc,
                rotate_rs=True,
                pad_out_len=n_flat,
                lowreg=False,
                hbm_stream=False,
            )
            got = pallas_bitonic_sort_decode_compact_keys(
                x_arr,
                me,
                num_tokens=t_glob,
                chunk_size=c_tok,
                ep_size=ep,
                num_local_experts=n_loc,
                rotate_rs=True,
                pad_out_len=n_flat,
                lowreg=False,
                hbm_stream=True,
            )
            np.testing.assert_array_equal(np.asarray(got), np.asarray(ref))

        # 3. TPU7x AOT lowering checks for hbm393 (EP=16) and B2_POW2_CHUNKS=1 + auto (EP=8).
        sd = jax.ShapeDtypeStruct
        base_env = {
            "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
            "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
            "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
            "SGLANG_TPU_MUSE_KERNEL_SHORT_PREFILL_TILES": "1",
            "SGLANG_TPU_MUSE_KERNEL_FP8_LAYERS": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_ROUTER_HILO_PRE": "1",
            "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
            "SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER": "1",
            "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_MODE": "q_block",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
            "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_B1_B2_PREPACK": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_FP8_LHS": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_SINGLE_WRITE": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "auto",
            "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
            "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
            "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
            "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
            "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
            "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
            "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
            "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
            "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
            "SGLANG_TPU_MUSE_KERNEL_VECTORIZED_DEQUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_REBALANCE": "0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "131072",
        }
        in_sp = (
            P("model", None), P("model", None), *((P(),) * 8),
            *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
        )
        with _tpu7x_cpu_context(interpret=False):
            for ep, topo_name, e_base, e_rep, t_loc, must_in, must_not in (
                (
                    8, "tpu7x=2x2x1", 32, 6, 2048,
                    ["r0_512", "r512_1536", "r1536_2048"],
                    ["r1024_1536"],
                ),
                (
                    8, "tpu7x=2x2x1", 32, 6, 4096,
                    ["r0_512", "r512_1536", "r1536_3584", "r3584_4096"],
                    ["r2048_3584"],
                ),
                (
                    16, "tpu7x=2x2x2", 16, 8, 8192,
                    ["pallas_bitonic_sort_decode_32768_hbm393216_rot", "pallas_bitonic_sort_decode_32768_out262144_rot"],
                    ["pallas_bitonic_sort_decode_32768_out393216_rot"],
                ),
            ):
                e_loc = e_base + e_rep
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                mesh = Mesh(np.array(topo.devices).reshape(ep), ("model",))
                sh_r, sh_m, sh_m0 = NamedSharding(mesh, P()), NamedSharding(mesh, P("model")), NamedSharding(mesh, P("model", None))
                specs = (
                    sd((ep * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                    sd((ep * t_loc, 8192), jnp.float32, sharding=sh_m0),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep * e_loc, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 8, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((ep * e_loc, 8, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep,), jnp.int32, sharding=sh_m),
                    sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((1,), jnp.int32, sharding=sh_r),
                )
                env = {
                    **base_env,
                    "SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK": ("1" if ep == 8 else "0"),
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS": str(e_rep),
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_SPEC": "1",
                }
                with mock.patch.dict(os.environ, env):
                    comp = jax.jit(
                        jax.shard_map(
                            lambda *x: pipeline.fused_moe_full_bridge_and_ffn(
                                *x[:22],
                                mesh=mesh,
                                router_mode="bf16_hilo_pre",
                                b2_layout="nstream",
                                b2_two_half=True,
                                b2_deq0_first=True,
                                hoist_routing=True,
                                d_layout="4slab",
                                d_tok_tile=128,
                                d_fp8_unpool=True,
                                d_emit_static_fp8_attn_in=True,
                                in_shard_map=True,
                                b2_deq0_new_buffer=True,
                                valid_tokens=x[22],
                                topk_prune_cfg=None,
                                eplb_mode="q_block",
                                causal_chunk_stream=True,
                                causal_chunk_spec="1",
                            ),
                            mesh=mesh,
                            in_specs=in_sp,
                            out_specs=(P("model", None),) * 4,
                            check_vma=False,
                        )
                    ).lower(*specs).compile()
                txt = comp.as_text()
                for tag in must_in:
                    assert tag in txt, f"EP={ep} T={t_loc} missing {tag}"
                for tag in must_not:
                    assert tag not in txt, f"EP={ep} T={t_loc} unexpected {tag}"
                del comp
                jax.clear_caches()
                py_gc.collect()
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_w47_3d_wpool_wunpool_stack_no_psum_aot_and_guards() -> None:
    """Verify w88 3D wpool/wunpool stack indexing, zero all-reduce check, concat, and negative guards."""
    import gc as py_gc
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline

    sd = jax.ShapeDtypeStruct
    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
        "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
        "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
        "SGLANG_TPU_MUSE_KERNEL_SHORT_PREFILL_TILES": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP8_LAYERS": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_ROUTER_HILO_PRE": "1",
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER": "1",
        "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_MODE": "q_block",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
        "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_B1_B2_PREPACK": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_FP8_LHS": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_SINGLE_WRITE": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": (
            "8192:1024,2048,2048,2048,1024;4096:512,1536,1536,512;"
            "3072:512,1024,1024,512;2048:512,512,512,512;"
            "1536:256,512,512,256;1024:512,512;512:256,256"
        ),
        "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
        "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
        "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
        "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
        "SGLANG_TPU_MUSE_KERNEL_VECTORIZED_DEQUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_REBALANCE": "0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "131072",
    }
    in_sp = (
        P("model", None), P("model", None), *((P(),) * 8),
        *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
    )
    try:
        with _tpu7x_cpu_context(interpret=False):
            for ep, topo_name, e_base, e_rep, t_loc, forbid in (
                (8, "tpu7x=2x2x1", 32, 2, 512, ()),
                (8, "tpu7x=2x2x1", 32, 2, 2048, ()),
                (16, "tpu7x=2x2x2", 16, 2, 512, ()),
                (16, "tpu7x=2x2x2", 16, 2, 2048, ("all-reduce",)),
            ):
                e_loc = e_base + e_rep
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                mesh = Mesh(np.array(topo.devices).reshape(ep), ("model",))
                sh_r, sh_m, sh_m0 = NamedSharding(mesh, P()), NamedSharding(mesh, P("model")), NamedSharding(mesh, P("model", None))
                specs = (
                    sd((ep * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                    sd((ep * t_loc, 8192), jnp.float32, sharding=sh_m0),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((4, 8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep * e_loc, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 8, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((ep * e_loc, 8, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep, 2), jnp.int32, sharding=sh_m),
                    sd((4, 4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((1,), jnp.int32, sharding=sh_r),
                )
                env = {
                    **base_env,
                    "SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK": ("1" if ep == 8 else "0"),
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS": str(e_rep),
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": "1",
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_SPEC": "1",
                }
                with mock.patch.dict(os.environ, env):
                    comp = jax.jit(
                        jax.shard_map(
                            lambda *x: pipeline.fused_moe_full_bridge_and_ffn(
                                *x[:22],
                                mesh=mesh,
                                router_mode="bf16_hilo_pre",
                                b2_layout="nstream",
                                b2_two_half=True,
                                b2_deq0_first=True,
                                hoist_routing=True,
                                d_layout="4slab",
                                d_tok_tile=128,
                                d_fp8_unpool=True,
                                d_emit_static_fp8_attn_in=True,
                                in_shard_map=True,
                                b2_deq0_new_buffer=True,
                                valid_tokens=x[22],
                                topk_prune_cfg=None,
                                eplb_mode="q_block",
                                causal_chunk_stream=True,
                                causal_chunk_spec="1",
                            ),
                            mesh=mesh,
                            in_specs=in_sp,
                            out_specs=(P("model", None),) * 4,
                            check_vma=False,
                        )
                    ).lower(*specs).compile()
                txt = comp.as_text()
                for ln in txt.splitlines():
                    if ("dynamic-slice(" in ln or "= slice(" in ln) and "f8e4m3fn" in ln:
                        assert "8192,4096" not in ln and "4096,8192" not in ln, (
                            f"EP={ep} T={t_loc} unexpected wpool/wunpool slice: {ln}"
                        )
                    if ep == 16 and t_loc == 512 and "dynamic-update-slice(" in ln and "f8e4m3fn" in ln:
                        assert "16,16384,128" not in ln and "8192,32,128" not in ln, (
                            f"EP={ep} T={t_loc} unexpected hs_buf DUS: {ln}"
                        )
                for tok in forbid:
                    assert tok not in txt, f"EP={ep} T={t_loc} unexpected {tok}"
                del comp
                jax.clear_caches()
                py_gc.collect()

            topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
            mesh8 = Mesh(np.array(topo8.devices).reshape(8), ("model",))
            sh_r8, sh_m8, sh_m08 = NamedSharding(mesh8, P()), NamedSharding(mesh8, P("model")), NamedSharding(mesh8, P("model", None))
            bad_specs = (
                sd((8 * 512, 8192), jnp.bfloat16, sharding=sh_m08),
                sd((8 * 512, 8192), jnp.float32, sharding=sh_m08),
                sd((8192,), jnp.float32, sharding=sh_r8),
                sd((8192,), jnp.float32, sharding=sh_r8),
                sd((8192,), jnp.bfloat16, sharding=sh_r8),
                sd((8192, 256), jnp.bfloat16, sharding=sh_r8),
                sd((256,), jnp.float32, sharding=sh_r8),
                sd((4, 8192, 4096), jnp.float8_e4m3fn, sharding=sh_r8),
                sd((4096,), jnp.float32, sharding=sh_r8),
                sd((4096,), jnp.bfloat16, sharding=sh_r8),
                sd((8 * 34, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m8),
                sd((8 * 34, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m8),
                sd((8 * 34, 8, 8192), jnp.bfloat16, sharding=sh_m8),
                sd((8 * 34, 8, 4096), jnp.bfloat16, sharding=sh_m8),
                sd((4096,), jnp.bfloat16, sharding=sh_r8),
                sd((8,), jnp.int32, sharding=sh_m8),
                sd((4, 4096, 8192), jnp.float8_e4m3fn, sharding=sh_r8),
                sd((8192,), jnp.float32, sharding=sh_r8),
                sd((8192,), jnp.bfloat16, sharding=sh_r8),
                sd((8192,), jnp.float32, sharding=sh_r8),
                sd((8192,), jnp.float32, sharding=sh_r8),
                sd((8192,), jnp.bfloat16, sharding=sh_r8),
                sd((1,), jnp.int32, sharding=sh_r8),
            )
            try:
                with mock.patch.dict(os.environ, base_env):
                    jax.jit(
                        jax.shard_map(
                            lambda *x: pipeline.fused_moe_full_bridge_and_ffn(
                                *x[:22],
                                mesh=mesh8,
                                router_mode="bf16_hilo_pre",
                                b2_layout="nstream",
                                b2_two_half=True,
                                b2_deq0_first=True,
                                hoist_routing=True,
                                d_layout="4slab",
                                d_tok_tile=128,
                                d_fp8_unpool=True,
                                d_emit_static_fp8_attn_in=True,
                                in_shard_map=True,
                                b2_deq0_new_buffer=True,
                                valid_tokens=x[22],
                                eplb_mode="q_block",
                            ),
                            mesh=mesh8,
                            in_specs=in_sp,
                            out_specs=(P("model", None),) * 4,
                            check_vma=False,
                        )
                    ).lower(*bad_specs)
            except ValueError:
                pass
            else:
                raise AssertionError("Expected ValueError for 3D wpool/wunpool with 1D group_offset")
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_w48_global_topk_u8_xor1_ag_aot_and_interpret_0ulp() -> None:
    """Verify w89 xor1_bridge_all_gather global_topk_u8 Interpret 0-ULP (incl. EP=8 pad32) & AOT contracts."""
    import gc as py_gc
    import os
    from unittest import mock
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261289)
    try:
        with _tpu7x_cpu_context(interpret=eager_interp):
            for ep, t_loc in ((8, 256), (8, 512), (8, 1024), (16, 512)):
                devs = np.array(jax.devices()[:ep])
                mesh = Mesh(devs, ("model",))
                tk_np = rng.integers(0, 256, size=(ep, t_loc, 8), dtype=np.uint8)
                tw_np = rng.uniform(0.05, 0.5, size=(ep, t_loc, 8)).astype(np.float32)
                tk_sh = jax.device_put(jnp.asarray(tk_np), NamedSharding(mesh, P("model", None, None)))
                tw_sh = jax.device_put(jnp.asarray(tw_np), NamedSharding(mesh, P("model", None, None)))

                def _run_ag(tk_in, tw_in):
                    _, g_u8, _ = pipeline._finalize_topk_prune_and_ag(
                        tk_in[0],
                        tw_in[0],
                        None,
                        axis_name="model",
                        t_local=t_loc,
                        topk=8,
                    )
                    return g_u8[None]

                out = jax.jit(
                    jax.shard_map(
                        _run_ag,
                        mesh=mesh,
                        in_specs=(P("model", None, None), P("model", None, None)),
                        out_specs=P("model", None, None),
                        check_vma=False,
                    )
                )(tk_sh, tw_sh)
                expected = np.broadcast_to(tk_np.reshape(1, ep * t_loc, 8), (ep, ep * t_loc, 8))
                np.testing.assert_array_equal(np.asarray(out), expected)

        sd = jax.ShapeDtypeStruct
        base_env = {
            "SGLANG_TPU_MUSE_KERNEL_ENABLED": "1",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_GLUE": "1",
            "SGLANG_TPU_MUSE_KERNEL_FLATTEN_BS_META": "1",
            "SGLANG_TPU_MUSE_KERNEL_SKIP_PAD_MOE_TOKENS": "1",
            "SGLANG_TPU_MUSE_KERNEL_SHORT_PREFILL_TILES": "1",
            "SGLANG_TPU_MUSE_KERNEL_FP8_LAYERS": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_LAYOUT_DEQUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_ROUTER_HILO_PRE": "1",
            "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
            "SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER": "1",
            "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "1",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_MODE": "q_block",
            "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
            "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_B1_B2_PREPACK": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_POW2_CHUNKS": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_PACK_BF16_SCALE": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_FP8_LHS": "1",
            "SGLANG_TPU_MUSE_KERNEL_B2_SINGLE_WRITE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
            "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
            "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
            "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
            "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
            "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
            "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
            "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
            "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
            "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
            "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
            "SGLANG_TPU_MUSE_KERNEL_VECTORIZED_DEQUANT": "1",
            "SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_REBALANCE": "0",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "",
            "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "131072",
        }
        in_sp = (
            P("model", None), P("model", None), *((P(),) * 8),
            *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
        )
        with _tpu7x_cpu_context(interpret=False):
            for ep, topo_name, e_base, e_rep, t_loc, pipe_spec, must_call in (
                (8, "tpu7x=2x2x1", 32, 2, 256, "fused", "xor1_bridge_ag_tp8_pipe_32x128_uint8"),
                (8, "tpu7x=2x2x1", 32, 2, 512, "auto", "xor1_bridge_ag_tp8_pipe_32x128_uint8"),
                (8, "tpu7x=2x2x1", 32, 2, 512, "512:256,256", "xor1_bridge_ag_tp8_pipe_32x128_uint8"),
                (8, "tpu7x=2x2x1", 32, 2, 1024, "auto", "ag_1stage_hh_tp8_64x128_uint8"),
                (8, "tpu7x=2x2x1", 32, 2, 4096, "auto", "ag_1stage_vh_tp8_256x128_uint8"),
                (16, "tpu7x=2x2x2", 16, 2, 512, "fused", "ag_1stage_hh_tp16_32x128_uint8"),
                (16, "tpu7x=2x2x2", 16, 2, 512, "512:256,256", "ag_1stage_hh_tp16_32x128_uint8"),
                (16, "tpu7x=2x2x2", 16, 2, 1024, "1024:512,512", "ag_1stage_hh_tp16_64x128_uint8"),
            ):
                e_loc = e_base + e_rep
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                mesh = Mesh(np.array(topo.devices).reshape(ep), ("model",))
                sh_r, sh_m, sh_m0 = NamedSharding(mesh, P()), NamedSharding(mesh, P("model")), NamedSharding(mesh, P("model", None))
                specs = (
                    sd((ep * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                    sd((ep * t_loc, 8192), jnp.float32, sharding=sh_m0),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((4, 8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep * e_loc, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 8, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((ep * e_loc, 8, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep, 2), jnp.int32, sharding=sh_m),
                    sd((4, 4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((1,), jnp.int32, sharding=sh_r),
                )
                env = {
                    **base_env,
                    "SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK": ("1" if ep == 8 else "0"),
                    "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS": str(e_rep),
                    "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": pipe_spec,
                }
                with mock.patch.dict(os.environ, env):
                    comp = jax.jit(
                        jax.shard_map(
                            lambda *x: pipeline.fused_moe_full_bridge_and_ffn(
                                *x[:22],
                                mesh=mesh,
                                router_mode="bf16_hilo_pre",
                                b2_layout="nstream",
                                b2_two_half=True,
                                b2_deq0_first=True,
                                hoist_routing=True,
                                d_layout="4slab",
                                d_tok_tile=128,
                                d_fp8_unpool=True,
                                d_emit_static_fp8_attn_in=True,
                                in_shard_map=True,
                                b2_deq0_new_buffer=True,
                                valid_tokens=x[22],
                                topk_prune_cfg=None,
                                eplb_mode="q_block",
                            ),
                            mesh=mesh,
                            in_specs=in_sp,
                            out_specs=(P("model", None),) * 4,
                            check_vma=False,
                        )
                    ).lower(*specs).compile()
                txt = comp.as_text()
                assert must_call in txt, f"EP={ep} T={t_loc} {pipe_spec} missing {must_call}"
                u8_ags = [ln for ln in txt.splitlines() if "all-gather(" in ln and "u8[" in ln]
                assert not u8_ags, f"EP={ep} T={t_loc} {pipe_spec} unexpected u8 all-gather: {u8_ags}"
                del comp
                jax.clear_caches()
                py_gc.collect()
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_w90_ep16_t2048_bitonic_stage_a_dispatch_and_0ulp() -> None:
    """Verify EP=16 t=2048 uses bitonic_stage_a=False (rk=False & rk=True), t=3072 keeps True, and 0-ULP race-detected parity."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import pipeline, routing_pallas

    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_D": "1",
        "SGLANG_TPU_MUSE_KERNEL_FUSED_GMM_RS": "1",
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
        "SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "2",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
        "SGLANG_TPU_MUSE_KERNEL_XOR1_BRIDGE_AG": "3",
        "SGLANG_TPU_MUSE_KERNEL_XOR1_AG_MOE": "2",
        "SGLANG_TPU_MUSE_KERNEL_FP4_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_FP8_LHS_QBS": "4096",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SCOPED_W4A8": "8",
        "SGLANG_TPU_MUSE_KERNEL_FP4_ACC_MODE": "3",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STRIP_N": "256",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FAST_LHS_QUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_FLQ_ZERO_RMW": "3",
        "SGLANG_TPU_MUSE_KERNEL_GMM_DIRECT_SILU": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_GATHER_2AHEAD": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_ROW_BUCKETS": "4",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
        "SGLANG_TPU_MUSE_KERNEL_GMM_INTERLEAVE_RS": "12",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PACK_U16_LHS": "-1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_PREQUANT_LHS_FP8": "6",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_GMM2_LHS": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_GMM_WEIGHT_LOOKAHEAD": "2",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_GMM_TILES": "256,4096,4096,4096,4096,2,1",
        "SGLANG_TPU_MUSE_KERNEL_VECTORIZED_DEQUANT": "1",
        "SGLANG_TPU_MUSE_KERNEL_SKIP_PRECOMPUTED_METADATA": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_CHIPMATE_REBALANCE": "0",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_TOPK_PRUNE": "",
        "SGLANG_TPU_MUSE_KERNEL_GMM_SMEM_WINDOW_ROWS": "131072",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_EPLB_REPLICAS": "8",
        "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": "auto",
        "SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK": "0",
    }
    ep, e_base, e_rep = 16, 16, 8
    e_loc = e_base + e_rep
    sd = lambda shp, dt, sharding: jax.ShapeDtypeStruct(shp, dt, sharding=sharding)
    in_sp = (
        P("model", None), P("model", None), *((P(),) * 8),
        *((P("model"),) * 4), P(), P("model"), *((P(),) * 7),
    )

    real_qbsf = routing_pallas.pallas_fused_qblock_sortfree_route
    recorded: list[tuple[int, bool, bool]] = []

    def _spy_qbsf(*args, **kwargs):
        ug = args[0]
        recorded.append((
            int(ug.shape[0]) // int(kwargs["ep_size"]),
            bool(kwargs.get("return_rank_cnts", False)),
            bool(kwargs.get("bitonic_stage_a", False)),
        ))
        return real_qbsf(*args, **kwargs)

    try:
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        mesh = Mesh(np.array(topo.devices).reshape(ep), ("model",))
        sh_r, sh_m, sh_m0 = NamedSharding(mesh, P()), NamedSharding(mesh, P("model")), NamedSharding(mesh, P("model", None))
        with (
            _tpu7x_cpu_context(interpret=False),
            mock.patch.object(routing_pallas, "pallas_fused_qblock_sortfree_route", side_effect=_spy_qbsf),
        ):
            for t_loc, ccs in ((2048, False), (8192, True)):
                recorded.clear()
                specs = (
                    sd((ep * t_loc, 8192), jnp.bfloat16, sharding=sh_m0),
                    sd((ep * t_loc, 8192), jnp.float32, sharding=sh_m0),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192, 256), jnp.bfloat16, sharding=sh_r),
                    sd((256,), jnp.float32, sharding=sh_r),
                    sd((8192, 4096), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((4096,), jnp.float32, sharding=sh_r),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep * e_loc, 4096, 8192), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 4096, 4096), jnp.float4_e2m1fn, sharding=sh_m),
                    sd((ep * e_loc, 8, 8192), jnp.bfloat16, sharding=sh_m),
                    sd((ep * e_loc, 8, 4096), jnp.bfloat16, sharding=sh_m),
                    sd((4096,), jnp.bfloat16, sharding=sh_r),
                    sd((ep,), jnp.int32, sharding=sh_m),
                    sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.float32, sharding=sh_r),
                    sd((8192,), jnp.bfloat16, sharding=sh_r),
                    sd((1,), jnp.int32, sharding=sh_r),
                )
                env = {
                    **base_env,
                    "SGLANG_TPU_MUSE_KERNEL_B2_PIPE_CHUNKS": ("auto" if ccs else "fused"),
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_STREAM": ("1" if ccs else "0"),
                    "SGLANG_TPU_MUSE_KERNEL_CAUSAL_CHUNK_SPEC": ("1" if ccs else ""),
                }
                with mock.patch.dict(os.environ, env):
                    comp = jax.jit(
                        jax.shard_map(
                            lambda *x, _ccs=ccs: pipeline.fused_moe_full_bridge_and_ffn(
                                *x[:22],
                                mesh=mesh,
                                router_mode="bf16_hilo_pre",
                                b2_layout="nstream",
                                b2_two_half=True,
                                b2_deq0_first=True,
                                hoist_routing=True,
                                d_layout="4slab",
                                d_tok_tile=128,
                                d_fp8_unpool=True,
                                d_emit_static_fp8_attn_in=True,
                                in_shard_map=True,
                                b2_deq0_new_buffer=True,
                                valid_tokens=x[22],
                                topk_prune_cfg=None,
                                eplb_mode="q_block",
                                causal_chunk_stream=_ccs,
                                causal_chunk_spec=("1" if _ccs else ""),
                            ),
                            mesh=mesh,
                            in_specs=in_sp,
                            out_specs=(P("model", None),) * 4,
                            check_vma=False,
                        )
                    ).lower(*specs).compile()
                del comp
                if t_loc == 2048:
                    assert (2048, False, False) in recorded, f"T=2048 recorded={recorded}"
                else:
                    assert (2048, True, False) in recorded, f"T=8192 chunk0 recorded={recorded}"
                    assert (3072, True, True) in recorded, f"T=8192 chunk1 recorded={recorded}"
                jax.clear_caches()
                py_gc.collect()

        devs = jax.devices("cpu")
        assert len(devs) >= 16, f"Need 16 CPU devices, got {len(devs)}"
        real_pallas = pl.pallas_call

        def _eager_nan_pallas(*args, **kwargs):
            kwargs["interpret"] = pltpu.InterpretParams(
                dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
            )
            return real_pallas(*args, **kwargs)

        rng = np.random.default_rng(9090)
        t_tok = 2048
        ug = jnp.asarray(rng.integers(0, ep * e_base, size=(ep * t_tok, 8), dtype=np.uint8), dtype=jnp.uint8)
        ul = ug[3 * t_tok : 4 * t_tok]
        go = jnp.int32(3 * e_loc)
        me = jnp.int32(3)
        vt = jnp.array([ep * t_tok - 19], jnp.int32)
        with (
            mock.patch("sglang_tpu.pallas_export.get_torch_tpu_device_kind", return_value="TPU v7"),
            tpu_info_for_cpu_export(),
            mock.patch.object(pl, "pallas_call", _eager_nan_pallas),
            jax.default_device(devs[0]),
        ):
            for rk in (False, True):
                kw = dict(
                    ep_size=ep, num_local_experts=e_loc, num_base_local=e_base, topk=8, quantum=128,
                    has_pad_sentinel=True, zero_local_start=True, native_pack=True, compact_rotate_rs=True,
                    skip_sentinel_bucket=True, return_rank_cnts=rk, fast_stage_b=True, omit_omid_on_tier0=True,
                )
                o0 = real_qbsf(ug, ul, go, me, vt, **kw, bitonic_stage_a=False)
                o1 = real_qbsf(ug, ul, go, me, vt, **kw, bitonic_stage_a=True)
                for idx in (0, 1, 2, 3, 4):
                    np.testing.assert_array_equal(np.asarray(o0[idx]), np.asarray(o1[idx]))
                assert int(o0[5][2]) == int(o1[5][2])
                np.testing.assert_array_equal(np.asarray(o0[5][0]), np.asarray(o1[5][0]))
    finally:
        jax.clear_caches()
        py_gc.collect()
