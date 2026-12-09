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
        (topo_4c, 8, 38, 8192, True, [], ["pallas_fused_qb_sf_"]),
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
    assert not pipeline._allow_fused_qblock_sortfree_route(
        1, sortfree_prefill=True, compact_local_sort=1, has_topk_prune=False,
        needs_moe_micro_chunk=False, eff_cm_pipe=False, ccs_ok=True,
        eplb_mode="q_block", num_local_experts=36, num_base_local=32,
        ep_size=8, t_tok=2048, topk=8, quantum=128, eff_hoist_routing=True,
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
                (topo_8c, 16, 24, 1024, False, ["pallas_fused_qb_sf_tg16384_ep16_el24_o32r256", "xor1_bridge_ag_tp16_pipe_64x128_uint8"]),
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
