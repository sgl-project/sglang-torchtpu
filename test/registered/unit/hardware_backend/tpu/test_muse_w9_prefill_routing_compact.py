# SPDX-License-Identifier: Apache-2.0
"""Unit, TPU7x Mosaic lowering, and skewed numerical parity tests for Wave-10 Prefill Routing."""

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

_NEW_W10_FLAGS = (
    "SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK",
    "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT",
)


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


def test_w10_routing_flags_default_off_and_dot_get_hygiene():
    """Verify new flags default strictly OFF, use .get() everywhere, and key _w8_carb_cache_tag."""
    from sglang_tpu.muse_prefill_kernels.integration import _w8_carb_cache_tag

    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK.get() is False
    assert tpu_envs.SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT.get() == 0

    base_tag = _w8_carb_cache_tag()
    with mock.patch.dict(
        os.environ, {"SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK": "1"}
    ):
        tag_rnp = _w8_carb_cache_tag()
    with mock.patch.dict(
        os.environ, {"SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1"}
    ):
        tag_cls1 = _w8_carb_cache_tag()
    with mock.patch.dict(
        os.environ, {"SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "2"}
    ):
        tag_cls2 = _w8_carb_cache_tag()
    assert len({base_tag, tag_rnp, tag_cls1, tag_cls2}) == 4

    repo = pathlib.Path(__file__).resolve().parents[5]
    checked = set(_NEW_W10_FLAGS)
    for rel in (
        "sglang_tpu/muse_prefill_kernels/moe_bridge_kernels/routing_pallas.py",
        "sglang_tpu/muse_prefill_kernels/moe_bridge_kernels/pipeline.py",
        "sglang_tpu/muse_prefill_kernels/integration.py",
    ):
        tree = ast.parse((repo / rel).read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in checked:
                has_get = any(
                    isinstance(c, ast.Call)
                    and isinstance(c.func, ast.Attribute)
                    and c.func.attr == "get"
                    and c.func.value is node
                    for c in ast.walk(tree)
                )
                assert has_get, f"{rel}:{node.lineno} accesses {node.attr} without .get()"


@pytest.mark.parametrize("t_local", [2048, 3072])
@pytest.mark.parametrize("has_pad_sentinel", [False, True])
def test_routing_native_pack_tpu7x_lowering_and_exact_parity(
    t_local: int, has_pad_sentinel: bool
):
    """Verify (8, 128)-native packing eliminates stablehlo.pad and matches stock bit-for-bit."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax import export

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        pallas_local_inv_perm_and_counts,
    )

    ep_size = 8
    num_local_experts = 34
    t_global = ep_size * t_local
    total_buckets = ep_size * num_local_experts + (1 if has_pad_sentinel else 0)

    with _tpu7x_cpu_context(interpret=False):
        stock_exp = export.export(
            jax.jit(
                lambda l, g, go, me: pallas_local_inv_perm_and_counts(
                    l,
                    g,
                    go,
                    me,
                    ep_size=ep_size,
                    num_local_experts=num_local_experts,
                    total_id_buckets=total_buckets,
                    has_pad_sentinel=has_pad_sentinel,
                    native_pack=False,
                )
            ),
            platforms=("tpu",),
        )(
            jax.ShapeDtypeStruct((t_local, 8), jnp.int32),
            jax.ShapeDtypeStruct((t_global, 8), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.int32),
        )
        assert "stablehlo.pad" in stock_exp.mlir_module()

        with mock.patch.dict(
            os.environ, {"SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK": "1"}
        ):
            nat_exp = export.export(
                jax.jit(
                    lambda l, g, go, me: pallas_local_inv_perm_and_counts(
                        l,
                        g,
                        go,
                        me,
                        ep_size=ep_size,
                        num_local_experts=num_local_experts,
                        total_id_buckets=total_buckets,
                        has_pad_sentinel=has_pad_sentinel,
                    )
                ),
                platforms=("tpu",),
            )(
                jax.ShapeDtypeStruct((t_local, 8), jnp.int32),
                jax.ShapeDtypeStruct((t_global, 8), jnp.int32),
                jax.ShapeDtypeStruct((), jnp.int32),
                jax.ShapeDtypeStruct((), jnp.int32),
            )
        nat_mlir = nat_exp.mlir_module()
        assert "stablehlo.pad" not in nat_mlir
        assert f"pallas_moe_sortfree_route_np_tl{t_local}" in nat_mlir

    rng = np.random.default_rng(1000 + t_local + int(has_pad_sentinel))
    raw_g = rng.integers(0, ep_size * num_local_experts, size=(t_global, 8), dtype=np.int32)
    if has_pad_sentinel:
        raw_g[-256:, :] = ep_size * num_local_experts
    my_rank = 3
    g_ids = jnp.asarray(raw_g)
    l_ids = g_ids[my_rank * t_local : (my_rank + 1) * t_local]
    go_val = jnp.int32(my_rank * num_local_experts)
    me_val = jnp.int32(my_rank)

    with _tpu7x_cpu_context(interpret=True):
        ref_outs = pallas_local_inv_perm_and_counts(
            l_ids,
            g_ids,
            go_val,
            me_val,
            ep_size=ep_size,
            num_local_experts=num_local_experts,
            total_id_buckets=total_buckets,
            has_pad_sentinel=has_pad_sentinel,
            native_pack=False,
        )
        with mock.patch.dict(
            os.environ, {"SGLANG_TPU_MUSE_KERNEL_ROUTING_NATIVE_PACK": "1"}
        ):
            got_outs = pallas_local_inv_perm_and_counts(
                l_ids,
                g_ids,
                go_val,
                me_val,
                ep_size=ep_size,
                num_local_experts=num_local_experts,
                total_id_buckets=total_buckets,
                has_pad_sentinel=has_pad_sentinel,
            )

    for idx, (r, g) in enumerate(zip(ref_outs, got_outs)):
        assert np.array_equal(
            np.asarray(r), np.asarray(g)
        ), f"Output {idx} diverged for t_local={t_local}, sentinel={has_pad_sentinel}"


@pytest.mark.parametrize("t_global", [8192, 16384, 24576, 32768])
@pytest.mark.parametrize("compact_mode", [1, 2])
@pytest.mark.parametrize("rotate_rs", [False, True])
def test_compact_local_sort_tpu7x_lowering_zero_scatter(
    t_global: int, compact_mode: int, rotate_rs: bool
):
    """Verify COMPACT_LOCAL_SORT={1,2} lowers cleanly on TPU7x with zero scatter ops."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax import export

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        compute_block_scatter_routing,
    )

    ep_size = 8
    num_local_experts = 34
    hdr_len = 2 + ep_size + num_local_experts * ep_size
    rot_env = "2" if rotate_rs else "0"

    with (
        _tpu7x_cpu_context(interpret=False),
        mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
                "SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": rot_env,
                "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": str(compact_mode),
            },
        ),
    ):
        exp = export.export(
            jax.jit(
                lambda g, go, me, gs, hdr, tr: compute_block_scatter_routing(
                    g,
                    go,
                    me,
                    ep_size=ep_size,
                    num_local_experts=num_local_experts,
                    topk=8,
                    precomputed_counts=(gs, hdr, tr),
                )
            ),
            platforms=("tpu",),
        )(
            jax.ShapeDtypeStruct((t_global, 8), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.int32),
            jax.ShapeDtypeStruct((ep_size * num_local_experts,), jnp.int32),
            jax.ShapeDtypeStruct((hdr_len,), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.int32),
        )
        mlir = exp.mlir_module()
        assert "stablehlo.scatter" not in mlir
        if compact_mode == 1:
            assert f"pallas_compact_local_keys_tg{t_global}_el{num_local_experts}" in mlir


@pytest.mark.parametrize("t_global", [16384, 24576])
@pytest.mark.parametrize("rotate_rs", [False, True])
def test_compact_local_sort_all_tiers_and_100pct_skew_parity(
    t_global: int, rotate_rs: bool
):
    """Verify bit-exact lhs_indices parity across Tier 0 (32k), Tier 1 (64k), burst skew, and 100% skew."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        compute_block_scatter_routing,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        pallas_compact_local_packed_keys,
    )

    ep_size = 8
    num_local_experts = 34
    my_rank = 2
    go_py = my_rank * num_local_experts
    go_val = jnp.int32(go_py)
    me_val = jnp.int32(my_rank)
    dummy_gs = jnp.zeros((ep_size * num_local_experts,), dtype=jnp.int32)
    dummy_hdr = jnp.zeros((2 + ep_size + num_local_experts * ep_size,), dtype=jnp.int32)
    dummy_tr = jnp.int32(0)
    rot_env = "2" if rotate_rs else "0"

    rng = np.random.default_rng(2026 + t_global + int(rotate_rs))

    # Build 5 distributions covering all 3 tiers + localized macro-block overflow + 100% single-expert skew!
    cases: list[tuple[str, np.ndarray, set[int]]] = []

    # Case 1: Uniform -> Tier 0 (<= 32,768)
    cases.append(
        (
            "uniform_tier0",
            rng.integers(0, ep_size * num_local_experts, size=(t_global, 8), dtype=np.int32),
            {0},
        )
    )

    # Case 2: Medium chip skew (~42k at 24k, ~38k at 16k) -> Tier 1 (64k)
    med = rng.integers(0, ep_size * num_local_experts, size=(t_global, 8), dtype=np.int32)
    target_frac = 0.14 if t_global == 24576 else 0.20
    m_med = rng.random((t_global, 8)) < target_frac
    med = np.where(m_med, go_py + (med % num_local_experts), med).astype(np.int32)
    cases.append(("medium_skew_tier1", med, {1}))

    # Case 3: Localized macro-block 0 burst (> 40*128 = 5,120 local hits inside tokens 0..2047)
    # is dispersed by Stage-1 strided 8-row sampling out of Tier 2 into the minimum viable tier
    # (`Tier 0` when loc_total <= 32,768 at T=16K, `Tier 1` when loc_total ~34.7k > 32,768 at T=24K).
    burst = rng.integers(0, ep_size * num_local_experts, size=(t_global, 8), dtype=np.int32)
    burst[:1500, :] = go_py + (burst[:1500, :] % num_local_experts)
    cases.append(
        ("localized_burst_dispersed_below_tier2", burst, {0 if t_global == 16384 else 1})
    )

    # Case 4: Heavy > 64k global skew (~80k local hits) -> Tier 2
    heavy = rng.integers(0, ep_size * num_local_experts, size=(t_global, 8), dtype=np.int32)
    m_hvy = rng.random((t_global, 8)) < 0.45
    heavy = np.where(m_hvy, go_py + (heavy % num_local_experts), heavy).astype(np.int32)
    cases.append(("heavy_skew_tier2", heavy, {2}))

    # Case 5: 100% single-expert adversarial skew (all T_global * 8 entries -> Expert go_py!) -> Tier 2
    all_one = np.full((t_global, 8), go_py, dtype=np.int32)
    cases.append(("all_single_expert_100pct", all_one, {2}))

    # Pre-compile each (compact_mode, use_precomp) CPU Interpret callable once across all 5
    # distributions so Tier-1 64K Pallas Interpret compiles once per config instead of 5x.
    with (
        _tpu7x_cpu_context(interpret=True),
        mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
                "SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": rot_env,
                "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "0",
            },
        ),
    ):
        ref_fn = jax.jit(
            lambda g: compute_block_scatter_routing(
                g,
                go_val,
                me_val,
                ep_size=ep_size,
                num_local_experts=num_local_experts,
                topk=8,
                precomputed_counts=(dummy_gs, dummy_hdr, dummy_tr),
            )[0]
        )
        tier_fn = jax.jit(
            lambda g: pallas_compact_local_packed_keys(
                g,
                go_val,
                me_val,
                num_local_experts=num_local_experts,
                ep_size=ep_size,
                rotate_rs=rotate_rs,
            )[2]
        )
        ref_results: list[tuple[str, jnp.ndarray, int, np.ndarray]] = []
        seen_tiers: set[int] = set()
        for name, arr_np, expected_tiers in cases:
            g_ids = jnp.asarray(arr_np)
            rel = arr_np.reshape(-1) - go_py
            loc_total = int(np.sum((rel >= 0) & (rel < num_local_experts)))
            lhs_ref = ref_fn(g_ids)
            tier_val = tier_fn(g_ids)
            tier_int = int(tier_val)
            assert tier_int in expected_tiers, (
                f"{name} tg={t_global}: expected tier in {expected_tiers}, got {tier_int} "
                f"(loc_total={loc_total})"
            )
            seen_tiers.add(tier_int)
            ref_results.append((name, g_ids, loc_total, np.asarray(lhs_ref)))

    for compact_mode in (1, 2):
        for counts_arg in ((dummy_gs, dummy_hdr, dummy_tr), None):
            if rotate_rs and counts_arg is None:
                continue
            with (
                _tpu7x_cpu_context(interpret=True),
                mock.patch.dict(
                    os.environ,
                    {
                        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
                        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER": "1",
                        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": rot_env,
                        "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": str(compact_mode),
                    },
                ),
            ):
                got_fn = jax.jit(
                    lambda g, _ca=counts_arg: compute_block_scatter_routing(
                        g,
                        go_val,
                        me_val,
                        ep_size=ep_size,
                        num_local_experts=num_local_experts,
                        topk=8,
                        precomputed_counts=_ca,
                    )[0]
                )
                for name, g_ids, loc_total, lhs_ref_np in ref_results:
                    lhs_got_np = np.asarray(got_fn(g_ids))
                    assert lhs_got_np.shape == lhs_ref_np.shape
                    # Every single index (including padded tail [loc_total:]) must be strictly in-bounds [0, t_global)!
                    assert int(lhs_got_np.min()) >= 0
                    assert int(lhs_got_np.max()) < t_global
                    assert np.array_equal(
                        lhs_ref_np[:loc_total], lhs_got_np[:loc_total]
                    ), (
                        f"Active lhs_indices mismatch on {name} tg={t_global} "
                        f"mode={compact_mode} rot={rotate_rs} loc_total={loc_total}"
                    )

    assert seen_tiers == {0, 1, 2}


def test_real_libtpu_tpu7x_aot_mosaic_compile():
    """Compile both new routing kernels with real libtpu.so on tpu7x=2x2x1 to catch any Mosaic codegen issue."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax.experimental import topologies

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        pallas_compact_local_packed_keys,
        pallas_local_inv_perm_and_counts,
    )

    try:
        topo = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
    except Exception as exc:
        pytest.skip(f"tpu7x AOT topology unavailable: {exc}")

    shd = jax.sharding.SingleDeviceSharding(topo.devices[0])
    with _tpu7x_cpu_context(interpret=False):
        c_route = (
            jax.jit(
                lambda l, g, go, me: pallas_local_inv_perm_and_counts(
                    l,
                    g,
                    go,
                    me,
                    ep_size=8,
                    num_local_experts=34,
                    total_id_buckets=273,
                    has_pad_sentinel=True,
                    native_pack=True,
                )
            )
            .trace(
                jax.ShapeDtypeStruct((3072, 8), jnp.int32, sharding=shd),
                jax.ShapeDtypeStruct((24576, 8), jnp.int32, sharding=shd),
                jax.ShapeDtypeStruct((), jnp.int32, sharding=shd),
                jax.ShapeDtypeStruct((), jnp.int32, sharding=shd),
            )
            .lower()
            .compile()
        )
        assert c_route is not None

        for rot in (False, True):
            c_comp = (
                jax.jit(
                    lambda g, go, me: pallas_compact_local_packed_keys(
                        g,
                        go,
                        me,
                        num_local_experts=34,
                        ep_size=8,
                        rotate_rs=rot,
                    )
                )
                .trace(
                    jax.ShapeDtypeStruct((24576, 8), jnp.int32, sharding=shd),
                    jax.ShapeDtypeStruct((), jnp.int32, sharding=shd),
                    jax.ShapeDtypeStruct((), jnp.int32, sharding=shd),
                )
                .lower()
                .compile()
            )
            assert c_comp is not None

        c_comp_ep16 = (
            jax.jit(
                lambda g, go, me: pallas_compact_local_packed_keys(
                    g,
                    go,
                    me,
                    num_local_experts=18,
                    ep_size=16,
                    rotate_rs=True,
                )
            )
            .trace(
                jax.ShapeDtypeStruct((24576, 8), jnp.int32, sharding=shd),
                jax.ShapeDtypeStruct((), jnp.int32, sharding=shd),
                jax.ShapeDtypeStruct((), jnp.int32, sharding=shd),
            )
            .lower()
            .compile()
        )
        assert c_comp_ep16 is not None


def test_strided_compact_qblock_r4_tier0_and_resolve_qblock_non_po2():
    """Verify q_block R=4 spatial concentration compacts into Tier 0 (0-ULP) and non-Po2 T>32K candidates."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        compute_block_scatter_routing,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        pallas_compact_local_packed_keys,
        resolve_qblock_params,
    )

    assert resolve_qblock_params(36864 * 8, 8, 256) == (96, 128)
    assert resolve_qblock_params(36864 * 8, 16, 256) == (96, 128)

    t_global, ep_size, num_local_experts = 24576, 8, 36
    rng = np.random.default_rng(777)
    g_np = rng.integers(0, ep_size * num_local_experts, size=(t_global, 8), dtype=np.int32)
    # Emulate R=4 q_block contiguous slab assignment: concentrate replica slots into tokens 0..6143
    # (exceeding old Stage-1 r_keep1=40 and Stage-2 quarter=8,192 limits while keeping rank total < 32K).
    g_np = np.where((g_np < num_local_experts), num_local_experts + (g_np % num_local_experts), g_np)
    g_np[:6144, :4] = rng.integers(0, num_local_experts, size=(6144, 4), dtype=np.int32)
    loc_total = int(np.sum(g_np < num_local_experts))
    assert loc_total <= 32768

    g_ids = jnp.asarray(g_np)
    go_val = jnp.int32(0)
    me_val = jnp.int32(0)
    dummy_gs = jnp.zeros((ep_size * num_local_experts,), dtype=jnp.int32)
    dummy_hdr = jnp.zeros((2 + ep_size + num_local_experts * ep_size,), dtype=jnp.int32)
    dummy_tr = jnp.int32(0)

    with (
        _tpu7x_cpu_context(interpret=True),
        mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
                "SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
                "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "0",
            },
        ),
    ):
        lhs_ref, *_ = compute_block_scatter_routing(
            g_ids,
            go_val,
            me_val,
            ep_size=ep_size,
            num_local_experts=num_local_experts,
            topk=8,
            precomputed_counts=(dummy_gs, dummy_hdr, dummy_tr),
        )

    with (
        _tpu7x_cpu_context(interpret=True),
        mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
                "SGLANG_TPU_MUSE_KERNEL_SORTFREE_SCATTER": "1",
                "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
                "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
            },
        ),
    ):
        _, _, tier_val = pallas_compact_local_packed_keys(
            g_ids,
            go_val,
            me_val,
            num_local_experts=num_local_experts,
            ep_size=ep_size,
            rotate_rs=True,
        )
        lhs_got, *_ = compute_block_scatter_routing(
            g_ids,
            go_val,
            me_val,
            ep_size=ep_size,
            num_local_experts=num_local_experts,
            topk=8,
            precomputed_counts=(dummy_gs, dummy_hdr, dummy_tr),
        )

    assert int(tier_val) == 0
    assert np.array_equal(np.asarray(lhs_ref)[:loc_total], np.asarray(lhs_got)[:loc_total])


def test_macro_vec_qblock_coarse48_parity_and_tpu7x_aot():
    """Verify macro-vectorized q_block (n_blocks=48 at 24K, 64 at 8K/16K/32K) is race-free 0-ULP and compiles."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax import export
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.muse_prefill_kernels.eplb import remap_zeroglue_virtual_ids
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        pallas_qblock_remap_virtual_ids,
        resolve_qblock_params,
    )

    assert resolve_qblock_params(8192 * 8, 8, 256) == (64, 128)
    assert resolve_qblock_params(12288 * 8, 8, 256) == (48, 128)
    assert resolve_qblock_params(16384 * 8, 8, 256) == (64, 128)
    assert resolve_qblock_params(24576 * 8, 8, 256) == (48, 128)
    assert resolve_qblock_params(24576 * 8, 16, 256) == (48, 128)
    assert resolve_qblock_params(32768 * 8, 8, 256) == (64, 128)
    assert resolve_qblock_params(36864 * 8, 8, 256) == (96, 128)

    rng = np.random.default_rng(20261126)
    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    cases = (
        (8, 32, 4096, 128, 4, 2, True),
        (8, 32, 8192, 128, 4, 5, True),
        (8, 32, 16384, 256, 2, 1, False),
        (8, 32, 24576, 256, 4, 7, True),
        (8, 32, 24576, 256, 1, 0, False),
        (16, 16, 8192, 128, 2, 11, True),
        (16, 16, 24576, 256, 2, 0, False),
        (16, 16, 24576, 256, 4, 15, True),
        (16, 16, 24576, 256, 12, 15, True),
        (16, 16, 24576, 256, 16, 0, False),
    )
    with _tpu7x_cpu_context(interpret=False):
        for ep_size, base_loc, t_tot, q_m, n_rep, rk, add_pad in cases:
            e_loc = base_loc + n_rep
            probs = 1.0 / (np.arange(1, ep_size * base_loc + 1, dtype=np.float64) ** 1.3)
            probs /= probs.sum()
            g_np = rng.choice(ep_size * base_loc, size=(t_tot, 8), p=probs).astype(np.int32)
            if add_pad:
                g_np[-128:, :] = ep_size * base_loc
            g_j = jnp.asarray(g_np)
            rk_j = jnp.int32(rk)
            with mock.patch.dict(
                os.environ, {"SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "0"}
            ):
                ref_g, ref_l = remap_zeroglue_virtual_ids(
                    g_j,
                    rk_j,
                    ep_size=ep_size,
                    num_local_experts=e_loc,
                    num_base_local=base_loc,
                    mode="q_block",
                    quantum=q_m,
                )
            got_g, got_l = pallas_qblock_remap_virtual_ids(
                g_j,
                rk_j,
                ep_size=ep_size,
                num_local_experts=e_loc,
                num_base_local=base_loc,
                quantum=q_m,
                interpret=eager_interp,
            )
            assert np.array_equal(np.asarray(got_g), np.asarray(ref_g)), (
                f"global mismatch ep={ep_size} tg={t_tot} rep={n_rep} rk={rk}"
            )
            assert np.array_equal(np.asarray(got_l), np.asarray(ref_l)), (
                f"local mismatch ep={ep_size} tg={t_tot} rep={n_rep} rk={rk}"
            )

        exp = export.export(
            jax.jit(
                lambda g, me: pallas_qblock_remap_virtual_ids(
                    g,
                    me,
                    ep_size=8,
                    num_local_experts=36,
                    num_base_local=32,
                    quantum=256,
                )
            ),
            platforms=("tpu",),
        )(
            jax.ShapeDtypeStruct((24576, 8), jnp.int32),
            jax.ShapeDtypeStruct((), jnp.int32),
        )
        assert "pallas_qblock_eplb_remap_tg24576_ep8_el36_nb48_q128" in exp.mlir_module()

        for topo_name, ep_size, base_loc, e_loc in (
            ("tpu7x=2x2x1", 8, 32, 36),
            ("tpu7x=2x2x2", 16, 16, 18),
            ("tpu7x=2x2x2", 16, 16, 28),
            ("tpu7x=2x2x2", 16, 16, 32),
        ):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            shd = jax.sharding.SingleDeviceSharding(topo.devices[0])
            c_qb = (
                jax.jit(
                    lambda g, me, _ep=ep_size, _bl=base_loc, _el=e_loc: pallas_qblock_remap_virtual_ids(
                        g,
                        me,
                        ep_size=_ep,
                        num_local_experts=_el,
                        num_base_local=_bl,
                        quantum=256,
                    )
                )
                .trace(
                    jax.ShapeDtypeStruct((24576, 8), jnp.int32, sharding=shd),
                    jax.ShapeDtypeStruct((), jnp.int32, sharding=shd),
                )
                .lower()
                .compile()
            )
            assert c_qb is not None

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        _allow_pallas_sortfree_routing,
    )

    assert not _allow_pallas_sortfree_routing(
        1,
        sortfree_prefill=True,
        topk=8,
        ep_size=8,
        t_local=64,
        n_loc_eff=32,
        has_pad_sentinel=True,
        eff_hoist_routing=True,
        eff_cm_pipe=False,
    )
    assert _allow_pallas_sortfree_routing(
        1,
        sortfree_prefill=True,
        topk=8,
        ep_size=8,
        t_local=128,
        n_loc_eff=32,
        has_pad_sentinel=True,
        eff_hoist_routing=True,
        eff_cm_pipe=False,
    )
    assert _allow_pallas_sortfree_routing(
        1,
        sortfree_prefill=True,
        topk=8,
        ep_size=8,
        t_local=256,
        n_loc_eff=32,
        has_pad_sentinel=True,
        eff_hoist_routing=True,
        eff_cm_pipe=False,
    )


def test_fori_part_b_ep16_and_ep8_parity_and_tpu7x_aot():
    """Verify lax.fori_loop Part B in pallas_local_inv_perm_and_counts (EP=16/8)."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        _allow_pallas_sortfree_routing,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        pallas_local_inv_perm_and_counts,
    )

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261127)
    cases = (
        # (ep, tl, n_loc, rk, has_pad, rnp, zls)
        (16, 128, 18, 0, True, False, True),
        (16, 128, 18, 15, True, True, True),
        (16, 256, 16, 3, False, False, True),
        (16, 256, 16, 7, False, True, False),
        (16, 256, 18, 0, True, False, True),
        (16, 256, 18, 11, True, True, True),
        (16, 256, 32, 15, True, True, False),
        (16, 512, 22, 9, True, True, True),
        (8, 256, 36, 4, True, True, False),
    )
    with _tpu7x_cpu_context(interpret=False):
        for ep_size, t_local, n_loc, rk, has_pad, rnp, zls in cases:
            t_glob = ep_size * t_local
            n_exp = ep_size * n_loc
            nb = n_exp + (1 if has_pad else 0)
            g_np = rng.integers(0, n_exp, size=(t_glob, 8), dtype=np.int32)
            if has_pad:
                vt = max(1, (rk + 1) * t_local - 37)
                g_np[vt:] = n_exp
            l_np = g_np[rk * t_local : (rk + 1) * t_local]
            ip, gs, gst, tr = pallas_local_inv_perm_and_counts(
                jnp.asarray(l_np),
                jnp.asarray(g_np),
                jnp.int32(rk * n_loc),
                jnp.int32(rk),
                ep_size=ep_size,
                num_local_experts=n_loc,
                total_id_buckets=nb,
                has_pad_sentinel=has_pad,
                zero_local_start=zls,
                native_pack=rnp,
                interpret=eager_interp,
            )
            exp_ip = (
                np.argsort(np.argsort(l_np.reshape(-1), kind="stable"))
                .reshape(t_local, 8)
                .astype(np.int32)
            )
            assert np.array_equal(np.asarray(ip), exp_ip)
            g_chips = g_np.reshape(ep_size, t_local * 8)
            exp_bef = np.sum(g_chips < (rk * n_loc), axis=1).astype(np.int32)
            exp_ce = np.stack(
                [np.sum(g_chips == (rk * n_loc + e), axis=1) for e in range(n_loc)],
                axis=0,
            ).astype(np.int32)
            exp_ls = np.int32(0) if zls else np.int32(exp_bef.sum())
            act_rk = int(np.sum(g_chips[rk] < n_exp)) if has_pad else (t_local * 8)
            exp_tr = np.int32(act_rk - int(exp_ce[:, rk].sum()))
            exp_hdr = np.concatenate(
                [
                    np.asarray([exp_ls, exp_tr], dtype=np.int32),
                    exp_bef,
                    exp_ce.reshape(-1),
                ]
            )
            exp_gs_loc = np.sum(exp_ce, axis=1).astype(np.int32)
            assert np.array_equal(
                np.asarray(gs)[rk * n_loc : (rk + 1) * n_loc], exp_gs_loc
            )
            assert np.array_equal(np.asarray(gst), exp_hdr)
            assert int(tr) == int(exp_tr)

        orig_cp = pltpu.CompilerParams
        with mock.patch.object(
            pltpu,
            "CompilerParams",
            lambda *a, **kw: orig_cp(*a, **{**kw, "disable_bounds_checks": False}),
        ):
            for topo_name, ep_size, tl, n_loc, rnp in (
                ("tpu7x=2x2x2", 16, 128, 18, False),
                ("tpu7x=2x2x2", 16, 128, 18, True),
                ("tpu7x=2x2x1", 8, 128, 32, False),
                ("tpu7x=2x2x2", 16, 256, 16, False),
                ("tpu7x=2x2x2", 16, 256, 18, True),
                ("tpu7x=2x2x2", 16, 512, 22, True),
                ("tpu7x=2x2x2", 16, 1536, 32, True),
                ("tpu7x=2x2x1", 8, 256, 36, True),
            ):
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                shd = jax.sharding.SingleDeviceSharding(topo.devices[0])
                fn_aot = (
                    lambda l_, g_, go_, m_, _ep=ep_size, _nl=n_loc, _r=rnp: (
                        pallas_local_inv_perm_and_counts(
                            l_,
                            g_,
                            go_,
                            m_,
                            ep_size=_ep,
                            num_local_experts=_nl,
                            total_id_buckets=_ep * _nl + 1,
                            has_pad_sentinel=True,
                            zero_local_start=True,
                            native_pack=_r,
                        )
                    )
                )
                comp = (
                    jax.jit(fn_aot)
                    .trace(
                        jax.ShapeDtypeStruct((tl, 8), jnp.int32, sharding=shd),
                        jax.ShapeDtypeStruct((ep_size * tl, 8), jnp.int32, sharding=shd),
                        jax.ShapeDtypeStruct((), jnp.int32, sharding=shd),
                        jax.ShapeDtypeStruct((), jnp.int32, sharding=shd),
                    )
                    .lower()
                    .compile()
                )
                assert comp is not None

    for pad in (False, True):
        assert _allow_pallas_sortfree_routing(
            1, sortfree_prefill=True, topk=8, ep_size=16, t_local=256,
            n_loc_eff=22, has_pad_sentinel=pad, eff_hoist_routing=True, eff_cm_pipe=False,
        )
    assert _allow_pallas_sortfree_routing(
        1, sortfree_prefill=True, topk=8, ep_size=16, t_local=128,
        n_loc_eff=18, has_pad_sentinel=True, eff_hoist_routing=True, eff_cm_pipe=True,
    )
    assert not _allow_pallas_sortfree_routing(
        1, sortfree_prefill=True, topk=8, ep_size=16, t_local=64,
        n_loc_eff=18, has_pad_sentinel=True, eff_hoist_routing=True, eff_cm_pipe=True,
    )


def test_w19_inv_perm_zax1_and_qblock_macro32_64_parity_and_aot():
    """Verify Wave-19 0-axis1-reduce inv_perm (incl. duplicate ties) and macro32/64 q_block."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax import export
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.muse_prefill_kernels.eplb import remap_zeroglue_virtual_ids
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        pallas_local_inv_perm_and_counts,
        pallas_qblock_remap_virtual_ids,
    )

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261137)
    with _tpu7x_cpu_context(interpret=False):
        # 1. pallas_qblock_remap_virtual_ids macro32 (tg=4096) & macro64 (tg=2048) 0-ULP parity.
        for ep_sz, base_loc, t_tot, n_rep, rk, add_pad in (
            (16, 16, 2048, 6, 3, True),
            (16, 16, 4096, 6, 11, True),
            (8, 32, 4096, 4, 5, False),
        ):
            e_loc = base_loc + n_rep
            g_np = rng.integers(0, ep_sz * base_loc, size=(t_tot, 8), dtype=np.int32)
            if add_pad:
                g_np[-128:, :] = ep_sz * base_loc
            g_j, rk_j = jnp.asarray(g_np), jnp.int32(rk)
            with mock.patch.dict(
                os.environ, {"SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "0"}
            ):
                ref_g, ref_l = remap_zeroglue_virtual_ids(
                    g_j, rk_j, ep_size=ep_sz, num_local_experts=e_loc,
                    num_base_local=base_loc, mode="q_block", quantum=128,
                )
            got_g, got_l = pallas_qblock_remap_virtual_ids(
                g_j, rk_j, ep_size=ep_sz, num_local_experts=e_loc,
                num_base_local=base_loc, quantum=128, interpret=eager_interp,
            )
            assert np.array_equal(np.asarray(got_g), np.asarray(ref_g))
            assert np.array_equal(np.asarray(got_l), np.asarray(ref_l))

        for tg, ep_sz, bl, el, topo_name in (
            (2048, 16, 16, 22, "tpu7x=2x2x2"),
            (4096, 16, 16, 22, "tpu7x=2x2x2"),
            (4096, 8, 32, 36, "tpu7x=2x2x1"),
        ):
            exp_qb = export.export(
                jax.jit(
                    lambda g, me, _ep=ep_sz, _bl=bl, _el=el: pallas_qblock_remap_virtual_ids(
                        g, me, ep_size=_ep, num_local_experts=_el, num_base_local=_bl, quantum=128
                    )
                ),
                platforms=("tpu",),
            )(jax.ShapeDtypeStruct((tg, 8), jnp.int32), jax.ShapeDtypeStruct((), jnp.int32))
            assert f"pallas_qblock_eplb_remap_tg{tg}_ep{ep_sz}_el{el}_nb64_q128" in exp_qb.mlir_module()
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            shd = jax.sharding.SingleDeviceSharding(topo.devices[0])
            comp_qb = (
                jax.jit(
                    lambda g, me, _ep=ep_sz, _bl=bl, _el=el: pallas_qblock_remap_virtual_ids(
                        g, me, ep_size=_ep, num_local_experts=_el, num_base_local=_bl, quantum=128
                    )
                )
                .trace(
                    jax.ShapeDtypeStruct((tg, 8), jnp.int32, sharding=shd),
                    jax.ShapeDtypeStruct((), jnp.int32, sharding=shd),
                )
                .lower()
                .compile()
            )
            assert comp_qb is not None

        # 2. pallas_local_inv_perm_and_counts zax1 duplicate-slot adversarial parity (has_pad=False).
        g_dup = np.full((16 * 128, 8), 5 * 22 + 3, dtype=np.int32)
        g_dup[:64, 0] = 0
        g_dup[5 * 128 + 10, :] = 5 * 22 + 3
        l_dup = g_dup[5 * 128 : 6 * 128]
        ip_d, gs_d, gst_d, tr_d = pallas_local_inv_perm_and_counts(
            jnp.asarray(l_dup), jnp.asarray(g_dup), jnp.int32(5 * 22), jnp.int32(5),
            ep_size=16, num_local_experts=22, total_id_buckets=16 * 22,
            has_pad_sentinel=False, zero_local_start=True, native_pack=True,
            interpret=eager_interp,
        )
        exp_dup = np.argsort(np.argsort(l_dup.reshape(-1), kind="stable")).reshape(128, 8).astype(np.int32)
        assert np.array_equal(np.asarray(ip_d), exp_dup)
        assert int(tr_d) == int(gst_d[1])
        assert int(gs_d[5 * 22 + 3]) == int(np.sum(g_dup == (5 * 22 + 3)))


def test_w34_compact_block_align_headroom_and_qblock_stack_mxu():
    """Verify Wave-23 w34 block-aligned Stage-1 compaction Tier-0 headroom, 5-roll parity, and stacked MXU q_block."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.muse_prefill_kernels.eplb import remap_zeroglue_virtual_ids
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        pallas_compact_local_packed_keys,
        pallas_qblock_remap_virtual_ids,
    )

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261134)

    def _expected_sorted_keys(g_np, go_py, e_loc, ep_sz, me_py, rotate_rs):
        t_glob = g_np.shape[0]
        tok_bits = max(1, (t_glob - 1).bit_length())
        chunk_sz = t_glob // ep_sz
        flat = g_np.reshape(-1)
        toks = np.repeat(np.arange(t_glob, dtype=np.int32), 8)
        rel = flat - go_py
        mask = (rel >= 0) & (rel < e_loc)
        sel_rel = rel[mask]
        sel_tok = toks[mask]
        if rotate_rs:
            chip = ((sel_tok // chunk_sz) + (ep_sz - 1) - me_py) % ep_sz
            sel_tok = chip * chunk_sz + (sel_tok % chunk_sz)
        return np.sort((sel_rel << tok_bits) | sel_tok)

    with _tpu7x_cpu_context(interpret=False):
        # 1. Stage-1 block-aligned Tier-0 headroom at 1.20x load (T=24576, n_macro=12, macros_per_blk=3)
        #    plus T=8192 (n_macro=4, macros_per_blk=1, per-block sentinel padding) and Tier-1 out_mid parity.
        for t_glob, p_loc, exp_tier, rot_rs in (
            (24576, 1.20 / 8.0, 0, False),
            (8192, 1.15 / 8.0, 0, True),
            (24576, 0.22, 1, True),
        ):
            e_loc, ep_sz, me_py = 36, 8, 3
            go_py = me_py * e_loc
            g_np = rng.integers(0, ep_sz * e_loc, size=(t_glob, 8), dtype=np.int32)
            # Replace entries cleanly to achieve target local density p_loc.
            is_loc_m = rng.random((t_glob, 8)) < p_loc
            loc_ids = go_py + rng.integers(0, e_loc, size=(t_glob, 8), dtype=np.int32)
            rem_ids = ((me_py + 1) % ep_sz) * e_loc + rng.integers(
                0, e_loc, size=(t_glob, 8), dtype=np.int32
            )
            g_np = np.where(is_loc_m, loc_ids, rem_ids).astype(np.int32)
            out32, out_mid, tier = pallas_compact_local_packed_keys(
                jnp.asarray(g_np),
                jnp.int32(go_py),
                jnp.int32(me_py),
                num_local_experts=e_loc,
                ep_size=ep_sz,
                rotate_rs=rot_rs,
                interpret=eager_interp,
            )
            assert int(tier) == exp_tier, f"t_glob={t_glob} p={p_loc}: tier={int(tier)} != {exp_tier}"
            tok_bits = max(1, (t_glob - 1).bit_length())
            sentinel_py = e_loc << tok_bits
            exp_keys = _expected_sorted_keys(g_np, go_py, e_loc, ep_sz, me_py, rot_rs)
            buf = np.asarray(out32 if exp_tier == 0 else out_mid)
            got_keys = np.sort(buf[buf < sentinel_py])
            assert np.array_equal(got_keys, exp_keys)
            assert np.all(buf[buf >= sentinel_py] == sentinel_py)

        # 2. pallas_qblock_remap_virtual_ids stacked MXU parity including num_replicas > 8 (_rep_rows=16).
        for ep_sz, base_loc, n_rep, t_tot, rk in (
            (8, 32, 4, 4096, 2),
            (16, 16, 6, 4096, 9),
            (8, 32, 10, 4096, 5),
        ):
            e_loc = base_loc + n_rep
            g_np = rng.integers(0, ep_sz * base_loc, size=(t_tot, 8), dtype=np.int32)
            g_j, rk_j = jnp.asarray(g_np), jnp.int32(rk)
            with mock.patch.dict(
                os.environ, {"SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "0"}
            ):
                ref_g, ref_l = remap_zeroglue_virtual_ids(
                    g_j,
                    rk_j,
                    ep_size=ep_sz,
                    num_local_experts=e_loc,
                    num_base_local=base_loc,
                    mode="q_block",
                    quantum=128,
                )
            got_g, got_l = pallas_qblock_remap_virtual_ids(
                g_j,
                rk_j,
                ep_size=ep_sz,
                num_local_experts=e_loc,
                num_base_local=base_loc,
                quantum=128,
                interpret=eager_interp,
            )
            assert np.array_equal(np.asarray(got_g), np.asarray(ref_g))
            assert np.array_equal(np.asarray(got_l), np.asarray(ref_l))

        # 3. Real libtpu TPU7x AOT compile for updated compact_keys & qblock_remap.
        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        shd8 = jax.sharding.SingleDeviceSharding(topo8.devices[0])
        comp_cmp = (
            jax.jit(
                lambda g, go, me: pallas_compact_local_packed_keys(
                    g, go, me, num_local_experts=36, ep_size=8, rotate_rs=True
                )
            )
            .trace(
                jax.ShapeDtypeStruct((24576, 8), jnp.int32, sharding=shd8),
                jax.ShapeDtypeStruct((), jnp.int32, sharding=shd8),
                jax.ShapeDtypeStruct((), jnp.int32, sharding=shd8),
            )
            .lower()
            .compile()
        )
        assert comp_cmp is not None
        comp_qb10 = (
            jax.jit(
                lambda g, me: pallas_qblock_remap_virtual_ids(
                    g, me, ep_size=8, num_local_experts=42, num_base_local=32, quantum=128
                )
            )
            .trace(
                jax.ShapeDtypeStruct((24576, 8), jnp.int32, sharding=shd8),
                jax.ShapeDtypeStruct((), jnp.int32, sharding=shd8),
            )
            .lower()
            .compile()
        )
        assert comp_qb10 is not None


def test_w35_xlu_gather_inv_perm_and_compact_2sp():
    """Verify Wave-24 w35 XLU take_along_axis(axis=1) inv_perm + compact stagger + 2-SP parity and TPU7x AOT."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        pallas_compact_local_packed_keys,
        pallas_local_inv_perm_and_counts,
    )

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261135)

    with _tpu7x_cpu_context(interpret=False):
        # 1. pallas_local_inv_perm_and_counts (native_pack=True): XLU gather + 7-roll tie_8 + 2-SP
        #    across EP=8/16, pad sentinels, duplicate slots, and both () & (1,) scalar shapes.
        for ep_sz, e_loc, t_loc, has_pad, rk, wrap_1d in (
            (8, 36, 256, False, 3, False),
            (16, 22, 256, True, 9, True),
        ):
            n_exp = ep_sz * e_loc
            n_bkt = n_exp + (1 if has_pad else 0)
            g_np = rng.integers(0, n_exp, size=(ep_sz * t_loc, 8), dtype=np.int32)
            # Inject intra-token duplicates across multiple slots/groups to stress 7-roll tie_8.
            loc_start = rk * t_loc
            g_np[loc_start + 7, :] = rk * e_loc + 5
            g_np[loc_start + 19, [1, 3, 6]] = rk * e_loc + 2
            g_np[loc_start + 127, [0, 7]] = 0
            if has_pad:
                g_np[loc_start + t_loc - 32 : loc_start + t_loc, :] = n_exp
            l_np = g_np[loc_start : loc_start + t_loc]
            go_arg = jnp.asarray([rk * e_loc], jnp.int32) if wrap_1d else jnp.int32(rk * e_loc)
            me_arg = jnp.asarray([rk], jnp.int32) if wrap_1d else jnp.int32(rk)
            ip_got, gs_got, hdr_got, tr_got = pallas_local_inv_perm_and_counts(
                jnp.asarray(l_np),
                jnp.asarray(g_np),
                go_arg,
                me_arg,
                ep_size=ep_sz,
                num_local_experts=e_loc,
                total_id_buckets=n_bkt,
                has_pad_sentinel=has_pad,
                zero_local_start=True,
                native_pack=True,
                interpret=eager_interp,
            )
            ip_exp = (
                np.argsort(np.argsort(l_np.reshape(-1), kind="stable"))
                .reshape(t_loc, 8)
                .astype(np.int32)
            )
            assert np.array_equal(np.asarray(ip_got), ip_exp)
            # Cross-check against native_pack=False reference for exact gs/hdr/t_recv parity.
            ip_ref, gs_ref, hdr_ref, tr_ref = pallas_local_inv_perm_and_counts(
                jnp.asarray(l_np),
                jnp.asarray(g_np),
                jnp.int32(rk * e_loc),
                jnp.int32(rk),
                ep_size=ep_sz,
                num_local_experts=e_loc,
                total_id_buckets=n_bkt,
                has_pad_sentinel=has_pad,
                zero_local_start=True,
                native_pack=False,
                interpret=eager_interp,
            )
            assert np.array_equal(np.asarray(ip_got), np.asarray(ip_ref))
            assert np.array_equal(np.asarray(gs_got), np.asarray(gs_ref))
            assert np.array_equal(np.asarray(hdr_got), np.asarray(hdr_ref))
            assert int(tr_got) == int(tr_ref)

        # 2. pallas_compact_local_packed_keys: XLU stagger + 2-SP (both () and (1,) scalar shapes).
        for rot_rs, wrap_1d in ((False, False), (True, True)):
            t_glob, ep_sz, e_loc, rk = 8192, 8, 36, 2
            go_py = rk * e_loc
            g_np = rng.integers(0, ep_sz * e_loc, size=(t_glob, 8), dtype=np.int32)
            go_arg = jnp.asarray([go_py], jnp.int32) if wrap_1d else jnp.int32(go_py)
            me_arg = jnp.asarray([rk], jnp.int32) if wrap_1d else jnp.int32(rk)
            o32, omid, tier = pallas_compact_local_packed_keys(
                jnp.asarray(g_np),
                go_arg,
                me_arg,
                num_local_experts=e_loc,
                ep_size=ep_sz,
                rotate_rs=rot_rs,
                interpret=eager_interp,
            )
            assert int(tier) == 0
            tok_bits = max(1, (t_glob - 1).bit_length())
            sentinel_py = e_loc << tok_bits
            flat = g_np.reshape(-1)
            toks = np.repeat(np.arange(t_glob, dtype=np.int32), 8)
            rel = flat - go_py
            m = (rel >= 0) & (rel < e_loc)
            sel_t = toks[m]
            if rot_rs:
                ch = t_glob // ep_sz
                sel_t = (((sel_t // ch) + (ep_sz - 1) - rk) % ep_sz) * ch + (sel_t % ch)
            exp_keys = np.sort((rel[m] << tok_bits) | sel_t)
            buf = np.asarray(o32)
            assert np.array_equal(np.sort(buf[buf < sentinel_py]), exp_keys)
            assert np.all(buf[buf >= sentinel_py] == sentinel_py)

        # 3. Real libtpu TPU7x AOT compile + IMEM headroom checks (EP=8 2x2x1 & EP=16 2x2x2).
        for topo_name, ep_sz, e_loc, ip_cap, cmp_cap in (
            ("tpu7x=2x2x1", 8, 36, 580_000, 410_000),
            ("tpu7x=2x2x2", 16, 22, 460_000, 410_000),
        ):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            shd = jax.sharding.SingleDeviceSharding(topo.devices[0])
            sd = jax.ShapeDtypeStruct
            t_loc = 24576 // ep_sz
            c_ip = (
                jax.jit(
                    lambda l, g, go, me, _ep=ep_sz, _el=e_loc: pallas_local_inv_perm_and_counts(
                        l,
                        g,
                        go,
                        me,
                        ep_size=_ep,
                        num_local_experts=_el,
                        total_id_buckets=_ep * _el,
                        has_pad_sentinel=False,
                        zero_local_start=True,
                        native_pack=True,
                    )
                )
                .trace(
                    sd((t_loc, 8), jnp.int32, sharding=shd),
                    sd((24576, 8), jnp.int32, sharding=shd),
                    sd((), jnp.int32, sharding=shd),
                    sd((), jnp.int32, sharding=shd),
                )
                .lower()
                .compile()
            )
            imem_ip = int(getattr(c_ip.memory_analysis(), "generated_code_size_in_bytes", -1))
            assert 0 < imem_ip <= ip_cap, f"w35 inv_perm {topo_name} imem={imem_ip} > {ip_cap}"

            c_cmp = (
                jax.jit(
                    lambda g, go, me, _ep=ep_sz, _el=e_loc: pallas_compact_local_packed_keys(
                        g, go, me, num_local_experts=_el, ep_size=_ep, rotate_rs=True
                    )
                )
                .trace(
                    sd((24576, 8), jnp.int32, sharding=shd),
                    sd((), jnp.int32, sharding=shd),
                    sd((), jnp.int32, sharding=shd),
                )
                .lower()
                .compile()
            )
            imem_cmp = int(getattr(c_cmp.memory_analysis(), "generated_code_size_in_bytes", -1))
            assert 0 < imem_cmp <= cmp_cap, f"w35 compact {topo_name} imem={imem_cmp} > {cmp_cap}"


def test_w37_routing_pallas_fp8_mxu_and_exact_compact_parity_and_aot():
    """Verify w37 FP8-MXU routing kernels, direct_out32 bypass, _fast_rot, and _fast_macro parity + TPU7x AOT."""
    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.muse_prefill_kernels.eplb import remap_zeroglue_virtual_ids
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        pallas_compact_local_packed_keys,
        pallas_local_inv_perm_and_counts,
        pallas_qblock_remap_virtual_ids,
    )

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261137)

    def _expected_sorted_keys(g_np, go_py, e_loc, ep_sz, me_py, rotate_rs):
        t_glob = g_np.shape[0]
        tok_bits = max(1, (t_glob - 1).bit_length())
        chunk_sz = t_glob // ep_sz
        flat = g_np.reshape(-1)
        toks = np.repeat(np.arange(t_glob, dtype=np.int32), 8)
        rel = flat - go_py
        mask = (rel >= 0) & (rel < e_loc)
        sel_rel = rel[mask]
        sel_tok = toks[mask]
        if rotate_rs:
            chip = ((sel_tok // chunk_sz) + (ep_sz - 1) - me_py) % ep_sz
            sel_tok = chip * chunk_sz + (sel_tok % chunk_sz)
        return np.sort((sel_rel << tok_bits) | sel_tok)

    with _tpu7x_cpu_context(interpret=False):
        # 1. pallas_compact_local_packed_keys: direct_out32 (T=8K EP=8/16), 2-stage (T=16K/24K EP=8/16),
        #    _fast_rot bit-shift parity, and exact tiering across 1.20x, 0.22 skew, and 100% single-expert.
        for t_glob, ep_sz, e_loc, rk, p_loc, exp_tier, rot_rs in (
            (8192, 8, 36, 5, 1.15 / 8.0, 0, True),
            (8192, 16, 22, 11, 1.20 / 16.0, 0, True),
            (8192, 8, 36, 2, 1.0, 2, True),
            (16384, 16, 22, 9, 1.20 / 16.0, 0, True),
            (24576, 8, 36, 6, 1.20 / 8.0, 0, True),
            (24576, 16, 22, 13, 1.20 / 16.0, 0, True),
            (24576, 8, 36, 3, 0.22, 1, False),
        ):
            go_py = rk * e_loc
            is_loc_m = rng.random((t_glob, 8)) < p_loc
            loc_ids = go_py + rng.integers(0, e_loc, size=(t_glob, 8), dtype=np.int32)
            rem_ids = ((rk + 1) % ep_sz) * e_loc + rng.integers(
                0, e_loc, size=(t_glob, 8), dtype=np.int32
            )
            g_np = np.where(is_loc_m, loc_ids, rem_ids).astype(np.int32)
            o32, omid, tier = pallas_compact_local_packed_keys(
                jnp.asarray(g_np),
                jnp.int32(go_py),
                jnp.int32(rk),
                num_local_experts=e_loc,
                ep_size=ep_sz,
                rotate_rs=rot_rs,
                interpret=eager_interp,
            )
            assert int(tier) == exp_tier, (
                f"w37 compact tg={t_glob} ep={ep_sz} p={p_loc}: tier={int(tier)} != {exp_tier}"
            )
            tok_bits = max(1, (t_glob - 1).bit_length())
            sentinel_py = e_loc << tok_bits
            if exp_tier < 2:
                exp_keys = _expected_sorted_keys(g_np, go_py, e_loc, ep_sz, rk, rot_rs)
                buf = np.asarray(o32 if exp_tier == 0 else omid)
                assert np.array_equal(np.sort(buf[buf < sentinel_py]), exp_keys)
                assert np.all(buf[buf >= sentinel_py] == sentinel_py)
            if t_glob == 8192:
                # direct_out32 returns sentinel-filled out_mid without extra VMEM DMA.
                assert omid.shape == (65536,)
                assert np.all(np.asarray(omid) == sentinel_py)

        # 2. pallas_qblock_remap_virtual_ids _fast_macro across EP=8/16, T=8K/16K/24K, num_replicas=4/6/10,
        #    and use_two_halves=True (T=32K -> n_blocks=256 > 128? T=36K -> n_blocks=96; test T=8K..24K + n_rep=10).
        for ep_sz, base_loc, n_rep, t_tot, rk in (
            (8, 32, 4, 8192, 3),
            (16, 16, 6, 8192, 11),
            (8, 32, 10, 8192, 5),
            (8, 32, 4, 16384, 7),
            (16, 16, 6, 24576, 14),
            (8, 32, 4, 24576, 1),
        ):
            e_loc = base_loc + n_rep
            g_np = rng.integers(0, ep_sz * base_loc, size=(t_tot, 8), dtype=np.int32)
            # Bias hot experts 0..n_rep-1 so water-filling exercises every replica bucket.
            hot_m = rng.random((t_tot, 8)) < 0.25
            g_np = np.where(
                hot_m,
                rng.integers(0, n_rep, size=(t_tot, 8), dtype=np.int32),
                g_np,
            ).astype(np.int32)
            g_j, rk_j = jnp.asarray(g_np), jnp.int32(rk)
            with mock.patch.dict(
                os.environ, {"SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "0"}
            ):
                ref_g, ref_l = remap_zeroglue_virtual_ids(
                    g_j,
                    rk_j,
                    ep_size=ep_sz,
                    num_local_experts=e_loc,
                    num_base_local=base_loc,
                    mode="q_block",
                )
            got_g, got_l = pallas_qblock_remap_virtual_ids(
                g_j,
                rk_j,
                ep_size=ep_sz,
                num_local_experts=e_loc,
                num_base_local=base_loc,
                interpret=eager_interp,
            )
            assert np.array_equal(np.asarray(got_g), np.asarray(ref_g))
            assert np.array_equal(np.asarray(got_l), np.asarray(ref_l))

        # 3. pallas_local_inv_perm_and_counts: FP8 oh_vmem + depth-4 tree parity including 8-duplicate sentinel rows!
        for ep_sz, e_loc, t_loc, has_pad, rk in (
            (8, 36, 256, True, 4),
            (16, 22, 128, True, 9),
            (8, 36, 512, False, 2),
        ):
            t_glob = ep_sz * t_loc
            n_exp = ep_sz * e_loc
            tot_b = n_exp + (1 if has_pad else 0)
            g_np = rng.integers(0, n_exp, size=(t_glob, 8), dtype=np.int32)
            if has_pad:
                # Full 8-duplicate rows exercise max oh_et == 8 in float8_e4m3fn!
                g_np[rk * t_loc : rk * t_loc + 16, :] = n_exp
            l_np = g_np[rk * t_loc : (rk + 1) * t_loc]
            go_j, rk_j = jnp.int32(rk * e_loc), jnp.int32(rk)
            ref_outs = pallas_local_inv_perm_and_counts(
                jnp.asarray(l_np),
                jnp.asarray(g_np),
                go_j,
                rk_j,
                ep_size=ep_sz,
                num_local_experts=e_loc,
                total_id_buckets=tot_b,
                has_pad_sentinel=has_pad,
                native_pack=False,
                interpret=eager_interp,
            )
            got_outs = pallas_local_inv_perm_and_counts(
                jnp.asarray(l_np),
                jnp.asarray(g_np),
                go_j,
                rk_j,
                ep_size=ep_sz,
                num_local_experts=e_loc,
                total_id_buckets=tot_b,
                has_pad_sentinel=has_pad,
                native_pack=True,
                interpret=eager_interp,
            )
            for idx, (r_a, g_a) in enumerate(zip(ref_outs, got_outs)):
                assert np.array_equal(np.asarray(g_a), np.asarray(r_a)), (
                    f"w37 inv_perm mismatch out[{idx}] ep={ep_sz} pad={has_pad}"
                )

        # 4. Real libtpu TPU7x AOT Mosaic compile + IMEM budgets across EP=8 (2x2x1) & EP=16 (2x2x2), T=8K & 24K.
        for topo_name, ep_sz, base_loc, e_loc in (
            ("tpu7x=2x2x1", 8, 32, 36),
            ("tpu7x=2x2x2", 16, 16, 22),
        ):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            shd = jax.sharding.SingleDeviceSharding(topo.devices[0])
            sd = jax.ShapeDtypeStruct
            for t_tot in (8192, 24576):
                t_loc = t_tot // ep_sz
                c_qb = (
                    jax.jit(
                        lambda g, me, _ep=ep_sz, _bl=base_loc, _el=e_loc: pallas_qblock_remap_virtual_ids(
                            g, me, ep_size=_ep, num_local_experts=_el, num_base_local=_bl
                        )
                    )
                    .trace(
                        sd((t_tot, 8), jnp.int32, sharding=shd),
                        sd((), jnp.int32, sharding=shd),
                    )
                    .lower()
                    .compile()
                )
                imem_qb = int(getattr(c_qb.memory_analysis(), "generated_code_size_in_bytes", -1))
                qb_cap = 600_000 if ep_sz == 8 else 1_100_000
                assert 0 < imem_qb <= qb_cap, (
                    f"w37 qblock {topo_name} T={t_tot} imem={imem_qb} > {qb_cap}"
                )

                c_ip = (
                    jax.jit(
                        lambda l, g, go, me, _ep=ep_sz, _el=e_loc: pallas_local_inv_perm_and_counts(
                            l,
                            g,
                            go,
                            me,
                            ep_size=_ep,
                            num_local_experts=_el,
                            total_id_buckets=_ep * _el,
                            has_pad_sentinel=False,
                            zero_local_start=True,
                            native_pack=True,
                        )
                    )
                    .trace(
                        sd((t_loc, 8), jnp.int32, sharding=shd),
                        sd((t_tot, 8), jnp.int32, sharding=shd),
                        sd((), jnp.int32, sharding=shd),
                        sd((), jnp.int32, sharding=shd),
                    )
                    .lower()
                    .compile()
                )
                imem_ip = int(getattr(c_ip.memory_analysis(), "generated_code_size_in_bytes", -1))
                assert 0 < imem_ip <= 580_000, f"w37 inv_perm {topo_name} T={t_tot} imem={imem_ip}"

                c_cmp = (
                    jax.jit(
                        lambda g, go, me, _ep=ep_sz, _el=e_loc: pallas_compact_local_packed_keys(
                            g, go, me, num_local_experts=_el, ep_size=_ep, rotate_rs=True
                        )
                    )
                    .trace(
                        sd((t_tot, 8), jnp.int32, sharding=shd),
                        sd((), jnp.int32, sharding=shd),
                        sd((), jnp.int32, sharding=shd),
                    )
                    .lower()
                    .compile()
                )
                imem_cmp = int(getattr(c_cmp.memory_analysis(), "generated_code_size_in_bytes", -1))
                assert 0 < imem_cmp <= 410_000, f"w37 compact {topo_name} T={t_tot} imem={imem_cmp}"


def test_w39_inv_perm_stock_fp8_fori_and_kd_blk512_c32_parity_and_aot():
    """Verify Wave-29 w39 inv_perm native_pack=False FP8-MXU fori_loop + kernel_d blk512 c32 VREG scales."""
    import gc as py_gc

    jax = pytest.importorskip("jax")
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import (
        kernel_d,
        routing_pallas,
    )
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261139)
    real_pc = pl.pallas_call

    def _eager_pc(*args, **kwargs):
        kwargs["interpret"] = eager_interp
        return real_pc(*args, **kwargs)

    try:
        # 1. routing_pallas inv_perm native_pack=False bit-exact parity (EP=8/16, pad, zero_start, topk=4/8).
        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            tpu_info_for_cpu_export(),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            for ep_sz, n_loc, t_loc, tk, has_pad, z_start in (
                (16, 22, 128, 8, True, True),
                (16, 22, 128, 8, False, False),
                (8, 36, 256, 8, True, False),
                (8, 32, 128, 4, False, True),
            ):
                n_exp = ep_sz * n_loc
                t_glob = ep_sz * t_loc
                tot_bkts = n_exp + (1 if has_pad else 0)
                g_np = rng.integers(0, n_exp, size=(t_glob, tk), dtype=np.int32)
                if has_pad:
                    g_np[0::19, tk // 2 :] = n_exp
                # Inject intra-token ties to verify tie_128 stability.
                g_np[0:8, 1] = g_np[0:8, 0]
                me_i = ep_sz // 2 - 1
                go_i = me_i * n_loc
                l_np = g_np[me_i * t_loc : (me_i + 1) * t_loc]

                ref_inv = (
                    np.argsort(
                        np.argsort(l_np.reshape(-1), kind="stable"), kind="stable"
                    )
                    .astype(np.int32)
                    .reshape(t_loc, tk)
                )
                ref_gs = np.zeros((n_exp,), dtype=np.int32)
                ref_hdr = np.zeros((2 + ep_sz + n_loc * ep_sz,), dtype=np.int32)
                bef_tot = 0
                my_hits = 0
                act_my = 0
                for c in range(ep_sz):
                    g_c = g_np[c * t_loc : (c + 1) * t_loc]
                    bef_c = int(np.sum(g_c < go_i))
                    bef_tot += bef_c
                    ref_hdr[2 + c] = bef_c
                    if has_pad and c == me_i:
                        act_my = int(np.sum(g_c < n_exp))
                    for e_l in range(n_loc):
                        cnt_ce = int(np.sum(g_c == (go_i + e_l)))
                        ref_gs[go_i + e_l] += cnt_ce
                        ref_hdr[2 + ep_sz + e_l * ep_sz + c] = cnt_ce
                        if c == me_i:
                            my_hits += cnt_ce
                ref_hdr[0] = 0 if z_start else bef_tot
                ref_hdr[1] = (act_my - my_hits) if has_pad else (t_loc * tk - my_hits)

                with mock.patch.object(pl, "pallas_call", _eager_pc):
                    got_inv, got_gs, got_hdr, got_tr = (
                        routing_pallas.pallas_local_inv_perm_and_counts(
                            jnp.asarray(l_np),
                            jnp.asarray(g_np),
                            jnp.asarray(go_i, jnp.int32),
                            jnp.asarray(me_i, jnp.int32),
                            ep_size=ep_sz,
                            num_local_experts=n_loc,
                            total_id_buckets=tot_bkts,
                            has_pad_sentinel=has_pad,
                            zero_local_start=z_start,
                            native_pack=False,
                        )
                    )
                np.testing.assert_array_equal(np.asarray(got_inv), ref_inv)
                np.testing.assert_array_equal(np.asarray(got_gs), ref_gs)
                np.testing.assert_array_equal(np.asarray(got_hdr), ref_hdr)
                assert int(got_tr) == int(ref_hdr[1])

                if tk == 8:
                    with mock.patch.object(pl, "pallas_call", _eager_pc):
                        np1_outs = routing_pallas.pallas_local_inv_perm_and_counts(
                            jnp.asarray(l_np),
                            jnp.asarray(g_np),
                            jnp.asarray(go_i, jnp.int32),
                            jnp.asarray(me_i, jnp.int32),
                            ep_size=ep_sz,
                            num_local_experts=n_loc,
                            total_id_buckets=tot_bkts,
                            has_pad_sentinel=has_pad,
                            zero_local_start=z_start,
                            native_pack=True,
                        )
                    for a, b in zip((got_inv, got_gs, got_hdr, got_tr), np1_outs):
                        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
            jax.clear_caches()
            py_gc.collect()

            # 2. kernel_d fp8_unpool_qbs=512 c_grp=32 + VREG u_sc_hoisted race-detected parity.
            kd_env = {
                "SGLANG_TPU_MUSE_KERNEL_D_OPT": "7",
                "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
                "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "512",
                "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
                "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
                "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
                "SGLANG_TPU_MUSE_KERNEL_D_ZERO_SPILL": "0",
            }
            cs = 256
            o3d_f8 = jnp.asarray(
                (rng.standard_normal((cs * 8, 32, 128)) * 0.25).astype(np.float32),
                jnp.float8_e4m3fn,
            )
            invp = jnp.asarray(rng.integers(0, cs * 8, size=(cs, 8), dtype=np.int32))
            tw = jnp.asarray(
                rng.uniform(0.05, 0.25, size=(cs, 8)).astype(np.float32),
                jnp.bfloat16,
            )
            smid = jnp.asarray((rng.standard_normal((cs, 8192)) * 0.3).astype(np.float32))
            wunp = jnp.asarray(
                (rng.standard_normal((4096, 8192)) * 0.15).astype(np.float32),
                jnp.float8_e4m3fn,
            )
            v_sc = jnp.asarray(rng.uniform(0.5, 1.5, (8192,)).astype(np.float32))
            v_nw = jnp.asarray(rng.uniform(-0.2, 0.5, (8192,)).astype(np.float32))
            v_a = jnp.asarray(rng.uniform(0.8, 1.2, (8192,)).astype(np.float32))
            v_b = jnp.asarray(rng.uniform(0.4, 0.8, (8192,)).astype(np.float32))

            with mock.patch.dict(os.environ, kd_env), mock.patch.object(pl, "pallas_call", _eager_pc):
                ns_mxu, ni_mxu = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                    o3d_f8, invp, tw, smid, wunp, v_sc, v_nw, v_a, v_b, v_nw,
                    tok_tile=128, fp8_unpool=True, fp8_unpool_qbs=512,
                    emit_static_fp8_attn_in=True, scrub_mxu_nan=False,
                )
                with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "0"}):
                    ns_vpu, ni_vpu = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                        o3d_f8, invp, tw, smid, wunp, v_sc, v_nw, v_a, v_b, v_nw,
                        tok_tile=128, fp8_unpool=True, fp8_unpool_qbs=512,
                        emit_static_fp8_attn_in=True, scrub_mxu_nan=False,
                    )
            cos_ns = float(
                np.dot(np.asarray(ns_mxu, np.float64).ravel(), np.asarray(ns_vpu, np.float64).ravel())
                / (np.linalg.norm(ns_mxu) * np.linalg.norm(ns_vpu) + 1e-30)
            )
            assert cos_ns > 0.9999, f"w39 kernel_d blk512 c32 cos_ns={cos_ns}"
            assert np.all(np.isfinite(np.asarray(ni_mxu.astype(jnp.float32))))
            jax.clear_caches()
            py_gc.collect()

            # 3. Real libtpu TPU7x AOT IMEM checks (inv_perm native_pack=False <= 480 KB vs old 2.43/4.63 MB!).
            sd = jax.ShapeDtypeStruct
            for topo_name, ep_sz, n_loc, t_glob in (
                ("tpu7x=2x2x1", 8, 36, 24576),
                ("tpu7x=2x2x2", 16, 22, 24576),
            ):
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
                t_loc_aot = t_glob // ep_sz
                low_np0 = (
                    jax.jit(
                        lambda li, gi, gv, mv, _ep=ep_sz, _el=n_loc: (
                            routing_pallas.pallas_local_inv_perm_and_counts(
                                li, gi, gv, mv,
                                ep_size=_ep,
                                num_local_experts=_el,
                                total_id_buckets=_ep * _el + 1,
                                has_pad_sentinel=True,
                                native_pack=False,
                            )
                        )
                    )
                    .trace(
                        sd((t_loc_aot, 8), jnp.int32, sharding=shd0),
                        sd((t_glob, 8), jnp.int32, sharding=shd0),
                        sd((), jnp.int32, sharding=shd0),
                        sd((), jnp.int32, sharding=shd0),
                    )
                    .lower(lowering_platforms=("tpu",))
                )
                imem_np0 = int(
                    getattr(low_np0.compile().memory_analysis(), "generated_code_size_in_bytes", -1)
                )
                assert 0 < imem_np0 <= 480_000, (
                    f"w39 inv_perm np0 {topo_name} T={t_glob} imem={imem_np0} > 480_000"
                )
                del low_np0
                jax.clear_caches()
                py_gc.collect()

                with mock.patch.dict(os.environ, kd_env):
                    low_d512 = (
                        jax.jit(
                            lambda a, b, c, d, e, f, g, h, i, j: (
                                kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                    a, b, c, d, e, f, g, h, i, j,
                                    tok_tile=128,
                                    fp8_unpool=True,
                                    fp8_unpool_qbs=512,
                                    emit_static_fp8_attn_in=True,
                                    scrub_mxu_nan=False,
                                )
                            )
                        )
                        .trace(
                            sd((1536 * 8, 32, 128), jnp.float8_e4m3fn, sharding=shd0),
                            sd((1536, 8), jnp.int32, sharding=shd0),
                            sd((1536, 8), jnp.bfloat16, sharding=shd0),
                            sd((1536, 8192), jnp.float32, sharding=shd0),
                            sd((4096, 8192), jnp.float8_e4m3fn, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                        )
                        .lower(lowering_platforms=("tpu",))
                    )
                    imem_d512 = int(
                        getattr(low_d512.compile().memory_analysis(), "generated_code_size_in_bytes", -1)
                    )
                    assert 0 < imem_d512 <= 1_960_000, (
                        f"w39 kernel_d blk512 {topo_name} imem={imem_d512} > 1_960_000"
                    )
                    del low_d512
                    jax.clear_caches()
                    py_gc.collect()
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_w40_kernel_d_slab4_skip_last_and_bf16_amax_parity_and_aot() -> None:
    """Verify Wave-33 pre-gmm-w40 kernel_d slab-4 guarded prefetch (skipping last-step drain)
    & bf16 amax in _quantize_row_blk512_fp8: race-detected 0-ULP parity across num_steps=1/3,
    partial row_start/num_rows, qbs=512/4096, and MXU/VPU paths + TPU7x 2x2x1/2x2x2 AOT IMEM.
    """
    import gc as py_gc

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261140)
    real_pc = pl.pallas_call

    def _eager_pc(*args, **kwargs):
        kwargs["interpret"] = eager_interp
        return real_pc(*args, **kwargs)

    kd_env = {
        "SGLANG_TPU_MUSE_KERNEL_D_OPT": "7",
        "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "512",
        "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        "SGLANG_TPU_MUSE_KERNEL_D_ZERO_SPILL": "0",
        "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
    }

    try:
        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            wunp = jnp.asarray(
                (rng.standard_normal((4096, 8192)) * 0.15).astype(np.float32),
                jnp.float8_e4m3fn,
            )
            v_sc = jnp.asarray(rng.uniform(0.5, 1.5, (8192,)).astype(np.float32))
            v_nw = jnp.asarray(rng.uniform(-0.2, 0.5, (8192,)).astype(np.float32))
            v_a = jnp.asarray(rng.uniform(0.8, 1.2, (8192,)).astype(np.float32))
            v_b = jnp.asarray(rng.uniform(0.4, 0.8, (8192,)).astype(np.float32))

            # 1. Exact 0-ULP race-detected parity (salu_overlap=1 slab-4 guarded vs salu_overlap=0)
            # across num_steps=1 (cs=128), num_steps=3 (cs=384), qbs=512 & 4096, and partial row slice.
            for cs, qbs_v, r_st, n_rows in (
                (128, 512, 0, None),
                (128, 4096, 0, None),
                (384, 512, 0, None),
                (256, 4096, 0, None),
                (256, 512, 128, 128),
            ):
                o3d = jnp.asarray(
                    (rng.standard_normal((cs * 8, 32, 128)) * 0.25).astype(np.float32),
                    jnp.float8_e4m3fn,
                )
                invp = jnp.asarray(
                    rng.permutation(cs * 8).astype(np.int32).reshape(cs, 8)
                )
                tw = jnp.asarray(
                    rng.uniform(0.05, 0.25, size=(cs, 8)).astype(np.float32),
                    jnp.bfloat16,
                )
                smid = jnp.asarray(
                    (rng.standard_normal((cs, 8192)) * 0.3).astype(np.float32)
                )
                with (
                    mock.patch.dict(os.environ, kd_env),
                    mock.patch.object(pl, "pallas_call", _eager_pc),
                ):
                    ns_so, ni_so = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                        o3d, invp, tw, smid, wunp, v_sc, v_nw, v_a, v_b, v_nw,
                        tok_tile=128, fp8_unpool=True, fp8_unpool_qbs=qbs_v,
                        emit_static_fp8_attn_in=True, scrub_mxu_nan=False,
                        row_start=r_st, num_rows=n_rows,
                    )
                    with mock.patch.dict(
                        os.environ, {"SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "0"}
                    ):
                        ns_ref, ni_ref = (
                            kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                o3d, invp, tw, smid, wunp, v_sc, v_nw, v_a, v_b, v_nw,
                                tok_tile=128, fp8_unpool=True, fp8_unpool_qbs=qbs_v,
                                t64_sub_n=256 if qbs_v == 512 else 512,
                                emit_static_fp8_attn_in=True, scrub_mxu_nan=False,
                                row_start=r_st, num_rows=n_rows,
                            )
                        )
                row_sl = slice(r_st, r_st + (cs if n_rows is None else n_rows))
                np.testing.assert_array_equal(
                    np.asarray(ns_so)[row_sl], np.asarray(ns_ref)[row_sl]
                )
                np.testing.assert_array_equal(
                    np.asarray(ni_so.astype(jnp.float32)),
                    np.asarray(ni_ref.astype(jnp.float32)),
                )
                jax.clear_caches()
                py_gc.collect()

            # 2. Non-MXU use_blk_fp8_unpool path exercising bf16 _quantize_row_blk512_fp8 (L960).
            cs_v = 128
            o3d_v = jnp.asarray(
                (rng.standard_normal((cs_v * 8, 32, 128)) * 0.25).astype(np.float32),
                jnp.float8_e4m3fn,
            )
            invp_v = jnp.asarray(
                rng.permutation(cs_v * 8).astype(np.int32).reshape(cs_v, 8)
            )
            tw_v = jnp.asarray(
                rng.uniform(0.05, 0.25, size=(cs_v, 8)).astype(np.float32),
                jnp.bfloat16,
            )
            smid_v = jnp.asarray(
                (rng.standard_normal((cs_v, 8192)) * 0.3).astype(np.float32)
            )
            with (
                mock.patch.dict(
                    os.environ,
                    {**kd_env, "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "0"},
                ),
                mock.patch.object(pl, "pallas_call", _eager_pc),
            ):
                ns_vpu, ni_vpu = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                    o3d_v, invp_v, tw_v, smid_v, wunp, v_sc, v_nw, v_a, v_b, v_nw,
                    tok_tile=128, fp8_unpool=True, fp8_unpool_qbs=512,
                    emit_static_fp8_attn_in=True, scrub_mxu_nan=False,
                )
            assert np.all(np.isfinite(np.asarray(ns_vpu)))
            assert np.all(np.isfinite(np.asarray(ni_vpu.astype(jnp.float32))))
            jax.clear_caches()
            py_gc.collect()

            # 3. Real libtpu TPU7x 2x2x1 & 2x2x2 AOT IMEM checks (qbs=512 & qbs=4096).
            sd = jax.ShapeDtypeStruct
            for topo_name, qbs_v, imem_cap in (
                ("tpu7x=2x2x1", 512, 1_850_000),
                ("tpu7x=2x2x2", 4096, 1_800_000),
            ):
                topo = topologies.get_topology_desc(
                    platform="tpu", topology_name=topo_name
                )
                shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
                with mock.patch.dict(os.environ, kd_env):
                    low_d = (
                        jax.jit(
                            lambda a, b, c, d, e, f, g, h, i, j, _q=qbs_v: (
                                kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                    a, b, c, d, e, f, g, h, i, j,
                                    tok_tile=128,
                                    fp8_unpool=True,
                                    fp8_unpool_qbs=_q,
                                    emit_static_fp8_attn_in=True,
                                    scrub_mxu_nan=False,
                                )
                            )
                        )
                        .trace(
                            sd((1536 * 8, 32, 128), jnp.float8_e4m3fn, sharding=shd0),
                            sd((1536, 8), jnp.int32, sharding=shd0),
                            sd((1536, 8), jnp.bfloat16, sharding=shd0),
                            sd((1536, 8192), jnp.float32, sharding=shd0),
                            sd((4096, 8192), jnp.float8_e4m3fn, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                        )
                        .lower(lowering_platforms=("tpu",))
                    )
                    if qbs_v == 512:
                        assert "_sn256_fp8q512" in low_d.as_text()
                    imem_d = int(
                        getattr(
                            low_d.compile().memory_analysis(),
                            "generated_code_size_in_bytes",
                            -1,
                        )
                    )
                    assert 0 < imem_d <= imem_cap, (
                        f"w40 kernel_d {topo_name} qbs={qbs_v} imem={imem_d} > {imem_cap}"
                    )
                    del low_d
                    jax.clear_caches()
                    py_gc.collect()
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_w41_kernel_b2_m64_and_axis1_top8_parity_and_aot():
    """Verify w41 kernel_b2 64-row Passes 1-3 + axis=1 XLU top-8 parity, ties, and TPU7x AOT."""
    import gc as py_gc
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    import numpy as np

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b2

    rng = np.random.default_rng(20261141)
    orig_pc = pl.pallas_call

    def _eager_pc(*args, **kwargs):
        kwargs = dict(kwargs)
        kwargs["interpret"] = True
        return orig_pc(*args, **kwargs)

    def _np_ref_b1_b2(
        attn, stream, alpha, beta, pre_ffn_nw, wrouter, ebias, wpool, wsc, penw,
        *, row_start, row_end, fp8_wpool=True, emit_fp8_gmm=True, static_fp8_scale=8.0,
    ):
        a = np.asarray(attn[row_start:row_end], np.float32)
        s = np.asarray(stream[row_start:row_end], np.float32)
        al = np.asarray(alpha, np.float32)[None, :]
        be = np.asarray(beta, np.float32)[None, :]
        gn = (np.asarray(pre_ffn_nw, np.float32) + 1.0)[None, :]
        wr = np.asarray(wrouter, np.float32)
        eb = np.asarray(ebias, np.float32)[None, :]
        wp = np.asarray(wpool, np.float32)
        ws = np.asarray(wsc, np.float32)[None, :]
        pe = (np.asarray(penw, np.float32) + 1.0)[None, :]

        # Use exact same JAX vpu_tree_sum_128 + rsqrt + bf16 rounding as kernel_b2 (0-ULP smid!).
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_b1
        a_j = jnp.asarray(a, jnp.float32)
        sq_a = jnp.zeros((a.shape[0], 128), dtype=jnp.float32)
        for c0 in range(0, 8192, 256):
            a_s = a_j[:, c0 : c0 + 256]
            sq_a = sq_a + kernel_b1.vpu_tree_sum_128(a_s * a_s)
        inv_a = np.asarray(
            jax.lax.rsqrt(
                jnp.sum(sq_a, axis=1, keepdims=True) * jnp.float32(1.0 / 8192.0)
                + jnp.float32(1e-8)
            ),
            np.float32,
        )
        branch = np.asarray((a_j * inv_a).astype(jnp.bfloat16), np.float32)
        smid = al * s + be * branch
        sm_j = jnp.asarray(smid, jnp.float32)
        sq_m = jnp.zeros((a.shape[0], 128), dtype=jnp.float32)
        for c0 in range(0, 8192, 256):
            s_s = sm_j[:, c0 : c0 + 256]
            sq_m = sq_m + kernel_b1.vpu_tree_sum_128(s_s * s_s)
        inv_m = np.asarray(
            jax.lax.rsqrt(
                jnp.sum(sq_m, axis=1, keepdims=True) * jnp.float32(1.0 / 8192.0)
                + jnp.float32(1e-5)
            ),
            np.float32,
        )
        r_f32 = smid * inv_m * gn
        logits = r_f32 @ wr
        sc = 1.0 / (1.0 + np.exp(-logits * 0.17677669529663687))
        cur = sc + eb
        # Stable lowest-index tie-breaking exact top-8
        ids = np.zeros((a.shape[0], 8), dtype=np.int32)
        w8 = np.zeros((a.shape[0], 8), dtype=np.float32)
        for k in range(8):
            idx = np.argmax(cur, axis=1)
            ids[:, k] = idx
            w8[:, k] = sc[np.arange(a.shape[0]), idx]
            cur[np.arange(a.shape[0]), idx] = -np.inf
        w8 = w8 / (np.sum(w8, axis=1, keepdims=True) + 1e-15)
        if fp8_wpool:
            r_am = np.max(np.abs(r_f32), axis=1, keepdims=True)
            r_sc = np.where(r_am == 0, 0.0, r_am / 448.0)
            r_q = np.asarray(
                jnp.asarray(np.clip(r_f32 / np.where(r_am == 0, 1.0, r_sc), -448.0, 448.0), jnp.float8_e4m3fn),
                np.float32,
            )
            u = (r_q @ wp) * (r_sc * ws)
        else:
            r_b = np.asarray(jnp.asarray(r_f32, jnp.bfloat16), np.float32)
            u = (r_b @ wp) * ws
        u_bf16 = np.asarray(jnp.asarray(u, jnp.bfloat16), np.float32)
        inv_pe = 1.0 / np.sqrt(np.mean(u_bf16 * u_bf16, axis=1, keepdims=True) + 1e-5)
        x_norm = u_bf16 * inv_pe * pe
        if emit_fp8_gmm:
            x_out = np.asarray(
                jnp.asarray(np.clip(x_norm * static_fp8_scale, -448.0, 448.0), jnp.float8_e4m3fn),
                np.float32,
            )
        else:
            x_out = x_norm
        return x_out, smid, ids, w8

    b2_env = {
        "SGLANG_TPU_MUSE_KERNEL_FUSED_B1_B2": "4",
        "SGLANG_TPU_MUSE_KERNEL_B1_B2_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_LHS": "8.0",
    }

    try:
        t_tot = 384
        attn = jnp.asarray((rng.standard_normal((t_tot, 8192)) * 0.25).astype(np.float32), jnp.bfloat16)
        stream = jnp.asarray((rng.standard_normal((t_tot, 8192)) * 0.3).astype(np.float32))
        alpha = jnp.asarray(rng.uniform(0.8, 1.2, (8192,)).astype(np.float32))
        beta = jnp.asarray(rng.uniform(0.4, 0.8, (8192,)).astype(np.float32))
        nw = jnp.asarray(rng.uniform(-0.2, 0.4, (8192,)).astype(np.float32))
        wrouter = jnp.asarray((rng.standard_normal((8192, 256)) * 0.1).astype(np.float32), jnp.bfloat16)
        ebias = jnp.asarray((rng.standard_normal((256,)) * 0.08).astype(np.float32))
        wpool = jnp.asarray((rng.standard_normal((8192, 4096)) * 0.15).astype(np.float32), jnp.float8_e4m3fn)
        wsc = jnp.asarray(rng.uniform(0.5, 1.5, (4096,)).astype(np.float32))
        penw = jnp.asarray(rng.uniform(-0.2, 0.4, (4096,)).astype(np.float32))

        # 1. Interpret parity: bm=128 dbl (r0_256 + partial r128_384), bm=256 (dbl=0), int8 & bf16 wpool.
        for dbl_v, r_rng, fp8_wp, emit_fp8 in (
            ("1", (0, 256), True, True),
            ("1", (128, 384), True, True),
            ("0", (0, 256), True, True),
            ("1", (0, 128), False, False),
        ):
            env_cur = dict(b2_env, SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM=dbl_v)
            with mock.patch.dict(os.environ, env_cur), mock.patch.object(pl, "pallas_call", _eager_pc):
                res = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                    attn, stream, alpha, beta, nw, wrouter, ebias, wpool, wsc, penw,
                    router_mode="bf16_hilo_pre",
                    fp8_wpool=fp8_wp,
                    row_range=r_rng,
                    emit_fp8_gmm=emit_fp8,
                    static_fp8_scale=8.0 if emit_fp8 else None,
                )
            x_ref, sm_ref, id_ref, w_ref = _np_ref_b1_b2(
                attn, stream, alpha, beta, nw, wrouter, ebias, wpool, wsc, penw,
                row_start=r_rng[0], row_end=r_rng[1],
                fp8_wpool=fp8_wp, emit_fp8_gmm=emit_fp8, static_fp8_scale=8.0,
            )
            if emit_fp8:
                x_got, sc_got, sm_got, id_got, w_got = res
                assert sc_got is None
                assert x_got.shape == (r_rng[1] - r_rng[0], 32, 128)
                x_got_f = np.asarray(x_got, np.float32).reshape(-1, 4096)
                cos_x = float(
                    np.dot(x_got_f.ravel(), x_ref.ravel())
                    / (np.linalg.norm(x_got_f.ravel()) * np.linalg.norm(x_ref.ravel()) + 1e-30)
                )
                assert cos_x > 0.9999, f"cos_x={cos_x} for dbl={dbl_v} r={r_rng}"
            else:
                x_i8_got, sm_got, id_got, w_got = res
                assert x_i8_got.shape == (r_rng[1] - r_rng[0], 4224)
            np.testing.assert_allclose(np.asarray(sm_got, np.float32), sm_ref, rtol=1e-4, atol=2e-4)
            np.testing.assert_array_equal(np.asarray(id_got, np.int32), id_ref)
            np.testing.assert_allclose(np.asarray(w_got, np.float32), w_ref, rtol=2e-2, atol=2e-3)

        # 2. Explicit all-zero router tie-breaking check: must pick [0, 1, ..., 7] deterministically.
        with mock.patch.dict(os.environ, b2_env), mock.patch.object(pl, "pallas_call", _eager_pc):
            _, _, _, ids_tie, ws_tie = kernel_b2.pallas_fused_b1_b2_wpool_quant(
                jnp.zeros((128, 8192), jnp.bfloat16),
                jnp.ones((128, 8192), jnp.float32),
                alpha, beta, nw,
                jnp.zeros((8192, 256), jnp.bfloat16),
                jnp.zeros((256,), jnp.float32),
                wpool, wsc, penw,
                router_mode="bf16_hilo_pre",
                fp8_wpool=True,
                emit_fp8_gmm=True,
                static_fp8_scale=8.0,
            )
        np.testing.assert_array_equal(
            np.asarray(ids_tie, np.int32),
            np.broadcast_to(np.arange(8, dtype=np.int32)[None, :], (128, 8)),
        )
        np.testing.assert_allclose(
            np.asarray(ws_tie, np.float32),
            np.full((128, 8), 0.125, dtype=np.float32),
            atol=1e-2,
        )
        jax.clear_caches()
        py_gc.collect()

        # 3. Real libtpu TPU7x AOT IMEM & kernel-name checks (2x2x1 1024/512 + 2x2x2 256/512 + bm256).
        sd = jax.ShapeDtypeStruct
        for topo_name, out_r, dbl_v, imem_cap, name_frag in (
            ("tpu7x=2x2x1", 1024, "1", 1_160_000, "pallas_fused_b1_b2_bf16_hilo_pre_fp8_r0_1024_bm128_f256_dbl_outfp8_s8"),
            ("tpu7x=2x2x1", 512, "1", 1_190_000, "pallas_fused_b1_b2_bf16_hilo_pre_fp8_r0_512_bm128_f256_dbl_outfp8_s8"),
            ("tpu7x=2x2x2", 256, "1", 1_140_000, "pallas_fused_b1_b2_bf16_hilo_pre_fp8_r0_256_bm128_f256_dbl_outfp8_s8"),
            ("tpu7x=2x2x1", 512, "0", 1_970_000, "pallas_fused_b1_b2_bf16_hilo_pre_fp8_r0_512_bm256_f256_outfp8_s8"),
        ):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
            env_aot = dict(b2_env, SGLANG_TPU_MUSE_KERNEL_B2_DBL_STREAM=dbl_v)
            with mock.patch.dict(os.environ, env_aot):
                low_b2 = (
                    jax.jit(
                        lambda a, s, al, be, nw_v, wr, eb, wp, ws_v, pe_v, _r=out_r: (
                            kernel_b2.pallas_fused_b1_b2_wpool_quant(
                                a, s, al, be, nw_v, wr, eb, wp, ws_v, pe_v,
                                router_mode="bf16_hilo_pre",
                                fp8_wpool=True,
                                row_range=(0, _r),
                                emit_fp8_gmm=True,
                                static_fp8_scale=8.0,
                            )
                        )
                    )
                    .trace(
                        sd((out_r, 8192), jnp.bfloat16, sharding=shd0),
                        sd((out_r, 8192), jnp.float32, sharding=shd0),
                        sd((8192,), jnp.float32, sharding=shd0),
                        sd((8192,), jnp.float32, sharding=shd0),
                        sd((8192,), jnp.float32, sharding=shd0),
                        sd((8192, 256), jnp.bfloat16, sharding=shd0),
                        sd((256,), jnp.float32, sharding=shd0),
                        sd((8192, 4096), jnp.float8_e4m3fn, sharding=shd0),
                        sd((4096,), jnp.float32, sharding=shd0),
                        sd((4096,), jnp.float32, sharding=shd0),
                    )
                    .lower(lowering_platforms=("tpu",))
                )
                assert name_frag in low_b2.as_text()
                imem_b2 = int(
                    getattr(
                        low_b2.compile().memory_analysis(),
                        "generated_code_size_in_bytes",
                        -1,
                    )
                )
                assert 0 < imem_b2 <= imem_cap, (
                    f"w41 kernel_b2 {topo_name} r={out_r} dbl={dbl_v} imem={imem_b2} > {imem_cap}"
                )
                del low_b2
                jax.clear_caches()
                py_gc.collect()
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_w42_routing_swar8_spiral_compact_parity_and_aot():
    """Verify w42 8*t+r/SWAR-8 sortfree_route, rot8+lax.cond+spiral/16K compact, and SWAR-8+LUT qblock + TPU7x AOT."""
    jax = pytest.importorskip("jax")
    import gc as py_gc
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.muse_prefill_kernels.eplb import remap_zeroglue_virtual_ids
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        pallas_compact_local_packed_keys,
        pallas_local_inv_perm_and_counts,
        pallas_qblock_remap_virtual_ids,
    )

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(42026)

    def _expected_sorted_keys(
        g_np: np.ndarray,
        go_py: int,
        e_loc: int,
        ep_sz: int,
        me_py: int,
        rot_rs: bool,
    ) -> np.ndarray:
        t_glob = g_np.shape[0]
        tok_bits = max(1, (t_glob - 1).bit_length())
        flat = g_np.reshape(-1).astype(np.int64)
        toks = np.repeat(np.arange(t_glob, dtype=np.int64), 8)
        rel = flat - go_py
        mask = (rel >= 0) & (rel < e_loc)
        sel_rel = rel[mask]
        sel_tok = toks[mask]
        if rot_rs:
            chunk_sz = t_glob // ep_sz
            chip = ((sel_tok // chunk_sz) + (ep_sz - 1) - me_py) % ep_sz
            sel_tok = chip * chunk_sz + (sel_tok % chunk_sz)
        return np.sort((sel_rel << tok_bits) | sel_tok)

    def _ref_inv_perm_counts(
        l_np: np.ndarray,
        g_np: np.ndarray,
        go_py: int,
        me_py: int,
        ep_sz: int,
        e_loc: int,
        has_pad: bool,
        zero_local_start: bool,
    ):
        t_loc, topk = l_np.shape
        n_exp = ep_sz * e_loc
        flat = l_np.reshape(-1)
        perm = np.argsort(flat, kind="stable")
        inv = np.empty_like(perm, dtype=np.int32)
        inv[perm] = np.arange(flat.size, dtype=np.int32)
        inv = inv.reshape(t_loc, topk)

        g_chips = g_np.reshape(ep_sz, t_loc * topk)
        bef_c = np.sum(g_chips < go_py, axis=1).astype(np.int32)
        ce = np.zeros((e_loc, ep_sz), dtype=np.int32)
        for e in range(e_loc):
            ce[e] = np.sum(g_chips == (go_py + e), axis=1)
        gs = np.zeros((n_exp,), dtype=np.int32)
        gs[go_py : go_py + e_loc] = np.sum(ce, axis=1)
        my_hits = int(np.sum(ce[:, me_py]))
        if has_pad:
            act_my = int(np.sum(g_chips[me_py] < n_exp))
            t_recv = np.int32(act_my - my_hits)
        else:
            t_recv = np.int32(t_loc * topk - my_hits)
        loc_start = np.int32(0 if zero_local_start else int(np.sum(bef_c)))
        hdr = np.concatenate(
            [np.array([loc_start, t_recv], dtype=np.int32), bef_c, ce.reshape(-1)]
        )
        return inv, gs, hdr, t_recv

    try:
        with _tpu7x_cpu_context(interpret=False):
            # 1. pallas_local_inv_perm_and_counts: 8*t+r layout, trimmed last strip, and
            #    multi-super-chunk SWAR-8 Part B (incl. el=32 _fold_bef=False, el=22 8/8 slots,
            #    t_loc=4096 g_rows_per_chip=256 > 192 super-chunk flush, and zero_local_start=False).
            for ep_sz, e_loc, t_loc, has_pad, z_ls, rk, np_flag in (
                (8, 36, 256, True, True, 3, True),
                (16, 22, 128, True, True, 9, True),
                (16, 22, 128, False, True, 5, False),
                (8, 32, 256, False, False, 4, True),
                (8, 36, 4096, False, True, 2, True),
            ):
                t_glob = ep_sz * t_loc
                n_exp = ep_sz * e_loc
                tot_b = n_exp + (1 if has_pad else 0)
                g_np = rng.integers(0, n_exp, size=(t_glob, 8), dtype=np.int32)
                if has_pad:
                    g_np[rk * t_loc : rk * t_loc + 16, :] = n_exp
                else:
                    # Exercise intra-token duplicate tie-breaking on real expert IDs.
                    g_np[rk * t_loc : rk * t_loc + 24, 0:3] = rk * e_loc + 5
                l_np = g_np[rk * t_loc : (rk + 1) * t_loc]
                go_py = rk * e_loc
                ref = _ref_inv_perm_counts(
                    l_np, g_np, go_py, rk, ep_sz, e_loc, has_pad, z_ls
                )
                got = pallas_local_inv_perm_and_counts(
                    jnp.asarray(l_np),
                    jnp.asarray(g_np),
                    jnp.int32(go_py),
                    jnp.int32(rk),
                    ep_size=ep_sz,
                    num_local_experts=e_loc,
                    total_id_buckets=tot_b,
                    has_pad_sentinel=has_pad,
                    zero_local_start=z_ls,
                    native_pack=np_flag,
                    interpret=eager_interp,
                )
                for idx, (ra, ga) in enumerate(zip(ref, got)):
                    assert np.array_equal(np.asarray(ga), np.asarray(ra)), (
                        f"w42 sortfree mismatch out[{idx}] ep={ep_sz} el={e_loc} "
                        f"tl={t_loc} pad={has_pad} zls={z_ls} np={np_flag}"
                    )

            # 2. pallas_compact_local_packed_keys: adaptive 16K/32K out32, Stage-1 rot8+1D with
            #    lax.cond 2D fallback (exact Tier-1 preservation at p=0.22), and exact spiral Stage 2
            #    (100% Tier-0 at 1.25x load on EP=16 T=24576!).
            for t_glob, ep_sz, e_loc, rk, p_loc, exp_o32, exp_tier, rot_rs in (
                (24576, 16, 22, 11, 1.25 / 16.0, 16384, 0, True),
                (16384, 16, 22, 7, 1.20 / 16.0, 16384, 0, True),
                (8192, 8, 36, 5, 1.20 / 8.0, 16384, 0, True),
                (24576, 8, 36, 3, 1.20 / 8.0, 32768, 0, True),
                (24576, 8, 36, 2, 0.22, 32768, 1, False),
                (24576, 8, 36, 1, 1.0, 32768, 2, True),
            ):
                go_py = rk * e_loc
                is_loc_m = rng.random((t_glob, 8)) < p_loc
                loc_ids = go_py + rng.integers(0, e_loc, size=(t_glob, 8), dtype=np.int32)
                rem_ids = ((rk + 1) % ep_sz) * e_loc + rng.integers(
                    0, e_loc, size=(t_glob, 8), dtype=np.int32
                )
                g_np = np.where(is_loc_m, loc_ids, rem_ids).astype(np.int32)
                o32, omid, tier = pallas_compact_local_packed_keys(
                    jnp.asarray(g_np),
                    jnp.int32(go_py),
                    jnp.int32(rk),
                    num_local_experts=e_loc,
                    ep_size=ep_sz,
                    rotate_rs=rot_rs,
                    interpret=eager_interp,
                )
                assert o32.shape == (exp_o32,), (
                    f"w42 compact o32 shape {o32.shape} != ({exp_o32},)"
                )
                assert int(tier) == exp_tier, (
                    f"w42 compact tg={t_glob} ep={ep_sz} p={p_loc}: tier={int(tier)} != {exp_tier}"
                )
                if exp_tier < 2:
                    tok_bits = max(1, (t_glob - 1).bit_length())
                    sentinel_py = e_loc << tok_bits
                    exp_keys = _expected_sorted_keys(g_np, go_py, e_loc, ep_sz, rk, rot_rs)
                    buf = np.asarray(o32 if exp_tier == 0 else omid)
                    assert np.array_equal(np.sort(buf[buf < sentinel_py]), exp_keys)
                    assert np.all(buf[buf >= sentinel_py] == sentinel_py)

            # 3. pallas_qblock_remap_virtual_ids: SWAR-8 owner + SWAR-8 replica + _div_q Po2 & non-Po2
            #    + VMEM LUT Pass 2 across EP=8/16, num_replicas=4/6/10, T=8K/16K/24K, incl. pad sentinels!
            for ep_sz, base_loc, n_rep, t_tot, rk, q_val, add_pad in (
                (8, 32, 4, 24576, 3, 128, True),
                (16, 16, 6, 24576, 13, 128, True),
                (8, 32, 4, 16384, 5, 128, False),
                (8, 32, 10, 16384, 2, 128, True),
                (8, 32, 4, 16384, 6, 96, False),
                (16, 16, 6, 8192, 9, 128, True),
            ):
                e_loc = base_loc + n_rep
                g_np = rng.integers(0, ep_sz * base_loc, size=(t_tot, 8), dtype=np.int32)
                hot_m = rng.random((t_tot, 8)) < 0.25
                g_np = np.where(
                    hot_m,
                    rng.integers(0, n_rep, size=(t_tot, 8), dtype=np.int32),
                    g_np,
                ).astype(np.int32)
                if add_pad:
                    g_np[-128:, :] = ep_sz * base_loc
                g_j, rk_j = jnp.asarray(g_np), jnp.int32(rk)
                with mock.patch.dict(
                    os.environ, {"SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "0"}
                ):
                    ref_g, ref_l = remap_zeroglue_virtual_ids(
                        g_j,
                        rk_j,
                        ep_size=ep_sz,
                        num_local_experts=e_loc,
                        num_base_local=base_loc,
                        quantum=q_val,
                        mode="q_block",
                    )
                got_g, got_l = pallas_qblock_remap_virtual_ids(
                    g_j,
                    rk_j,
                    ep_size=ep_sz,
                    num_local_experts=e_loc,
                    num_base_local=base_loc,
                    quantum=q_val,
                    interpret=eager_interp,
                )
                assert np.array_equal(np.asarray(got_g), np.asarray(ref_g))
                assert np.array_equal(np.asarray(got_l), np.asarray(ref_l))

            # 4. Real libtpu TPU7x AOT Mosaic compile + strict IMEM caps (2x2x1 EP=8 & 2x2x2 EP=16).
            sd = jax.ShapeDtypeStruct
            for topo_name, ep_sz, base_loc, e_loc in (
                ("tpu7x=2x2x1", 8, 32, 36),
                ("tpu7x=2x2x2", 16, 16, 22),
            ):
                topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
                shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
                for t_tot in (8192, 24576):
                    t_loc = t_tot // ep_sz
                    c_ip = (
                        jax.jit(
                            lambda l, g, go, me, _ep=ep_sz, _el=e_loc: pallas_local_inv_perm_and_counts(
                                l,
                                g,
                                go,
                                me,
                                ep_size=_ep,
                                num_local_experts=_el,
                                total_id_buckets=_ep * _el,
                                has_pad_sentinel=False,
                                zero_local_start=True,
                                native_pack=True,
                            )
                        )
                        .trace(
                            sd((t_loc, 8), jnp.int32, sharding=shd0),
                            sd((t_tot, 8), jnp.int32, sharding=shd0),
                            sd((), jnp.int32, sharding=shd0),
                            sd((), jnp.int32, sharding=shd0),
                        )
                        .lower()
                        .compile()
                    )
                    imem_ip = int(
                        getattr(c_ip.memory_analysis(), "generated_code_size_in_bytes", -1)
                    )
                    assert 0 < imem_ip <= 530_000, (
                        f"w42 sortfree {topo_name} T={t_tot} imem={imem_ip}"
                    )

                    c_cmp = (
                        jax.jit(
                            lambda g, go, me, _ep=ep_sz, _el=e_loc: pallas_compact_local_packed_keys(
                                g, go, me, num_local_experts=_el, ep_size=_ep, rotate_rs=True
                            )
                        )
                        .trace(
                            sd((t_tot, 8), jnp.int32, sharding=shd0),
                            sd((), jnp.int32, sharding=shd0),
                            sd((), jnp.int32, sharding=shd0),
                        )
                        .lower()
                        .compile()
                    )
                    imem_cmp = int(
                        getattr(c_cmp.memory_analysis(), "generated_code_size_in_bytes", -1)
                    )
                    assert 0 < imem_cmp <= 390_000, (
                        f"w42 compact {topo_name} T={t_tot} imem={imem_cmp}"
                    )

                    c_qb = (
                        jax.jit(
                            lambda g, me, _ep=ep_sz, _bl=base_loc, _el=e_loc: pallas_qblock_remap_virtual_ids(
                                g, me, ep_size=_ep, num_local_experts=_el, num_base_local=_bl
                            )
                        )
                        .trace(
                            sd((t_tot, 8), jnp.int32, sharding=shd0),
                            sd((), jnp.int32, sharding=shd0),
                        )
                        .lower()
                        .compile()
                    )
                    imem_qb = int(
                        getattr(c_qb.memory_analysis(), "generated_code_size_in_bytes", -1)
                    )
                    qb_cap = 570_000 if ep_sz == 8 else 1_070_000
                    assert 0 < imem_qb <= qb_cap, (
                        f"w42 qblock {topo_name} T={t_tot} imem={imem_qb} > {qb_cap}"
                    )
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_w43_kernel_d_step0_gfirst_and_m64_p34_parity_and_aot() -> None:
    """Verify w43 kernel_d step-0 gather-before-wunpool + 64-row Phase 3/4 sub-tiling:
    race-detected 0-ULP parity across static-fp8, dyn-fp8, bf16, partial slices,
    qbs=512/4096, and scrub_mxu_nan=False/True + TPU7x 2x2x1/2x2x2 AOT IMEM.
    """
    import gc as py_gc

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261143)
    real_pc = pl.pallas_call

    def _eager_pc(*args, **kwargs):
        kwargs["interpret"] = eager_interp
        return real_pc(*args, **kwargs)

    kd_env = {
        "SGLANG_TPU_MUSE_KERNEL_D_OPT": "7",
        "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "512",
        "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
        "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
        "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_D_ZERO_SPILL": "0",
        "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
    }
    kd_ref_env = {**kd_env, "SGLANG_TPU_MUSE_KERNEL_D_OPT": "5"}

    try:
        with (
            mock.patch(
                "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                return_value="TPU v7",
            ),
            jax.default_device(jax.devices("cpu")[0]),
        ):
            wunp = jnp.asarray(
                (rng.standard_normal((4096, 8192)) * 0.15).astype(np.float32),
                jnp.float8_e4m3fn,
            )
            v_sc = jnp.asarray(rng.uniform(0.5, 1.5, (8192,)).astype(np.float32))
            v_nw = jnp.asarray(rng.uniform(-0.2, 0.5, (8192,)).astype(np.float32))
            v_a = jnp.asarray(rng.uniform(0.8, 1.2, (8192,)).astype(np.float32))
            v_b = jnp.asarray(rng.uniform(0.4, 0.8, (8192,)).astype(np.float32))
            v_ni = jnp.asarray(rng.uniform(0.2, 0.9, (8192,)).astype(np.float32))

            # 1. Exact 0-ULP race-detected parity: tok_tile=128 (p34_r_blk=64, step0_gfirst)
            # vs tok_tile=64 (single-block p34_r_blk=64, d_opt=5 no d_fuse_p34, same p_step=256).
            for cs, qbs_v, r_st, n_rows, scrub_v in (
                (128, 512, 0, None, False),
                (256, 512, 0, None, True),
                (128, 4096, 0, None, False),
                (256, 512, 128, 128, False),
            ):
                o3d = jnp.asarray(
                    (rng.standard_normal((cs * 8, 32, 128)) * 0.25).astype(np.float32),
                    jnp.float8_e4m3fn,
                )
                invp = jnp.asarray(
                    rng.permutation(cs * 8).astype(np.int32).reshape(cs, 8)
                )
                tw = jnp.asarray(
                    rng.uniform(0.05, 0.25, size=(cs, 8)).astype(np.float32),
                    jnp.bfloat16,
                )
                smid = jnp.asarray(
                    (rng.standard_normal((cs, 8192)) * 0.3).astype(np.float32)
                )
                with (
                    mock.patch.dict(os.environ, kd_env),
                    mock.patch.object(pl, "pallas_call", _eager_pc),
                ):
                    ns_128, ni_128 = (
                        kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            o3d, invp, tw, smid, wunp, v_sc, v_nw, v_a, v_b, v_ni,
                            tok_tile=128, fp8_unpool=True, fp8_unpool_qbs=qbs_v,
                            emit_static_fp8_attn_in=True, scrub_mxu_nan=scrub_v,
                            row_start=r_st, num_rows=n_rows,
                        )
                    )
                with (
                    mock.patch.dict(
                        os.environ,
                        {**kd_ref_env, "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "0"},
                    ),
                    mock.patch.object(pl, "pallas_call", _eager_pc),
                ):
                    ns_64, ni_64 = (
                        kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            o3d, invp, tw, smid, wunp, v_sc, v_nw, v_a, v_b, v_ni,
                            tok_tile=64, fp8_unpool=True, fp8_unpool_qbs=qbs_v,
                            t64_sub_n=256 if qbs_v == 512 else 512,
                            emit_static_fp8_attn_in=True, scrub_mxu_nan=scrub_v,
                            row_start=r_st, num_rows=n_rows,
                        )
                    )
                row_sl = slice(r_st, r_st + (cs if n_rows is None else n_rows))
                np.testing.assert_array_equal(
                    np.asarray(ns_128)[row_sl], np.asarray(ns_64)[row_sl]
                )
                np.testing.assert_array_equal(
                    np.asarray(ni_128.astype(jnp.float32)),
                    np.asarray(ni_64.astype(jnp.float32)),
                )
                jax.clear_caches()
                py_gc.collect()

            # 2. Exercise emit_fp8_attn_in=True (amax_parts + inv_q_sc) & bf16 fallback paths.
            cs_m = 128
            o3d_m = jnp.asarray(
                (rng.standard_normal((cs_m * 8, 32, 128)) * 0.25).astype(np.float32),
                jnp.float8_e4m3fn,
            )
            invp_m = jnp.asarray(
                rng.permutation(cs_m * 8).astype(np.int32).reshape(cs_m, 8)
            )
            tw_m = jnp.asarray(
                rng.uniform(0.05, 0.25, size=(cs_m, 8)).astype(np.float32),
                jnp.bfloat16,
            )
            smid_m = jnp.asarray(
                (rng.standard_normal((cs_m, 8192)) * 0.3).astype(np.float32)
            )
            for emit_dyn, emit_stat in ((True, False), (False, False)):
                with (
                    mock.patch.dict(os.environ, kd_ref_env),
                    mock.patch.object(pl, "pallas_call", _eager_pc),
                ):
                    ns_m, ni_m = (
                        kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            o3d_m, invp_m, tw_m, smid_m, wunp, v_sc, v_nw, v_a, v_b, v_ni,
                            tok_tile=128, fp8_unpool=True, fp8_unpool_qbs=512,
                            emit_fp8_attn_in=emit_dyn,
                            emit_static_fp8_attn_in=emit_stat,
                            scrub_mxu_nan=False,
                        )
                    )
                assert np.all(np.isfinite(np.asarray(ns_m)))
                assert np.all(np.isfinite(np.asarray(ni_m.astype(jnp.float32))))
                jax.clear_caches()
                py_gc.collect()

            # 3. Real libtpu TPU7x AOT IMEM checks across TP8_24K, TP16_24K, TP8_8K
            # (strictly lower IMEM than frozen w42 baselines 1,904,640 / 1,788,416 / 1,635,328).
            sd = jax.ShapeDtypeStruct
            for topo_name, cs_aot, imem_cap in (
                ("tpu7x=2x2x1", 3072, 1_904_000),
                ("tpu7x=2x2x2", 1536, 1_788_000),
                ("tpu7x=2x2x1", 1024, 1_635_000),
            ):
                topo = topologies.get_topology_desc(
                    platform="tpu", topology_name=topo_name
                )
                shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
                with mock.patch.dict(os.environ, kd_env):
                    comp_d = (
                        jax.jit(
                            lambda a, b, c, d, e, f, g, h, i, j: (
                                kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                    a, b, c, d, e, f, g, h, i, j,
                                    emit_static_fp8_attn_in=True,
                                    scrub_mxu_nan=False,
                                )
                            )
                        )
                        .trace(
                            sd((cs_aot * 8, 32, 128), jnp.float8_e4m3fn, sharding=shd0),
                            sd((cs_aot, 8), jnp.int32, sharding=shd0),
                            sd((cs_aot, 8), jnp.bfloat16, sharding=shd0),
                            sd((cs_aot, 8192), jnp.float32, sharding=shd0),
                            sd((4096, 8192), jnp.float8_e4m3fn, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                            sd((8192,), jnp.float32, sharding=shd0),
                        )
                        .lower(lowering_platforms=("tpu",))
                        .compile()
                    )
                imem_d = int(
                    getattr(
                        comp_d.memory_analysis(),
                        "generated_code_size_in_bytes",
                        -1,
                    )
                )
                assert 0 < imem_d <= imem_cap, (
                    f"w43 kernel_d {topo_name} cs={cs_aot} imem={imem_d} > {imem_cap}"
                )
                del comp_d
                jax.clear_caches()
                py_gc.collect()
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_w49_bitonic_sort_decode_large_keys_parity_and_aot() -> None:
    """Verify pre-gmm-w49 Tier-1 64K/128K Pallas VMEM bitonic sort + decode:
    1. Exact 0-ULP parity vs jnp.sort+decode for n in (65536, 131072), rotate_rs in (False, True),
       and both pow2 (2048/4096) and div3 (3072) chunk_size under race-detect Interpret.
    2. TPU7x AOT HLO on 2x2x1 (24K/32K) and 2x2x2 (24K/32K/48K): emits
       pallas_bitonic_sort_decode_{65536,131072}, 0 stablehlo.scatter, compact IMEM.
    """
    jax = pytest.importorskip("jax")
    import gc as py_gc
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
        compute_block_scatter_routing,
    )
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        pallas_bitonic_sort_decode_large_keys,
    )

    interp_params = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261249)

    # 1. Direct 64K & 128K bitonic sort + decode 0-ULP parity under race-detect Interpret.
    with _tpu7x_cpu_context(interpret=False):
        with pytest.raises(ValueError, match="65536, 131072, or 262144"):
            pallas_bitonic_sort_decode_large_keys(
                jnp.zeros((32768,), dtype=jnp.int32),
                jnp.int32(0),
                num_tokens=16384,
                chunk_size=2048,
                ep_size=8,
                num_local_experts=32,
                rotate_rs=True,
            )

        for n_keys, ep_sz, t_loc, n_loc_e, rot_rs, my_id_i in (
            (65536, 8, 3072, 32, True, 3),
            (65536, 16, 1536, 16, False, 5),
            (131072, 8, 4096, 32, True, 7),
            (131072, 16, 3072, 16, True, 11),
        ):
            tot_tok = ep_sz * t_loc
            tok_bits = max(1, (tot_tok - 1).bit_length())
            tok_mask = (1 << tok_bits) - 1
            sentinel = n_loc_e << tok_bits
            n_active = int(n_keys * 0.65)
            bkts = rng.integers(0, n_loc_e, size=n_active, dtype=np.int32)
            toks = rng.integers(0, tot_tok, size=n_active, dtype=np.int32)
            active_keys = (bkts << tok_bits) | toks
            keys_np = np.concatenate(
                [active_keys, np.full(n_keys - n_active, sentinel, dtype=np.int32)]
            )
            rng.shuffle(keys_np)

            got = np.asarray(
                pallas_bitonic_sort_decode_large_keys(
                    jnp.asarray(keys_np),
                    jnp.int32(my_id_i),
                    num_tokens=tot_tok,
                    chunk_size=t_loc,
                    ep_size=ep_sz,
                    num_local_experts=n_loc_e,
                    rotate_rs=rot_rs,
                    interpret=interp_params,
                )
            )
            sk = np.sort(keys_np)
            is_valid = sk < sentinel
            raw_tok = sk & tok_mask
            if rot_rs:
                orig_c = (raw_tok // t_loc + my_id_i + 1) % ep_sz
                ref = np.where(is_valid, orig_c * t_loc + (raw_tok % t_loc), 0).astype(np.int32)
            else:
                ref = np.where(is_valid, raw_tok, 0).astype(np.int32)
            np.testing.assert_array_equal(got, ref)
            jax.clear_caches()
            py_gc.collect()

    # 2. Full compute_block_scatter_routing TPU7x AOT HLO & IMEM checks (2x2x1 & 2x2x2).
    try:
        topo_4c = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        topo_8c = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
    except Exception as exc:
        pytest.skip(f"tpu7x AOT topology unavailable: {exc}")

    rt_env = {
        "SGLANG_TPU_MUSE_KERNEL_SORTFREE_PREFILL": "1",
        "SGLANG_TPU_MUSE_KERNEL_COMPACT_LOCAL_SORT": "1",
        "SGLANG_TPU_MUSE_KERNEL_GMM_ROTATE_RS": "2",
    }
    sd = jax.ShapeDtypeStruct
    try:
        with _tpu7x_cpu_context(interpret=False), mock.patch.dict(os.environ, rt_env):
            for topo, ep_sz, tot_tok, n_loc_e, exp_tag, imem_cap in (
                (topo_4c, 8, 24576, 32, "pallas_bitonic_sort_decode_65536_rot", 5_800_000),
                (topo_4c, 8, 32768, 32, "pallas_bitonic_sort_decode_131072_rot", 6_200_000),
                (topo_8c, 16, 24576, 16, "pallas_bitonic_sort_decode_65536_rot", 5_500_000),
                (topo_8c, 16, 32768, 16, "pallas_bitonic_sort_decode_131072_rot", 6_200_000),
                (topo_8c, 16, 49152, 16, "pallas_bitonic_sort_decode_131072_rot", 7_100_000),
            ):
                shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
                hdr_len = 2 + ep_sz + n_loc_e * ep_sz
                comp = (
                    jax.jit(
                        lambda g, go, me, gs, hdr, tr, _ep=ep_sz, _el=n_loc_e: compute_block_scatter_routing(
                            g,
                            go,
                            me,
                            ep_size=_ep,
                            num_local_experts=_el,
                            topk=8,
                            precomputed_counts=(gs, hdr, tr),
                        )
                    )
                    .trace(
                        sd((tot_tok, 8), jnp.int32, sharding=shd0),
                        sd((), jnp.int32, sharding=shd0),
                        sd((), jnp.int32, sharding=shd0),
                        sd((ep_sz * n_loc_e,), jnp.int32, sharding=shd0),
                        sd((hdr_len,), jnp.int32, sharding=shd0),
                        sd((), jnp.int32, sharding=shd0),
                    )
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                hlo = comp.as_text()
                assert exp_tag in hlo, f"Missing {exp_tag} for EP={ep_sz} T={tot_tok}"
                assert "stablehlo.scatter" not in hlo
                imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
                assert 0 < imem <= imem_cap, f"EP={ep_sz} T={tot_tok} imem={imem} > {imem_cap}"
                del comp
                jax.clear_caches()
                py_gc.collect()
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_w13_compact_swar_pack_parity_and_aot():
    """Verify pre-short-w13 SWAR-packed _compact_axis0 + live-range compression parity & AOT IMEM."""
    import gc as py_gc

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import topologies

    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        pallas_compact_local_packed_keys,
    )

    rng = np.random.default_rng(20261203)
    with _tpu7x_cpu_context(interpret=True):
        for ep_sz, t_glob, n_loc_e, rot_rs, skew in (
            (8, 24576, 36, True, "uniform"),
            (8, 24576, 36, True, "burst"),
            (16, 32768, 22, False, "burst"),
            # sentinel_py = 120 << 16 = 7,864,320 < 2^24 boundary at max T=65536 (n_macro=32)
            (8, 65536, 120, True, "burst"),
        ):
            tok_bits = max(1, (t_glob - 1).bit_length())
            sentinel = n_loc_e << tok_bits
            g_np = rng.integers(0, ep_sz * n_loc_e, size=(t_glob, 8), dtype=np.int32)
            if skew == "burst":
                g_np[: t_glob // 4, :] = g_np[: t_glob // 4, :] % n_loc_e
            me_i = 2
            o32, omid, tier = pallas_compact_local_packed_keys(
                jnp.asarray(g_np),
                jnp.int32(0),
                jnp.int32(me_i),
                num_local_experts=n_loc_e,
                ep_size=ep_sz,
                rotate_rs=rot_rs,
            )
            t_v = int(tier)
            arr = np.asarray(o32) if t_v == 0 else (np.asarray(omid) if t_v == 1 else None)
            if arr is not None:
                cs = t_glob // ep_sz
                toks = np.arange(t_glob, dtype=np.int32)[:, None] * np.ones((1, 8), dtype=np.int32)
                is_loc = (g_np >= 0) & (g_np < n_loc_e)
                st = (
                    ((toks // cs + ep_sz - 1 - me_i) % ep_sz) * cs + (toks % cs)
                    if rot_rs
                    else toks
                )
                ref = np.sort(np.where(is_loc, (g_np << tok_bits) | st, sentinel).reshape(-1))
                got = np.sort(arr)
                np.testing.assert_array_equal(got[got < sentinel], ref[ref < sentinel])
            jax.clear_caches()
            py_gc.collect()

    try:
        topo_4c = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        topo_8c = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
    except Exception as exc:
        pytest.skip(f"tpu7x AOT topology unavailable: {exc}")

    sd = jax.ShapeDtypeStruct
    try:
        with _tpu7x_cpu_context(interpret=False):
            for topo, ep_sz, t_glob, n_loc_e in (
                (topo_4c, 8, 24576, 36),
                (topo_8c, 16, 32768, 22),
            ):
                shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
                comp = (
                    jax.jit(
                        lambda g, go, me, _ep=ep_sz, _el=n_loc_e: pallas_compact_local_packed_keys(
                            g, go, me, num_local_experts=_el, ep_size=_ep, rotate_rs=True
                        )
                    )
                    .trace(
                        sd((t_glob, 8), jnp.int32, sharding=shd0),
                        sd((), jnp.int32, sharding=shd0),
                        sd((), jnp.int32, sharding=shd0),
                    )
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
                assert 0 < imem <= 350_000, f"w13 compact EP={ep_sz} T={t_glob} imem={imem} > 350_000"
                del comp
                jax.clear_caches()
                py_gc.collect()
    finally:
        jax.clear_caches()
        py_gc.collect()


def test_w33_fused_qblock_sortfree_u8_mask_and_bitonic_lowreg() -> None:
    """Verify routing_pallas PR #1 (`w33`) optimizations:
    1. `_compact_keys_cfg` sets `out32_rows=512` (65K Tier 0) for `(ep=16, n_macro=32)`.
    2. `pallas_qblock_remap_virtual_ids` unconditional `uint8` fast-path (`global_mask_bytes=None`),
       2-half LUT (`n_blocks=256`), `blks_per_macro in (1,2,4,8)`, and `tok_stride`/`tok_chunk`/`tok_off`.
    3. `pallas_local_inv_perm_and_counts(..., skip_sentinel_bucket=True, return_rank_cnts=True)`.
    4. `pallas_bitonic_sort_decode_large_keys(..., pad_out_len=...)` lowreg + fused merge.
    5. `pallas_fused_qblock_sortfree_route` (including `num_replicas > 8` and `use_two_halves` AOT).
    """
    import gc as py_gc

    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.muse_prefill_kernels.eplb import remap_zeroglue_virtual_ids
    from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.routing_pallas import (
        _compact_keys_cfg,
        pallas_bitonic_sort_decode_large_keys,
        pallas_count_ranks,
        pallas_fused_qblock_sortfree_route,
        pallas_local_inv_perm_and_counts,
        pallas_qblock_remap_virtual_ids,
    )

    assert (
        _compact_keys_cfg(
            t_global=65536, topk=8, ep_size=16, num_local_experts=24
        )["out32_rows"]
        == 512
    )
    assert (
        _compact_keys_cfg(
            t_global=65536, topk=8, ep_size=8, num_local_experts=38
        )["out32_rows"]
        == 256
    )

    eager_interp = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20261233)

    with _tpu7x_cpu_context(interpret=False):
        # 1. pallas_qblock_remap_virtual_ids unconditional uint8 + tok_stride (po2 & non-po2!) + valid_tokens parity.
        for ep_sz, n_base, n_rep, t_loc, tok_stride, tok_off, use_vt in (
            (16, 16, 8, 1024, 2048, 1024, True),
            (16, 16, 8, 3072, 8192, 2048, True),
            (16, 16, 12, 1024, 0, 0, False),
        ):
            t_glob = ep_sz * t_loc
            n_loc = n_base + n_rep
            u8_np = rng.integers(0, ep_sz * n_base, size=(t_glob, 8), dtype=np.uint8)
            vt_val = (ep_sz * tok_stride - 17) if tok_stride > 0 else (t_glob - 17)
            vt_arr = jnp.asarray([vt_val], dtype=jnp.int32)
            rk_i = 5
            rk_j = jnp.int32(rk_i)
            got_g, got_l = pallas_qblock_remap_virtual_ids(
                jnp.asarray(u8_np),
                rk_j,
                ep_size=ep_sz,
                num_local_experts=n_loc,
                num_base_local=n_base,
                topk=8,
                quantum=128,
                valid_tokens=(vt_arr if use_vt else None),
                tok_stride=tok_stride,
                tok_chunk=(t_loc if tok_stride > 0 else 0),
                tok_off=tok_off,
                interpret=eager_interp,
            )
            if use_vt:
                if tok_stride > 0:
                    tok_ids = (
                        np.arange(ep_sz, dtype=np.int32)[:, None] * tok_stride
                        + tok_off
                        + np.arange(t_loc, dtype=np.int32)[None, :]
                    ).reshape(-1, 1)
                else:
                    tok_ids = np.arange(t_glob, dtype=np.int32)[:, None]
                mg_np = np.where(tok_ids < vt_val, u8_np.astype(np.int32), ep_sz * n_base)
            else:
                mg_np = u8_np.astype(np.int32)
            with mock.patch.dict(
                os.environ, {"SGLANG_TPU_MUSE_KERNEL_PALLAS_SORTFREE_ROUTING": "0"}
            ):
                ref_g, ref_l = remap_zeroglue_virtual_ids(
                    jnp.asarray(mg_np),
                    rk_j,
                    ep_size=ep_sz,
                    num_local_experts=n_loc,
                    num_base_local=n_base,
                    mode="q_block",
                    quantum=128,
                )
            np.testing.assert_array_equal(np.asarray(got_g), np.asarray(ref_g))
            np.testing.assert_array_equal(np.asarray(got_l), np.asarray(ref_l))

        # 2. pallas_fused_qblock_sortfree_route + return_rank_cnts + skip_sentinel_bucket parity (EP=16 R=12!).
        ep_sz, n_base, n_rep, t_loc, rk_i = 16, 16, 12, 1024, 3
        t_glob = ep_sz * t_loc
        n_loc = n_base + n_rep
        go_i = rk_i * n_loc
        u8_g_np = rng.integers(0, ep_sz * n_base, size=(t_glob, 8), dtype=np.uint8)
        u8_l_np = u8_g_np[rk_i * t_loc : (rk_i + 1) * t_loc]
        vt_val = t_glob - 29
        vt_arr = jnp.asarray([vt_val], dtype=jnp.int32)
        inv_f, gs_f, gst_f, tr_f, rc_f, ck_f = pallas_fused_qblock_sortfree_route(
            jnp.asarray(u8_g_np),
            jnp.asarray(u8_l_np),
            jnp.int32(go_i),
            jnp.int32(rk_i),
            vt_arr,
            ep_size=ep_sz,
            num_local_experts=n_loc,
            num_base_local=n_base,
            topk=8,
            quantum=128,
            has_pad_sentinel=True,
            zero_local_start=True,
            native_pack=True,
            compact_rotate_rs=True,
            skip_sentinel_bucket=True,
            interpret=eager_interp,
        )
        g_ok = np.arange(t_glob, dtype=np.int32)[:, None] < vt_val
        l_ok = (rk_i * t_loc + np.arange(t_loc, dtype=np.int32))[:, None] < vt_val
        mg_ref = jnp.asarray(np.where(g_ok, u8_g_np.astype(np.int32), ep_sz * n_base))
        gv_r, lv_r = pallas_qblock_remap_virtual_ids(
            mg_ref,
            jnp.int32(rk_i),
            ep_size=ep_sz,
            num_local_experts=n_loc,
            num_base_local=n_base,
            topk=8,
            quantum=128,
            interpret=eager_interp,
        )
        gv_r = jnp.where(jnp.asarray(g_ok), gv_r, jnp.int32(ep_sz * n_loc))
        lv_r = jnp.where(jnp.asarray(l_ok), lv_r, jnp.int32(ep_sz * n_loc))
        inv_r, gs_r, gst_r, tr_r, ck_r = pallas_local_inv_perm_and_counts(
            lv_r,
            gv_r,
            jnp.int32(go_i),
            jnp.int32(rk_i),
            ep_size=ep_sz,
            num_local_experts=n_loc,
            total_id_buckets=ep_sz * n_loc + 1,
            has_pad_sentinel=True,
            zero_local_start=True,
            native_pack=True,
            emit_compact_keys=True,
            compact_rotate_rs=True,
            skip_sentinel_bucket=True,
            return_rank_cnts=True,
            interpret=eager_interp,
        )
        rc_ref = pallas_count_ranks(
            gv_r, ep_size=ep_sz, num_local_experts=n_loc, interpret=eager_interp
        )
        l_act_j = jnp.asarray(l_ok)
        inv_f_m = jnp.where(l_act_j, inv_f, 0)
        inv_r_m = jnp.where(l_act_j, inv_r, 0)
        np.testing.assert_array_equal(np.asarray(inv_f_m), np.asarray(inv_r_m))
        np.testing.assert_array_equal(np.asarray(gs_f), np.asarray(gs_r))
        np.testing.assert_array_equal(np.asarray(gst_f), np.asarray(gst_r))
        assert int(tr_f) == int(tr_r)
        np.testing.assert_array_equal(np.asarray(rc_f), np.asarray(rc_ref))
        np.testing.assert_array_equal(np.asarray(ck_r[3]), np.asarray(rc_ref))

        # 2b. Skewed t_local >= 4096 SWAR-8 rank_hist overflow check (#17478: all-to-one rank + non-po2 tok_chunk=3072).
        for ep_s, nb_s, nr_s, tl_s, ts_s, to_s in (
            (8, 32, 4, 4096, 0, 0),
            (16, 16, 8, 3072, 8192, 2048),
        ):
            tg_s = ep_s * tl_s
            nl_s = nb_s + nr_s
            if ts_s == 0:
                u8_sg = np.full((tg_s, 8), nb_s, dtype=np.uint8)
                vt_s = tg_s
            else:
                u8_sg = rng.integers(0, ep_s * nb_s, size=(tg_s, 8), dtype=np.uint8)
                vt_s = ep_s * ts_s - 73
            u8_sl = u8_sg[:tl_s]
            vt_sj = jnp.asarray([vt_s], dtype=jnp.int32)
            inv_sf, gs_sf, gst_sf, tr_sf, rc_sf, _ = pallas_fused_qblock_sortfree_route(
                jnp.asarray(u8_sg),
                jnp.asarray(u8_sl),
                jnp.int32(0),
                jnp.int32(0),
                vt_sj,
                ep_size=ep_s,
                num_local_experts=nl_s,
                num_base_local=nb_s,
                topk=8,
                quantum=128,
                tok_stride=ts_s,
                tok_chunk=(tl_s if ts_s > 0 else 0),
                tok_off=to_s,
                has_pad_sentinel=True,
                zero_local_start=True,
                native_pack=True,
                compact_rotate_rs=True,
                skip_sentinel_bucket=True,
                interpret=eager_interp,
            )
            gv_sr, lv_sr = pallas_qblock_remap_virtual_ids(
                jnp.asarray(u8_sg),
                jnp.int32(0),
                ep_size=ep_s,
                num_local_experts=nl_s,
                num_base_local=nb_s,
                topk=8,
                quantum=128,
                valid_tokens=vt_sj,
                tok_stride=ts_s,
                tok_chunk=(tl_s if ts_s > 0 else 0),
                tok_off=to_s,
                interpret=eager_interp,
            )
            rc_sref = pallas_count_ranks(
                gv_sr, ep_size=ep_s, num_local_experts=nl_s, interpret=eager_interp
            )
            np.testing.assert_array_equal(np.asarray(rc_sf), np.asarray(rc_sref))
            if ts_s == 0:
                assert tuple(int(v) for v in np.asarray(rc_sf).tolist()) == (
                    0, tg_s * 8, *([0] * (ep_s - 2))
                )
                _, _, _, _, ck_sr = pallas_local_inv_perm_and_counts(
                    lv_sr,
                    gv_sr,
                    jnp.int32(0),
                    jnp.int32(0),
                    ep_size=ep_s,
                    num_local_experts=nl_s,
                    total_id_buckets=ep_s * nl_s + 1,
                    has_pad_sentinel=True,
                    zero_local_start=True,
                    native_pack=True,
                    emit_compact_keys=True,
                    compact_rotate_rs=True,
                    skip_sentinel_bucket=True,
                    return_rank_cnts=True,
                    interpret=eager_interp,
                )
                np.testing.assert_array_equal(np.asarray(ck_sr[3]), np.asarray(rc_sref))
            else:
                inv_sr, gs_sr, gst_sr, tr_sr, _ = pallas_local_inv_perm_and_counts(
                    lv_sr,
                    gv_sr,
                    jnp.int32(0),
                    jnp.int32(0),
                    ep_size=ep_s,
                    num_local_experts=nl_s,
                    total_id_buckets=ep_s * nl_s + 1,
                    has_pad_sentinel=True,
                    zero_local_start=True,
                    native_pack=True,
                    emit_compact_keys=True,
                    compact_rotate_rs=True,
                    skip_sentinel_bucket=True,
                    return_rank_cnts=True,
                    interpret=eager_interp,
                )
                l_ok_s = (np.arange(tl_s, dtype=np.int32) + to_s)[:, None] < vt_s
                np.testing.assert_array_equal(
                    np.asarray(jnp.where(jnp.asarray(l_ok_s), inv_sf, 0)),
                    np.asarray(jnp.where(jnp.asarray(l_ok_s), inv_sr, 0)),
                )
                np.testing.assert_array_equal(np.asarray(gs_sf), np.asarray(gs_sr))
                np.testing.assert_array_equal(np.asarray(gst_sf), np.asarray(gst_sr))
                assert int(tr_sf) == int(tr_sr)

        # 3. pallas_bitonic_sort_decode_large_keys(..., pad_out_len=131072) 0-ULP parity.
        n_keys = 65536
        tot_tok = 65536
        t_chunk = 4096
        tok_bits = (tot_tok - 1).bit_length()
        tok_mask = (1 << tok_bits) - 1
        sent = 24 << tok_bits
        n_act = 40000
        keys_np = np.concatenate(
            [
                (rng.integers(0, 24, size=n_act, dtype=np.int32) << tok_bits)
                | rng.integers(0, tot_tok, size=n_act, dtype=np.int32),
                np.full(n_keys - n_act, sent, dtype=np.int32),
            ]
        )
        rng.shuffle(keys_np)
        got_pad = np.asarray(
            pallas_bitonic_sort_decode_large_keys(
                jnp.asarray(keys_np),
                jnp.int32(3),
                num_tokens=tot_tok,
                chunk_size=t_chunk,
                ep_size=16,
                num_local_experts=24,
                rotate_rs=True,
                pad_out_len=131072,
                interpret=eager_interp,
            )
        )
        assert got_pad.shape == (131072,)
        sk = np.sort(keys_np)
        raw_t = sk & tok_mask
        orig_c = (raw_t // t_chunk + 3 + 1) % 16
        exp_64k = np.where(sk < sent, orig_c * t_chunk + (raw_t % t_chunk), 0).astype(
            np.int32
        )
        np.testing.assert_array_equal(got_pad[:n_keys], exp_64k)
        assert np.all(got_pad[n_keys:] == 0)

    # 4. TPU7x AOT compile for 2-half (c128k R=8/R=12 & 128K single-seq) + u8m + fused_qbsf!
    try:
        topo_8c = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x2")
        topo_4c = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
    except Exception as exc:
        pytest.skip(f"tpu7x AOT topology unavailable: {exc}")

    sd = jax.ShapeDtypeStruct
    try:
        with _tpu7x_cpu_context(interpret=False):
            for topo, ep_sz, t_loc, n_base, n_rep, tok_str, exp_tag in (
                (topo_8c, 16, 4096, 16, 8, 0, "pallas_fused_qb_sf_tg65536_ep16_el24_o32r512"),
                (topo_8c, 16, 3072, 16, 8, 8192, "pallas_fused_qb_sf_tg49152_ep16_el24_o32r256"),
                (topo_8c, 16, 4096, 16, 12, 0, "pallas_fused_qb_sf_tg65536_ep16_el28_o32r512"),
                (topo_8c, 16, 8192, 16, 8, 0, "pallas_fused_qb_sf_tg131072_ep16_el24_o32r1024"),
                (topo_4c, 8, 8192, 32, 6, 0, "pallas_fused_qb_sf_tg65536_ep8_el38_o32r256"),
            ):
                shd0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
                n_loc = n_base + n_rep
                comp = (
                    jax.jit(
                        lambda ug, ul, go, me, vt, _ep=ep_sz, _el=n_loc, _nb=n_base, _ts=tok_str, _tl=t_loc: pallas_fused_qblock_sortfree_route(
                            ug,
                            ul,
                            go,
                            me,
                            vt,
                            ep_size=_ep,
                            num_local_experts=_el,
                            num_base_local=_nb,
                            tok_stride=_ts,
                            tok_chunk=(_tl if _ts > 0 else 0),
                            tok_off=(2048 if _ts > 0 else 0),
                        )
                    )
                    .trace(
                        sd((ep_sz * t_loc, 8), jnp.uint8, sharding=shd0),
                        sd((t_loc, 8), jnp.uint8, sharding=shd0),
                        sd((), jnp.int32, sharding=shd0),
                        sd((), jnp.int32, sharding=shd0),
                        sd((1,), jnp.int32, sharding=shd0),
                    )
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                hlo = comp.as_text()
                assert exp_tag in hlo, f"missing {exp_tag}"
                assert "stablehlo.scatter" not in hlo
                del comp
                jax.clear_caches()
                py_gc.collect()

            shd0 = jax.sharding.SingleDeviceSharding(topo_8c.devices[0])
            for tg, exp_qb in (
                (65536, "pallas_qblock_eplb_remap_tg65536_ep16_el24_nb64_q128_u8m"),
                (131072, "pallas_qblock_eplb_remap_tg131072_ep16_el24_nb256_q128_u8m"),
            ):
                comp_qb = (
                    jax.jit(
                        lambda ug, me: pallas_qblock_remap_virtual_ids(
                            ug,
                            me,
                            ep_size=16,
                            num_local_experts=24,
                            num_base_local=16,
                        )
                    )
                    .trace(
                        sd((tg, 8), jnp.uint8, sharding=shd0),
                        sd((), jnp.int32, sharding=shd0),
                    )
                    .lower(lowering_platforms=("tpu",))
                    .compile()
                )
                assert exp_qb in comp_qb.as_text(), f"missing {exp_qb}"
                del comp_qb
                jax.clear_caches()
                py_gc.collect()
    finally:
        jax.clear_caches()
        py_gc.collect()
