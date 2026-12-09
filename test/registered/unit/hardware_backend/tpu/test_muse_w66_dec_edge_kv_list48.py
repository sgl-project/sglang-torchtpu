"""Unit tests for dec-edge-w18 Step (c) Tensor[] list KV writer (46 SWA layers in one launch)."""

import os

import numpy as np
import pytest


def _flush_entries(torch, n_layers: int, kvl, pg, cq, ckv, dist):
    """Build ``n_layers`` 5D pending Step (c) writes that share one SWA metadata group."""
    return [
        (
            torch.zeros((8, 128, 1, 4, 128), dtype=torch.float8_e4m3fn),
            kvl, pg, cq, ckv, dist, None,
            torch.zeros((32, 1, 4, 128), dtype=torch.float8_e4m3fn),
            False, True, (False, False, -1, False, True), 100 + i,
        )
        for i in range(n_layers)
    ]


def test_w66_step_c_kv_list48_flush_routing_schema_and_compile():
    """Verify LIST48 flush routing ([46] vs [29, 17]), Tensor[] schema, FakeTensor and Dynamo trace."""
    from unittest import mock

    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops

    assert bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KV_LIST48.get()) is False

    kvl = torch.zeros((32,), dtype=torch.int32)
    pg = torch.zeros((64,), dtype=torch.int32)
    cq = torch.arange(33, dtype=torch.int32)
    ckv = torch.arange(33, dtype=torch.int32) * 1024
    dist = torch.tensor([32, 32, 32], dtype=torch.int32)

    def _route(n_layers: int, list_on: bool) -> list[tuple[str, int]]:
        calls: list[tuple[str, int]] = []

        def _m5d(k, **_kw):
            def _call(*a):
                assert len(a) == 2 * k + 5
                calls.append(("m5d", k))

            return _call

        def _m5d_list(k, **kw):
            assert kw == {"kv_pack_dense2": False, "kv_pack_bd4": True}

            def _call(kv_list, *a):
                assert isinstance(kv_list, list) and len(kv_list) == k
                assert len(a) == k + 5
                calls.append(("list", k))

            return _call

        pending = _flush_entries(torch, n_layers, kvl, pg, cq, ckv, dist)
        with (
            mock.patch.object(
                tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KV_LIST48, "get", return_value=list_on
            ),
            mock.patch.object(b1_moe_ops, "get_step_c_kv_write_multi_5d_op", side_effect=_m5d),
            mock.patch.object(
                b1_moe_ops, "get_step_c_kv_write_multi_5d_list_op", side_effect=_m5d_list
            ),
            mock.patch.object(
                b1_moe_ops,
                "get_step_c_kv_write_op",
                side_effect=lambda **_kw: lambda *_a: calls.append(("one", 1)),
            ),
        ):
            b1_moe_ops.flush_pending_step_c_kv_writes(pending)
        return calls

    # Default off keeps byte-identical w72 routing.
    assert _route(46, False) == [("m5d", 29), ("m5d", 17)]
    assert _route(45, False) == [("m5d", 29), ("m5d", 16)]
    # LIST48 on: 30..48-layer runs go out in one Tensor[] launch; <= 29 unchanged.
    assert _route(46, True) == [("list", 46)]
    assert _route(45, True) == [("list", 45)]
    assert _route(30, True) == [("list", 30)]
    assert _route(29, True) == [("m5d", 29)]
    assert _route(27, True) == [("m5d", 16), ("m5d", 11)]
    assert _route(49, True) == [("list", 48), ("one", 1)]
    assert _route(62, True) == [("list", 48), ("m5d", 14)]

    # Per-run kv / cache tensors are passed by identity and in order.
    pending = _flush_entries(torch, 46, kvl, pg, cq, ckv, dist)
    seen: list = []
    with (
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KV_LIST48, "get", return_value=True),
        mock.patch.object(
            b1_moe_ops,
            "get_step_c_kv_write_multi_5d_list_op",
            side_effect=lambda k, **_kw: lambda kv_list, *a: seen.append((kv_list, a)),
        ),
    ):
        b1_moe_ops.flush_pending_step_c_kv_writes(pending)
    assert len(seen) == 1
    kv_list, rest = seen[0]
    assert all(x is p[7] for x, p in zip(kv_list, pending))
    assert all(x is p[0] for x, p in zip(rest[:46], pending))
    assert rest[46:] == (kvl, pg, cq, ckv, dist)

    # Schema: 1 Tensor[] + n mutated caches + 5 metadata (n + 6 <= 64 PyTorch args).
    with pytest.raises(ValueError, match="30 <= num_layers <= 48"):
        b1_moe_ops.get_step_c_kv_write_multi_5d_list_op(29)
    with pytest.raises(ValueError, match="30 <= num_layers <= 48"):
        b1_moe_ops.get_step_c_kv_write_multi_5d_list_op(49)

    fake_calls: list[tuple] = []
    with (
        mock.patch.dict(b1_moe_ops._STEP_C_KV_WRITE_MULTI_5D_LIST_OPS, {}, clear=True),
        mock.patch(
            "torch_tpu._internal.pallas.custom_jax_kernel",
            side_effect=lambda fn, **kw: (
                fake_calls.append(
                    (
                        kw["donate_argnums"],
                        kw["input_output_aliases"],
                        list(fn.__signature__.parameters)[0],
                    )
                )
                or fn
            ),
        ),
    ):
        op46 = b1_moe_ops.get_step_c_kv_write_multi_5d_list_op(46, kv_pack_bd4=True)
        op48 = b1_moe_ops.get_step_c_kv_write_multi_5d_list_op(48, kv_pack_dense2=True)
        assert b1_moe_ops.get_step_c_kv_write_multi_5d_list_op(46, kv_pack_bd4=True) is op46
        assert fake_calls[0] == (
            tuple(range(1, 47)),
            {1 + i: i for i in range(46)},
            "kv_new_layers",
        )
        assert len(fake_calls) == 2

        schema46 = op46._opoverload._schema
        assert "write_kv_multi_5d_list_l46_bd4" in str(schema46.name)
        assert len(schema46.arguments) == 52  # Tensor[] + 46 caches + 5 meta
        assert str(schema46.arguments[0].type) == "List[Tensor]"
        assert [a.alias_info.is_write if a.alias_info else False for a in schema46.arguments] == (
            [False] + [True] * 46 + [False] * 5
        )
        assert len(op48._opoverload._schema.arguments) == 54

        with FakeTensorMode():
            kvs = [torch.empty((16, 1, 4, 128), dtype=torch.float8_e4m3fn) for _ in range(46)]
            cs = [torch.empty((20, 128, 1, 4, 128), dtype=torch.float8_e4m3fn) for _ in range(46)]
            meta = (
                torch.empty((16,), dtype=torch.int32),
                torch.empty((32,), dtype=torch.int32),
                torch.empty((17,), dtype=torch.int32),
                torch.empty((17,), dtype=torch.int32),
                torch.empty((3,), dtype=torch.int32),
            )
            assert op46(kvs, *cs, *meta) is None

    # Dynamo fullgraph traces LIST48 flush (real env read, Tensor[] list arg) with 0 graph breaks.
    traced: list[int] = []

    def _stub_list46(kv_list, *_a):
        traced.append(len(kv_list))

    def _compiled_flush(kv_stack, cache_stack, kvl_, pg_, cq_, ckv_, ds_):
        p = [
            (
                cache_stack[i], kvl_, pg_, cq_, ckv_, ds_, None, kv_stack[i],
                False, True, (False, False, -1, False, True), 7 + i,
            )
            for i in range(46)
        ]
        b1_moe_ops.flush_pending_step_c_kv_writes(p)
        return kv_stack[0]

    with (
        mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_DECODE_STEP_C_KV_LIST48": "1"}),
        mock.patch.dict(
            b1_moe_ops._STEP_C_KV_WRITE_MULTI_5D_LIST_OPS, {(46, False, True): _stub_list46}
        ),
    ):
        assert bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KV_LIST48.get()) is True
        fn_c = torch.compile(_compiled_flush, backend="eager", fullgraph=True)
        out_c = fn_c(
            torch.zeros((46, 32, 1, 4, 128), dtype=torch.float8_e4m3fn),
            torch.zeros((46, 8, 128, 1, 4, 128), dtype=torch.float8_e4m3fn),
            kvl, pg, cq, ckv, dist,
        )
    assert out_c.shape == (32, 1, 4, 128)
    assert traced == [46]


@pytest.mark.parametrize("fmt", ["dense2", "bd4"])
def test_w66_write_decode_kv_multi_layer_46_on_wait_parity_and_aot(fmt: str):
    """Verify 46-layer single-call 5D KV write is bit-exact vs per-layer writes and lowers to 1 kernel."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        write_decode_kv_merged_jax,
        write_decode_kv_multi_layer_jax,
    )

    bd4 = fmt == "bd4"
    dense2 = fmt == "dense2"
    pack_factor = 4 if bd4 else 2
    phys_rows = 512 // pack_factor
    B, n_layers, pps = 16, 46, 2
    nb = B * pps + 4
    n_live = 13
    rng = np.random.default_rng(20266600 + len(fmt))

    kvl_np = np.array(
        [10, 11, 12, 13, 512, 513, 514, 515, 256, 257, 300, 1, 2, 0, 0, 0], dtype=np.int32
    )
    pg_mat = rng.permutation(nb)[: B * pps].reshape(B, pps).astype(np.int32)
    cols_valid = 64 if bd4 else 128
    caches = []
    kv_new = []
    for _ in range(n_layers):
        c_u8 = np.full((nb, phys_rows, 1, 4, 128), 0x7F, dtype=np.uint8)
        for b_i in range(n_live):
            tok = int(kvl_np[b_i]) - 1
            pg = int(pg_mat[b_i, tok // 512])
            pr = (tok % 512) // pack_factor
            for s_prev in range(tok & (pack_factor - 1)):
                c_pair = (0 if s_prev < 2 else 2) if bd4 else (0 if s_prev == 0 else 2)
                l0, l1 = ((0, 64) if (s_prev & 1) == 0 else (64, 128)) if bd4 else (0, 128)
                c_u8[pg, pr, 0, c_pair : c_pair + 2, l0:l1] = rng.integers(
                    0x30, 0x3D, size=(2, l1 - l0), dtype=np.uint8
                )
        caches.append(jax.lax.bitcast_convert_type(jnp.asarray(c_u8, jnp.uint8), jnp.float8_e4m3fn))
        kv_u8 = np.full((B, 1, 4, 128), 0x7F, dtype=np.uint8)
        kv_u8[:n_live, 0, :2, :cols_valid] = rng.integers(
            0x30, 0x3D, size=(n_live, 2, cols_valid), dtype=np.uint8
        )
        kv_new.append(jax.lax.bitcast_convert_type(jnp.asarray(kv_u8, jnp.uint8), jnp.float8_e4m3fn))
    kv_tuple, caches_t = tuple(kv_new), tuple(caches)

    kvl_j = jnp.asarray(kvl_np, jnp.int32)
    pg_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
    cq = jnp.asarray(
        np.concatenate([np.arange(n_live + 1), np.full((B - n_live,), n_live)], dtype=np.int32)
    )
    ckv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
    dist = jnp.asarray([n_live, n_live, n_live], jnp.int32)

    ip_on_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )
    got = write_decode_kv_multi_layer_jax(
        kv_tuple, caches_t, kvl_j, pg_j, cq, ckv, dist,
        kv_pack_dense2=dense2, kv_pack_bd4=bd4, interpret=ip_on_wait,
    )
    assert isinstance(got, tuple) and len(got) == n_layers
    for li in range(n_layers):
        ref_li = write_decode_kv_merged_jax(
            kv_tuple[li], caches_t[li], kvl_j, pg_j, cq, ckv, dist,
            kv_pack_dense2=dense2, kv_pack_bd4=bd4, interpret=True,
        )
        assert np.array_equal(
            np.asarray(ref_li).view(np.uint8), np.asarray(got[li]).view(np.uint8)
        ), f"46-layer single-call mismatch at layer {li} (fmt={fmt})"

    # TPU7x AOT: 46 layers at B=256 / B=384 lower to exactly 1 StepC multi-write pallas_call
    # (pre-w18 chunked > 32 into 32 + 14) with every cache output may-aliased and 0 kv copies.
    topo = "tpu7x:2x2x2" if bd4 else "tpu7x:2x2x1"
    tpu_devs = topologies.get_topology_desc(topo, platform="tpu").devices
    mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    for t_aot in (256, 384):
        nb_aot = t_aot * pps + 4
        abs_args = (
            tuple(s((t_aot, 1, 4, 128), jnp.float8_e4m3fn) for _ in range(n_layers)),
            tuple(s((nb_aot, phys_rows, 1, 4, 128), jnp.float8_e4m3fn) for _ in range(n_layers)),
            s((t_aot,), jnp.int32),
            s((t_aot * pps,), jnp.int32),
            s((t_aot + 1,), jnp.int32),
            s((t_aot + 1,), jnp.int32),
            s((3,), jnp.int32),
        )
        with mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7):
            compiled = jax.jit(
                jax.shard_map(
                    lambda kvs, cs, kl, p, q, ck, d: write_decode_kv_multi_layer_jax(
                        kvs, cs, kl, p, q, ck, d,
                        kv_pack_dense2=dense2, kv_pack_bd4=bd4, assume_decode_q1=True,
                    ),
                    mesh=mesh,
                    in_specs=(
                        tuple(P() for _ in range(n_layers)),
                        tuple(P() for _ in range(n_layers)),
                        P(), P(), P(), P(), P(),
                    ),
                    out_specs=tuple(P() for _ in range(n_layers)),
                    check_vma=False,
                ),
                donate_argnums=(1,),
            ).lower(*abs_args).compile()
        hlo = compiled.as_text()
        for out_i in range(n_layers):
            assert f"{{{out_i}}}: ({n_layers + out_i}, {{}}, may-alias)" in hlo
        kernel_calls = [
            ln for ln in hlo.splitlines() if "custom-call(" in ln and "StepC_write_kv_multi" in ln
        ]
        assert len(kernel_calls) == 1, f"B={t_aot} {fmt}: {len(kernel_calls)} StepC multi kernels"
        bad_ops = [
            ln
            for ln in hlo.splitlines()
            if any(
                op in ln.split("backend_config=")[0]
                for op in ("= dynamic-update-slice(", "= concatenate(", "= copy(")
            )
            and (
                f"f8e4m3fn[{n_layers},{t_aot},1,4,128]" in ln
                or f"f8e4m3fn[{t_aot},1,4,128]" in ln
            )
        ]
        assert not bad_ops, f"Unexpected stack/DUS/copy HLO ops: {bad_ops}"


@pytest.mark.parametrize("fmt", ["dense2", "bd4"])
def test_w66_b384_packed_kv_write_fast_path_parity(fmt: str):
    """Verify B=384 packed KV writes use the fast kernel (no per-layer fallback) and match the RPA reference."""
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import write_kv_only_rpa_v3
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        _packed_kv_write_fallback_eligible,
        write_decode_kv_merged_jax,
        write_decode_kv_multi_layer_jax,
    )

    bd4 = fmt == "bd4"
    dense2 = fmt == "dense2"
    tail, f8 = (1, 4, 128), jnp.float8_e4m3fn
    # Packed fast path covers B<=512 for BD4 and B<=384 for D2; 512B stays capped at <=256.
    max_b = 512 if bd4 else 384
    assert not _packed_kv_write_fallback_eligible(max_b, max_b, tail, f8, kv_pack_dense2=dense2, kv_pack_bd4=bd4)
    assert _packed_kv_write_fallback_eligible(max_b + 8, max_b + 8, tail, f8, kv_pack_dense2=dense2, kv_pack_bd4=bd4)
    assert _packed_kv_write_fallback_eligible(384, 384, tail, f8, kv_pack_dense2=False, kv_pack_bd4=False)
    assert not _packed_kv_write_fallback_eligible(256, 256, tail, f8, kv_pack_dense2=False, kv_pack_bd4=False)

    pack_factor = 4 if bd4 else 2
    phys_rows = 512 // pack_factor
    B, n_layers, pps = 384, 3, 2
    nb = B * pps + 4
    n_live = B - 5
    rng = np.random.default_rng(20266638 + len(fmt))
    pattern = np.array([10, 11, 12, 13, 512, 513, 514, 515, 256, 257, 300, 1, 2], dtype=np.int32)
    kvl_np = np.zeros((B,), dtype=np.int32)
    kvl_np[:n_live] = pattern[np.arange(n_live) % len(pattern)]
    pg_mat = rng.permutation(nb)[: B * pps].reshape(B, pps).astype(np.int32)
    cols_valid = 64 if bd4 else 128

    caches, kv_new = [], []
    for _ in range(n_layers):
        c_u8 = np.full((nb, phys_rows, 1, 4, 128), 0x7F, dtype=np.uint8)
        for b_i in range(n_live):
            tok = int(kvl_np[b_i]) - 1
            pg = int(pg_mat[b_i, tok // 512])
            pr = (tok % 512) // pack_factor
            for s_prev in range(tok & (pack_factor - 1)):
                c_pair = (0 if s_prev < 2 else 2) if bd4 else (0 if s_prev == 0 else 2)
                l0, l1 = ((0, 64) if (s_prev & 1) == 0 else (64, 128)) if bd4 else (0, 128)
                c_u8[pg, pr, 0, c_pair : c_pair + 2, l0:l1] = rng.integers(
                    0x30, 0x3D, size=(2, l1 - l0), dtype=np.uint8
                )
        caches.append(jax.lax.bitcast_convert_type(jnp.asarray(c_u8, jnp.uint8), f8))
        kv_u8 = np.full((B, 1, 4, 128), 0x7F, dtype=np.uint8)
        kv_u8[:n_live, 0, :2, :cols_valid] = rng.integers(
            0x30, 0x3D, size=(n_live, 2, cols_valid), dtype=np.uint8
        )
        kv_new.append(jax.lax.bitcast_convert_type(jnp.asarray(kv_u8, jnp.uint8), f8))

    kvl_j = jnp.asarray(kvl_np, jnp.int32)
    pg_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
    cq = jnp.asarray(
        np.concatenate([np.arange(n_live + 1), np.full((B - n_live,), n_live)], dtype=np.int32)
    )
    ckv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
    dist = jnp.asarray([n_live, n_live, n_live], jnp.int32)
    ip_on_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
    )

    refs = [
        write_kv_only_rpa_v3(
            kv_new[li], caches[li], kvl_j, pg_j, cq, ckv, dist,
            interpret=True, kv_pack_dense2=dense2, kv_pack_bd4=bd4,
        )
        for li in range(n_layers)
    ]
    got_multi = write_decode_kv_multi_layer_jax(
        tuple(kv_new), tuple(caches), kvl_j, pg_j, cq, ckv, dist,
        kv_pack_dense2=dense2, kv_pack_bd4=bd4, assume_decode_q1=True, interpret=ip_on_wait,
    )
    got_one = write_decode_kv_merged_jax(
        kv_new[0], caches[0], kvl_j, pg_j, cq, ckv, dist,
        kv_pack_dense2=dense2, kv_pack_bd4=bd4, interpret=ip_on_wait,
    )
    for li in range(n_layers):
        assert np.array_equal(
            np.asarray(refs[li]).view(np.uint8), np.asarray(got_multi[li]).view(np.uint8)
        ), f"B=384 multi-layer mismatch at layer {li} (fmt={fmt})"
    assert np.array_equal(np.asarray(refs[0]).view(np.uint8), np.asarray(got_one).view(np.uint8))


def test_dec_edge_w26_unified_6d_stack_parity_and_aot():
    """Verify write_decode_kv_unified_6d_stack_jax bit-exact parity (interpret on_wait) and TPU7x AOT."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import ml_dtypes
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        write_decode_kv_multi_layer_jax,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import (
        write_decode_kv_unified_6d_stack_jax,
    )

    ip_on_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
    )
    f8 = ml_dtypes.float8_e4m3fn

    def _run_case(
        *,
        fmt: str,
        B: int,
        n_live: int,
        n_stack: int,
        n_swa: int,
        n_ful: int,
        n_extra: int,
        cq_np: np.ndarray | None = None,
        assume_q1: bool = True,
        seed: int = 2600,
    ):
        rng = np.random.default_rng(seed)
        bd4 = fmt == "bd4"
        dense2 = fmt == "dense2"
        pack_factor = 4 if bd4 else (2 if dense2 else 1)
        phys_rows = 128 if bd4 else (256 if dense2 else 512)
        nb = max(16, B + 4)
        pps = 1
        jax_dt = jnp.bfloat16 if fmt == "unpacked" else f8

        pattern = np.array([10, 11, 12, 13, 512, 513, 514, 515, 256, 257, 300, 1, 2], dtype=np.int32)
        kvl_np = np.zeros((B,), dtype=np.int32)
        kvl_np[:n_live] = pattern[np.arange(n_live) % len(pattern)]
        pg_swa_np = rng.permutation(nb)[:B].astype(np.int32)
        pg_ful_np = rng.permutation(nb)[:B].astype(np.int32)

        def _make_pool(n_l: int):
            if fmt == "unpacked":
                arr = (rng.standard_normal((nb, n_l, phys_rows, 1, 4, 128)) * 0.1).astype(np.float32)
                return jnp.asarray(arr, dtype=jnp.bfloat16)
            u8 = np.full((nb, n_l, phys_rows, 1, 4, 128), 0x38, dtype=np.uint8)
            return jax.lax.bitcast_convert_type(jnp.asarray(u8, jnp.uint8), jax_dt)

        c_swa = _make_pool(n_swa)
        c_ful = _make_pool(n_ful)

        if fmt == "unpacked":
            ks_j = jnp.asarray((rng.standard_normal((n_stack, B, 1, 4, 128)) * 0.1).astype(np.float32), dtype=jnp.bfloat16)
            ext_j = tuple(
                jnp.asarray((rng.standard_normal((B, 1, 4, 128)) * 0.1).astype(np.float32), dtype=jnp.bfloat16)
                for _ in range(n_extra)
            )
        else:
            ks_u8 = rng.integers(0x20, 0x4E, size=(n_stack, B, 1, 4, 128), dtype=np.uint8)
            ks_j = jax.lax.bitcast_convert_type(jnp.asarray(ks_u8), jax_dt)
            ext_j = tuple(
                jax.lax.bitcast_convert_type(
                    jnp.asarray(rng.integers(0x20, 0x4E, size=(B, 1, 4, 128), dtype=np.uint8)),
                    jax_dt,
                )
                for _ in range(n_extra)
            )

        # Interleave SWA + FULL src rows covering stack + extras.
        total_w = n_swa + n_ful
        assert n_stack + n_extra == total_w
        src_list = ([n_stack] if n_extra >= 1 else []) + list(range(n_stack)) + (
            [n_stack + 1] if n_extra >= 2 else []
        )
        # Reorder so SWA gets non-stack[0] + first n_swa-? stack slots, FULL gets remaining.
        swa_src = src_list[:n_swa]
        ful_src = src_list[n_swa:]
        src_rows = jnp.asarray(swa_src + ful_src, dtype=jnp.int32)
        layer_ids = jnp.asarray(list(range(n_swa)) + list(range(n_ful)), dtype=jnp.int32)

        kvl_j = jnp.asarray(kvl_np, jnp.int32)
        pg_s_j = jnp.asarray(pg_swa_np, jnp.int32)
        pg_f_j = jnp.asarray(pg_ful_np, jnp.int32)
        if cq_np is None:
            cq_np = np.concatenate([np.arange(n_live + 1), np.full((B - n_live,), n_live)], dtype=np.int32)
        cq_j = jnp.asarray(cq_np, jnp.int32)
        ckv_j = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
        dist_j = jnp.asarray([n_live, n_live, n_live], jnp.int32)

        all_kv = tuple(ks_j[i] for i in range(n_stack)) + ext_j
        ref_swa = write_decode_kv_multi_layer_jax(
            tuple(all_kv[idx] for idx in swa_src),
            c_swa, kvl_j, pg_s_j, cq_j, ckv_j, dist_j,
            layer_ids=jnp.arange(n_swa, dtype=jnp.int32),
            kv_pack_dense2=dense2, kv_pack_bd4=bd4,
            assume_decode_q1=assume_q1, interpret=ip_on_wait,
        )
        ref_ful = write_decode_kv_multi_layer_jax(
            tuple(all_kv[idx] for idx in ful_src),
            c_ful, kvl_j, pg_f_j, cq_j, ckv_j, dist_j,
            layer_ids=jnp.arange(n_ful, dtype=jnp.int32),
            kv_pack_dense2=dense2, kv_pack_bd4=bd4,
            assume_decode_q1=assume_q1, interpret=ip_on_wait,
        )
        got_swa, got_ful = write_decode_kv_unified_6d_stack_jax(
            ks_j, ext_j, c_swa, c_ful, kvl_j, pg_s_j, pg_f_j, cq_j, ckv_j, dist_j,
            src_rows, layer_ids, n_swa=n_swa, n_ful=n_ful,
            kv_pack_dense2=dense2, kv_pack_bd4=bd4,
            assume_decode_q1=assume_q1, interpret=ip_on_wait,
        )
        view_dt = np.uint16 if fmt == "unpacked" else np.uint8
        assert np.array_equal(np.asarray(ref_swa).view(view_dt), np.asarray(got_swa).view(view_dt)), fmt
        assert np.array_equal(np.asarray(ref_ful).view(view_dt), np.asarray(got_ful).view(view_dt)), fmt

    # 1. BD4 partial tail (n_live=19 -> rem8 + n_tail=3) + n_extra=2
    _run_case(fmt="bd4", B=32, n_live=19, n_stack=10, n_swa=8, n_ful=4, n_extra=2, seed=2601)
    # 2. D2 full wave + n_extra=1
    _run_case(fmt="dense2", B=64, n_live=64, n_stack=11, n_swa=8, n_ful=4, n_extra=1, seed=2602)
    # 3. Unpacked bf16 + n_extra=0
    _run_case(fmt="unpacked", B=16, n_live=11, n_stack=8, n_swa=5, n_ful=3, n_extra=0, seed=2603)
    # 4. Zero active seqs (n_live=0) guard
    _run_case(fmt="bd4", B=16, n_live=0, n_stack=6, n_swa=4, n_ful=2, n_extra=0, seed=2604)
    # 5. Non-iota cu_q_lens with q_len=0 gap (_wave_scalar + t~0 RMW prestart parity)
    cq_gap = np.array([0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8, 8, 8], dtype=np.int32)
    _run_case(fmt="bd4", B=16, n_live=10, n_stack=8, n_swa=6, n_ful=4, n_extra=2, cq_np=cq_gap, seed=2605)
    # 6. Multi-q (q_len=2) fallback with assume_decode_q1=False
    cq_mq = np.array([0, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 11, 11, 11, 11, 11, 11], dtype=np.int32)
    _run_case(
        fmt="bd4", B=16, n_live=10, n_stack=6, n_swa=5, n_ful=3, n_extra=2,
        cq_np=cq_mq, assume_q1=False, seed=2606,
    )

    # 6b. Large LC page-table SMEM pre-gather (pg_pre_gathered=True) interpret parity + AOT
    #     Use pps=4100 at B=32 (32*4100*2*4 = 1.05 MiB > 400 KiB cliff) for interpret on_wait parity!
    rng_lc = np.random.default_rng(2607)
    B_lc, pps_lc, n_live_lc = 32, 4100, 19
    nb_lc = 32
    kvl_lc = np.zeros((B_lc,), dtype=np.int32)
    kvl_lc[:n_live_lc] = np.array([10, 513, 1026, 1539, 2048, 17, 300, 515], dtype=np.int32)[
        np.arange(n_live_lc) % 8
    ]
    pg_lc_s = rng_lc.integers(0, nb_lc, size=(B_lc * pps_lc,), dtype=np.int32)
    pg_lc_f = rng_lc.integers(0, nb_lc, size=(B_lc * pps_lc,), dtype=np.int32)
    ks_lc = jax.lax.bitcast_convert_type(
        jnp.asarray(rng_lc.integers(0x20, 0x4E, size=(10, B_lc, 1, 4, 128), dtype=np.uint8)), f8
    )
    e0_lc = jax.lax.bitcast_convert_type(
        jnp.asarray(rng_lc.integers(0x20, 0x4E, size=(B_lc, 1, 4, 128), dtype=np.uint8)), f8
    )
    e1_lc = jax.lax.bitcast_convert_type(
        jnp.asarray(rng_lc.integers(0x20, 0x4E, size=(B_lc, 1, 4, 128), dtype=np.uint8)), f8
    )
    cs_lc = jax.lax.bitcast_convert_type(jnp.full((nb_lc, 8, 128, 1, 4, 128), 0x38, dtype=jnp.uint8), f8)
    cf_lc = jax.lax.bitcast_convert_type(jnp.full((nb_lc, 4, 128, 1, 4, 128), 0x38, dtype=jnp.uint8), f8)
    cq_lc = jnp.asarray(np.concatenate([np.arange(n_live_lc + 1), np.full((B_lc - n_live_lc,), n_live_lc)], dtype=np.int32))
    ckv_lc = jnp.arange(B_lc + 1, dtype=jnp.int32) * (pps_lc * 512)
    dist_lc = jnp.asarray([n_live_lc, n_live_lc, n_live_lc], dtype=np.int32)
    all_lc = tuple(ks_lc[i] for i in range(10)) + (e0_lc, e1_lc)
    src_lc = [10, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 11]
    ref_lc_s = write_decode_kv_multi_layer_jax(
        tuple(all_lc[i] for i in src_lc[:8]), cs_lc, jnp.asarray(kvl_lc), jnp.asarray(pg_lc_s),
        cq_lc, ckv_lc, dist_lc, layer_ids=jnp.arange(8, dtype=np.int32),
        kv_pack_bd4=True, assume_decode_q1=True, interpret=ip_on_wait,
    )
    ref_lc_f = write_decode_kv_multi_layer_jax(
        tuple(all_lc[i] for i in src_lc[8:]), cf_lc, jnp.asarray(kvl_lc), jnp.asarray(pg_lc_f),
        cq_lc, ckv_lc, dist_lc, layer_ids=jnp.arange(4, dtype=np.int32),
        kv_pack_bd4=True, assume_decode_q1=True, interpret=ip_on_wait,
    )
    got_lc_s, got_lc_f = write_decode_kv_unified_6d_stack_jax(
        ks_lc, (e0_lc, e1_lc), cs_lc, cf_lc, jnp.asarray(kvl_lc), jnp.asarray(pg_lc_s),
        jnp.asarray(pg_lc_f), cq_lc, ckv_lc, dist_lc, jnp.asarray(src_lc, dtype=np.int32),
        jnp.asarray(list(range(8)) + list(range(4)), dtype=np.int32),
        n_swa=8, n_ful=4, kv_pack_bd4=True, assume_decode_q1=True, interpret=ip_on_wait,
    )
    assert np.array_equal(np.asarray(ref_lc_s).view(np.uint8), np.asarray(got_lc_s).view(np.uint8))
    assert np.array_equal(np.asarray(ref_lc_f).view(np.uint8), np.asarray(got_lc_f).view(np.uint8))

    # 6c. B=512 (391 live seqs > 384 fallback threshold) BD4 interpret on_wait parity.
    _run_case(fmt="bd4", B=512, n_live=391, n_stack=3, n_swa=2, n_ful=2, n_extra=1, seed=2608)

    # 7. TPU7x AOT compilation check for MuseSpark B=384 (1K/8K1K) + B=256/384/512 (256K LC pps=544!).
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    tpu_devs = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
    for B_aot, pps_aot, bd4_a, d2_a, phys_a in (
        (384, 1, True, False, 128),
        (384, 1, False, True, 256),
        (256, 544, True, False, 128),
        (384, 544, True, False, 128),
        (512, 544, True, False, 128),
    ):
        ks_s = jax.ShapeDtypeStruct((60, B_aot, 1, 4, 128), f8)
        e0_s = jax.ShapeDtypeStruct((B_aot, 1, 4, 128), f8)
        e1_s = jax.ShapeDtypeStruct((B_aot, 1, 4, 128), f8)
        cs_s = jax.ShapeDtypeStruct((64, 46, phys_a, 1, 4, 128), f8)
        cf_s = jax.ShapeDtypeStruct((64, 16, phys_a, 1, 4, 128), f8)
        kvl_s = jax.ShapeDtypeStruct((B_aot,), jnp.int32)
        pg_s = jax.ShapeDtypeStruct((B_aot * pps_aot,), jnp.int32)
        cq_s = jax.ShapeDtypeStruct((B_aot + 1,), jnp.int32)
        dist_s = jax.ShapeDtypeStruct((3,), jnp.int32)
        srows_s = jax.ShapeDtypeStruct((62,), jnp.int32)
        lids_s = jax.ShapeDtypeStruct((62,), jnp.int32)
        q1_a = B_aot > 384
        with mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7):
            compiled = jax.jit(
                jax.shard_map(
                    lambda ks, e0, e1, cs, cf, kl, ps, pf, cq, ck, dt, sr, li, _d2=d2_a, _b4=bd4_a, _q1=q1_a: write_decode_kv_unified_6d_stack_jax(
                        ks, (e0, e1), cs, cf, kl, ps, pf, cq, ck, dt, sr, li,
                        n_swa=46, n_ful=16, kv_pack_dense2=_d2, kv_pack_bd4=_b4, assume_decode_q1=_q1,
                    ),
                    mesh=mesh,
                    in_specs=(P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P()),
                    out_specs=(P(), P()),
                    check_vma=False,
                ),
                donate_argnums=(3, 4),
            ).lower(ks_s, e0_s, e1_s, cs_s, cf_s, kvl_s, pg_s, pg_s, cq_s, cq_s, dist_s, srows_s, lids_s).compile()
        hlo_text = compiled.as_text()
        assert "StepC_write_kv_unified_6d_stack_" in hlo_text
        assert "RPA_write_kv_only" not in hlo_text
        if pps_aot > 1:
            assert f"s32[{2 * B_aot * pps_aot}" not in hlo_text


def test_dec_edge_w26_ops_routing_prewarm_and_fp_cache():
    """Verify unified 6D custom_op schema, FakeTensor, zero-slice Dynamo trace, and fp_stacks_by_b."""
    from types import SimpleNamespace
    from unittest import mock

    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops

    fake_calls: list[tuple] = []
    with (
        mock.patch.dict(b1_moe_ops._STEP_C_KV_WRITE_UNIFIED_6D_STACK_OPS, {}, clear=True),
        mock.patch(
            "torch_tpu._internal.pallas.custom_jax_kernel",
            side_effect=lambda fn, **kw: (
                fake_calls.append(
                    (kw["donate_argnums"], kw["input_output_aliases"], list(fn.__signature__.parameters))
                )
                or fn
            ),
        ),
    ):
        op_u = b1_moe_ops.get_step_c_kv_write_unified_6d_stack_op(46, 16, 2, kv_pack_bd4=True)
        assert b1_moe_ops.get_step_c_kv_write_unified_6d_stack_op(46, 16, 2, kv_pack_bd4=True) is op_u
        assert fake_calls[0][0] == (3, 4)
        assert fake_calls[0][1] == {3: 0, 4: 1}
        assert fake_calls[0][2] == [
            "kv_stack", "e0", "e1", "c_swa", "c_ful",
            "kv_lens", "pg_swa", "pg_ful", "cu_q_lens", "cu_kv_lens", "distribution",
            "src_rows", "layer_ids",
        ]
        schema = op_u._opoverload._schema
        assert [a.alias_info.is_write if a.alias_info else False for a in schema.arguments] == (
            [False, False, False, True, True] + [False] * 8
        )
        with FakeTensorMode():
            ks = torch.empty((60, 64, 1, 4, 128), dtype=torch.float8_e4m3fn)
            e0 = torch.empty((64, 1, 4, 128), dtype=torch.float8_e4m3fn)
            e1 = torch.empty((64, 1, 4, 128), dtype=torch.float8_e4m3fn)
            cs = torch.empty((16, 46, 128, 1, 4, 128), dtype=torch.float8_e4m3fn)
            cf = torch.empty((16, 16, 128, 1, 4, 128), dtype=torch.float8_e4m3fn)
            kvl = torch.empty((64,), dtype=torch.int32)
            pg = torch.empty((64,), dtype=torch.int32)
            cq = torch.empty((65,), dtype=torch.int32)
            dist = torch.empty((3,), dtype=torch.int32)
            sr = torch.empty((62,), dtype=torch.int32)
            li = torch.empty((62,), dtype=torch.int32)
            assert op_u(ks, e0, e1, cs, cf, kvl, pg, pg, cq, cq, dist, sr, li) is None

    # Prewarm + torch.compile unified routing emits 0 aten.select slices on kv_stack.
    seen_uni: list[tuple] = []
    c_swa = torch.zeros((8, 46, 128, 1, 4, 128), dtype=torch.float8_e4m3fn)
    c_ful = torch.zeros((8, 16, 128, 1, 4, 128), dtype=torch.float8_e4m3fn)
    kvl = torch.zeros((64,), dtype=torch.int32)
    pg_s = torch.zeros((64,), dtype=torch.int32)
    pg_f = torch.zeros((64,), dtype=torch.int32)
    cq = torch.arange(65, dtype=torch.int32)
    ckv = torch.arange(65, dtype=torch.int32) * 512
    dist = torch.tensor([64, 64, 64], dtype=torch.int32)
    lids_s = [torch.tensor(i, dtype=torch.int32) for i in range(46)]
    lids_f = [torch.tensor(i, dtype=torch.int32) for i in range(16)]
    swa_slots = [i for i in range(60) if (i % 4) != 2][:45]
    ful_slots = [i for i in range(60) if i not in swa_slots][:15]

    def _run_unified_flush(kv_st, e0_t, e1_t):
        # Sourceless intermediate TensorVariables (matching custom_op outputs in MuseSpark)
        kv_mid = kv_st.clone()
        e0_mid = e0_t.clone()
        e1_mid = e1_t.clone()
        pending = [
            (c_swa, kvl, pg_s, cq, ckv, dist, lids_s[0], e0_mid, False, True, (True, True, 0, False, True), 0)
        ]
        for out_i, st_i in enumerate(swa_slots, start=1):
            pending.append(
                (c_swa, kvl, pg_s, cq, ckv, dist, lids_s[out_i], kv_mid, False, True, (True, True, 0, False, True), out_i, None, st_i)
            )
        for out_i, st_i in enumerate(ful_slots):
            pending.append(
                (c_ful, kvl, pg_f, cq, ckv, dist, lids_f[out_i], kv_mid, False, True, (True, False, -1, False, True), out_i, None, st_i)
            )
        pending.append(
            (c_ful, kvl, pg_f, cq, ckv, dist, lids_f[15], e1_mid, False, True, (True, False, -1, False, True), 61)
        )
        b1_moe_ops.flush_pending_step_c_kv_writes(pending)
        return kv_mid[0, 0, 0, 0, 0]

    with mock.patch.dict(
        b1_moe_ops._STEP_C_KV_WRITE_UNIFIED_6D_STACK_OPS,
        {(46, 16, 2, False, True): lambda *a: seen_uni.append(a)},
    ):
        kv_st = torch.zeros((60, 64, 1, 4, 128), dtype=torch.float8_e4m3fn)
        e0_t = torch.zeros((64, 1, 4, 128), dtype=torch.float8_e4m3fn)
        e1_t = torch.zeros((64, 1, 4, 128), dtype=torch.float8_e4m3fn)
        fn_c = torch.compile(_run_unified_flush, backend="eager", fullgraph=True)
        fn_c(kv_st, e0_t, e1_t)
    assert len(seen_uni) == 1
    assert seen_uni[0][0].shape == (60, 64, 1, 4, 128)
    assert seen_uni[0][1].shape == (64, 1, 4, 128) and seen_uni[0][2].shape == (64, 1, 4, 128)
    assert seen_uni[0][-2].shape == (62,) and seen_uni[0][-1].shape == (62,)

    # Unprewarmed key under torch.compile falls back cleanly to 6d_list without hitting _B1_MOE_LOCK.
    seen_fb: list[int] = []
    with (
        mock.patch.dict(b1_moe_ops._STEP_C_KV_WRITE_UNIFIED_6D_STACK_OPS, {}, clear=True),
        mock.patch.dict(
            b1_moe_ops._STEP_C_KV_WRITE_MULTI_6D_LIST_OPS,
            {(False, True): lambda kvs, *_a: seen_fb.append(len(kvs))},
        ),
    ):
        torch.compile(_run_unified_flush, backend="eager", fullgraph=True)(kv_st, e0_t, e1_t)
    assert seen_fb == [46, 16]

    # Shared-prefix full_decode_distribution (ndim=1, len>3) coalesces cleanly with SWA dist (3,).
    dist_ful_sh = torch.tensor([64, 64, 64, 8, 8, 8, 8], dtype=torch.int32)
    seen_sh_uni: list[tuple] = []

    def _run_shared_unified_flush(kv_st, e0_t, e1_t):
        kv_mid, e0_mid, e1_mid = kv_st.clone(), e0_t.clone(), e1_t.clone()
        pending = [
            (c_swa, kvl, pg_s, cq, ckv, dist, lids_s[0], e0_mid, False, True, (True, True, 0, False, True), 0)
        ]
        for out_i, st_i in enumerate(swa_slots, start=1):
            pending.append(
                (c_swa, kvl, pg_s, cq, ckv, dist, lids_s[out_i], kv_mid, False, True, (True, True, 0, False, True), out_i, None, st_i)
            )
        for out_i, st_i in enumerate(ful_slots):
            pending.append(
                (c_ful, kvl, pg_f, cq, ckv, dist_ful_sh, lids_f[out_i], kv_mid, False, True, (True, False, -1, False, True), out_i, None, st_i)
            )
        pending.append(
            (c_ful, kvl, pg_f, cq, ckv, dist_ful_sh, lids_f[15], e1_mid, False, True, (True, False, -1, False, True), 61)
        )
        b1_moe_ops.flush_pending_step_c_kv_writes(pending)
        return kv_mid[0, 0, 0, 0, 0]

    torch._dynamo.reset()
    with mock.patch.dict(
        b1_moe_ops._STEP_C_KV_WRITE_UNIFIED_6D_STACK_OPS,
        {(46, 16, 2, False, True): lambda *a: seen_sh_uni.append(a)},
    ):
        torch.compile(_run_shared_unified_flush, backend="eager", fullgraph=True)(kv_st, e0_t, e1_t)
    assert len(seen_sh_uni) == 1 and seen_sh_uni[0][-3] is dist

    # Distinct (3,) distribution tensors still reject unified coalescing and fall back safely.
    dist_other3 = torch.tensor([32, 32, 32], dtype=torch.int32)
    seen_mis_fb: list[int] = []
    pend_mis = [
        (c_swa, kvl, pg_s, cq, ckv, dist, lids_s[0], e0_t, False, True, (True, True, 0, False, True), 0),
        (c_ful, kvl, pg_f, cq, ckv, dist_other3, lids_f[0], kv_st, False, True, (True, False, -1, False, True), 1, None, 0),
    ]
    with (
        mock.patch.object(
            b1_moe_ops,
            "get_step_c_kv_write_unified_6d_stack_op",
            side_effect=AssertionError("should not coalesce distinct (3,) dists"),
        ),
        mock.patch.object(
            b1_moe_ops,
            "get_step_c_kv_write_op",
            return_value=lambda *_a: seen_mis_fb.append(1),
        ),
    ):
        b1_moe_ops.flush_pending_step_c_kv_writes(pend_mis)
    assert seen_mis_fb == [1, 1]

    # Pre-cached fp_stacks_by_b hits in _maybe_forward_step_c_kn and eliminates runtime stack.
    dummy_m = object.__new__(ms_mod.MuseSparkTextModel)
    dummy_m._capture_slots_by_layer = {}
    dummy_m.pp_group = SimpleNamespace(world_size=1)
    dummy_m.layers = [
        SimpleNamespace(
            mlp=SimpleNamespace(_free_params_for_batch=mock.MagicMock(side_effect=AssertionError("should use fp_stacks_by_b"))),
            self_attn=SimpleNamespace(),
            _resolve_step_c_rpa_context=lambda *_a, **_kw: {
                "sw": None, "kv_cache": c_ful, "kv_lens": kvl, "page_indices": pg_f,
                "cu_q_lens": cq, "cu_kv_lens": ckv, "distribution": dist,
                "kv_layer_idx": lids_f[0], "dense2": False, "bd4": True,
                "rpa_mode_str": "rpa_v3", "backend": SimpleNamespace(_swa_layer_groups=None),
                "md": SimpleNamespace(), "quest_k_summary_write": None,
            },
            _can_run_b1_moe_superkernel=lambda *_a, **_kw: True,
            _w8_bridge_qkv_epi=True,
        )
        for _ in range(5)
    ]
    for idx, lyr in enumerate(dummy_m.layers):
        lyr.self_attn.decode_attn_gate_fuse = True
        lyr.self_attn.rotary_emb = None
        lyr.self_attn.attn = SimpleNamespace(layer_id=idx)
    fp_cached = torch.tensor([[1.0, 2.0, 3.0, 4.0]] * 4, dtype=torch.float32)
    t_empty = torch.zeros((1,))
    dummy_m.__dict__.update(
        {
            "_w75_step_c_kn_ready": True,
            "_w75_step_c_kn_state": {
                "tp": 16, "start_layer": 0, "k_layers": 4, "rank": torch.zeros((1,), dtype=torch.int32),
                "layer_meta_i32": torch.zeros((4, 4), dtype=torch.int32),
                "expected_meta_rows": tuple((1, i + 1, i + 1, 0) for i in range(4)),
                "wo_stack": t_empty, "wo_tp2_stack": None, "w_pre_stack": t_empty, "w_rtr_stack": t_empty,
                "w1_stack": t_empty, "s1_stack": t_empty, "w2_stack": t_empty, "s2_stack": t_empty,
                "w_post_stack": t_empty, "w_qkv_stack": t_empty, "w_gate_stack": t_empty, "vecs_stack": t_empty,
                "rep_tail": (), "spec_slot_stack": None, "fp_stacks_by_b": {64: fp_cached},
                "bf16_router": True, "num_replicas": 0, "has_spec_slot": False, "replica_cost_mode": "tiles",
                "has_free_params": True, "has_rope_any": False, "swa_has_rope": False, "ful_has_rope": False,
                "sw_swa": None, "rm_swa": "rpa_v3", "rm_ful_opts": ("rpa_v3",), "scalar_cfg": (),
                "k_scale": 1.0, "v_scale": 1.0,
            },
        }
    )
    kv_ret = torch.zeros((4, 64, 1, 4, 128), dtype=torch.float8_e4m3fn)
    pool_stub = SimpleNamespace(kv_layer_flat=None, kv_layer_bundle=c_ful, start_layer=0)
    seen_fp_arg: list = []
    pend_out: list = []
    with (
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI, "get", return_value=True),
        mock.patch("sglang_tpu.models.muse_spark._can_use_bridge_qkv_epi", return_value=True),
        mock.patch("sglang_tpu.decode_qkv_epilogue_tpu._resolve_decode_attn_backend", return_value=SimpleNamespace(token_to_kv_pool=pool_stub)),
        mock.patch("sglang.srt.mem_cache.swa_memory_pool.TpuLayerMajorMHATokenToKVPool", type(pool_stub), create=True),
        mock.patch("sglang_tpu.kv_pool.TpuLayerMajorMHATokenToKVPool", type(pool_stub)),
        mock.patch.object(
            b1_moe_ops,
            "get_b1_moe_b2_rpad_kn_chip_sharded_op",
            return_value=lambda *args: (seen_fp_arg.append(args[-3]), (t_empty, t_empty, kv_ret))[1],
        ),
    ):
        fb_dec = SimpleNamespace(forward_mode=ms_mod.ForwardMode.DECODE, capture_hidden_mode=ms_mod.CaptureHiddenMode.NULL)
        res_kn = dummy_m._maybe_forward_step_c_kn(
            layer_idx=0, stream=t_empty, carried_gated=t_empty, forward_batch=fb_dec,
            cos_sin_step=None, n_tok=64, pending_step_c_kv_writes=pend_out,
        )
    assert res_kn is not None and res_kn[2] == 4
    assert seen_fp_arg == [fp_cached]
    assert len(pend_out) == 4 and all(e[7] is kv_ret and e[13] == i for i, e in enumerate(pend_out))


def test_dec_edge_w27_unified_fused_ksum_parity_and_aot():
    """Verify fused Quest k_summary inside write_decode_kv_unified_6d_stack_jax (interpret on_wait, AOT, ops routing)."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import ml_dtypes
    import torch
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P
    from torch._subclasses.fake_tensor import FakeTensorMode

    from sglang_tpu.muse_megakernel.decode import b1_moe_ops
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import write_decode_kv_multi_layer_jax
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import write_decode_kv_unified_6d_stack_jax
    from sglang_tpu.muse_megakernel.decode.quest_k_summary_kernel import (
        update_quest_k_summary_multi_layer_jax,
    )

    ip = pltpu.InterpretParams(dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan")
    f8 = ml_dtypes.float8_e4m3fn

    for bd4, n_sub, B, n_live, cq_gap in (
        (True, 4, 32, 19, False),
        (True, 8, 16, 10, True),
        (False, 4, 32, 32, False),
        (True, 1, 16, 13, False),
    ):
        d2 = not bd4
        pack = 4 if bd4 else 2
        phys = 128 if bd4 else 256
        psize = phys * pack
        sub_toks = psize // n_sub
        rng = np.random.default_rng(2700 + B + n_sub + (1 if bd4 else 0))
        n_swa, n_ful, n_stack = 6, 4, 8
        pps = 2
        n_blk = B * pps + 8
        kvl_np = np.zeros((B,), np.int32)
        pat = np.array([1, sub_toks + 1, psize + 1, sub_toks, psize, 17, 300, 513], np.int32)
        kvl_np[:n_live] = pat[np.arange(n_live) % len(pat)]
        pg_s = rng.permutation(n_blk)[: B * pps].astype(np.int32)
        pg_f = rng.permutation(n_blk)[: B * pps].astype(np.int32)
        cq_np = (
            np.array([0, 0, 1, 2, 2, 3, 4, 5, 6, 7, 8, 8, 8, 8, 8, 8, 8], np.int32)
            if cq_gap
            else np.concatenate([np.arange(n_live + 1), np.full((B - n_live,), n_live)], dtype=np.int32)
        )
        ckv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * psize)
        dist = jnp.asarray([n_live, n_live, n_live], dtype=jnp.int32)

        cs = jax.lax.bitcast_convert_type(jnp.full((n_blk * n_swa, 1, phys, 1, 4, 128), 0x38, np.uint8), f8)
        cf = jax.lax.bitcast_convert_type(jnp.full((n_blk * n_ful, 1, phys, 1, 4, 128), 0x38, np.uint8), f8)
        ks_arr = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x20, 0x4E, size=(n_stack, B, 1, 4, 128), dtype=np.uint8)), f8)
        e0 = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x20, 0x4E, size=(B, 1, 4, 128), dtype=np.uint8)), f8)
        e1 = jax.lax.bitcast_convert_type(jnp.asarray(rng.integers(0x20, 0x4E, size=(B, 1, 4, 128), dtype=np.uint8)), f8)
        ksum_np = rng.integers(0x20, 0x4E, size=(n_blk * n_ful, n_sub, 256), dtype=np.uint8)
        for s in range(n_live):
            if cq_np[s + 1] - cq_np[s] == 1 and kvl_np[s] > 0 and ((kvl_np[s] - 1) % sub_toks) == 0:
                pos = int(kvl_np[s]) - 1
                pg = int(pg_f[s * pps + pos // psize])
                si = (pos % psize) // sub_toks
                for fi in range(n_ful):
                    ksum_np[pg + fi * n_blk, si, :] = 0x7F
        ksum_0 = jax.lax.bitcast_convert_type(jnp.asarray(ksum_np), f8)
        s_lofs = jnp.arange(n_swa, dtype=jnp.int32) * n_blk
        f_lofs = jnp.arange(n_ful, dtype=jnp.int32) * n_blk
        src_list = [n_stack] + list(range(n_stack)) + [n_stack + 1]
        all_kv = tuple(ks_arr[i] for i in range(n_stack)) + (e0, e1)

        ref_s = write_decode_kv_multi_layer_jax(
            tuple(all_kv[i] for i in src_list[:n_swa]), cs, jnp.asarray(kvl_np), jnp.asarray(pg_s),
            jnp.asarray(cq_np), ckv, dist, layer_ids=s_lofs, kv_pack_dense2=d2, kv_pack_bd4=bd4,
            assume_decode_q1=True, interpret=ip,
        )
        ref_f = write_decode_kv_multi_layer_jax(
            tuple(all_kv[i] for i in src_list[n_swa:]), cf, jnp.asarray(kvl_np), jnp.asarray(pg_f),
            jnp.asarray(cq_np), ckv, dist, layer_ids=f_lofs, kv_pack_dense2=d2, kv_pack_bd4=bd4,
            assume_decode_q1=True, interpret=ip,
        )
        if cq_gap:
            ks_host = np.asarray(ksum_0).copy()
            for s in range(n_live):
                if cq_np[s + 1] - cq_np[s] != 1 or kvl_np[s] <= 0:
                    continue
                pos = int(kvl_np[s]) - 1
                pg = int(pg_f[s * pps + pos // psize])
                si = (pos % psize) // sub_toks
                fr = (pos % sub_toks) == 0
                for fi in range(n_ful):
                    k = np.asarray(all_kv[src_list[n_swa + fi]])[cq_np[s], 0, 0, :].astype(np.float32)
                    if bd4:
                        k[64:] = k[:64]
                    r = pg + fi * n_blk
                    row = (
                        np.concatenate([k, k])
                        if fr
                        else np.concatenate(
                            [np.maximum(ks_host[r, si, :128].astype(np.float32), k), np.minimum(ks_host[r, si, 128:].astype(np.float32), k)]
                        )
                    )
                    ks_host[r, si, :] = row.astype(f8)
            ref_ks = jax.lax.bitcast_convert_type(jnp.asarray(ks_host.view(np.uint8)), f8)
        else:
            ref_ks = update_quest_k_summary_multi_layer_jax(
                tuple(all_kv[i] for i in src_list[n_swa:]), (ksum_0,), jnp.asarray(kvl_np), jnp.asarray(pg_f),
                jnp.asarray(cq_np), ckv, dist, page_size=psize, kv_pack_bd4=bd4, interpret=ip, layer_page_offsets=f_lofs,
            )[0]

        got_s, got_f, got_ks = write_decode_kv_unified_6d_stack_jax(
            ks_arr, (e0, e1), cs, cf, jnp.asarray(kvl_np), jnp.asarray(pg_s), jnp.asarray(pg_f),
            jnp.asarray(cq_np), ckv, dist, jnp.asarray(src_list, np.int32),
            jnp.concatenate([s_lofs, f_lofs]),
            n_swa=n_swa, n_ful=n_ful, kv_pack_dense2=d2, kv_pack_bd4=bd4,
            assume_decode_q1=True, k_summary_root=ksum_0, interpret=ip,
        )
        assert np.array_equal(np.asarray(ref_s).view(np.uint8), np.asarray(got_s).view(np.uint8))
        assert np.array_equal(np.asarray(ref_f).view(np.uint8), np.asarray(got_f).view(np.uint8))
        assert np.array_equal(np.asarray(ref_ks).view(np.uint8), np.asarray(got_ks).view(np.uint8))

    # TPU7x AOT B=384 (1K/8K1K) + B=256/384/512 (256K LC pps=544) with k_summary_root.
    tpu_devs = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
    for B_aot, pps_aot in ((384, 1), (256, 544), (384, 544), (512, 544)):
        ks_s = jax.ShapeDtypeStruct((60, B_aot, 1, 4, 128), f8)
        e0_s = jax.ShapeDtypeStruct((B_aot, 1, 4, 128), f8)
        e1_s = jax.ShapeDtypeStruct((B_aot, 1, 4, 128), f8)
        cs_s = jax.ShapeDtypeStruct((64 * 46, 1, 128, 1, 4, 128), f8)
        cf_s = jax.ShapeDtypeStruct((64 * 16, 1, 128, 1, 4, 128), f8)
        kr_s = jax.ShapeDtypeStruct((64 * 16, 4, 256), f8)
        kvl_s = jax.ShapeDtypeStruct((B_aot,), jnp.int32)
        pg_s = jax.ShapeDtypeStruct((B_aot * pps_aot,), jnp.int32)
        cq_s = jax.ShapeDtypeStruct((B_aot + 1,), jnp.int32)
        dist_s = jax.ShapeDtypeStruct((3,), jnp.int32)
        srows_s = jax.ShapeDtypeStruct((62,), jnp.int32)
        lids_s = jax.ShapeDtypeStruct((62,), jnp.int32)
        with mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7):
            comp = jax.jit(
                jax.shard_map(
                    lambda ks, e0, e1, cs, cf, kr, kl, ps, pf, cq, ck, dt, sr, li: write_decode_kv_unified_6d_stack_jax(
                        ks, (e0, e1), cs, cf, kl, ps, pf, cq, ck, dt, sr, li,
                        n_swa=46, n_ful=16, kv_pack_bd4=True, assume_decode_q1=True, k_summary_root=kr,
                    ),
                    mesh=mesh, in_specs=(P(),) * 14, out_specs=(P(), P(), P()), check_vma=False,
                ),
                donate_argnums=(3, 4, 5),
            ).lower(ks_s, e0_s, e1_s, cs_s, cf_s, kr_s, kvl_s, pg_s, pg_s, cq_s, cq_s, dist_s, srows_s, lids_s).compile()
        hlo = comp.as_text()
        assert "StepC_write_kv_unified_6d_stack_bd4-p_512-s_46-f_16-e_2-ks4" in hlo
        if pps_aot > 1:
            assert f"s32[{2 * B_aot * pps_aot}" not in hlo

    # Schema, FakeTensorMode, and torch.compile routing skipping _flush_quest_k_summaries.
    fake_calls: list[tuple] = []
    with (
        mock.patch.dict(b1_moe_ops._STEP_C_KV_WRITE_UNIFIED_6D_STACK_OPS, {}, clear=True),
        mock.patch(
            "torch_tpu._internal.pallas.custom_jax_kernel",
            side_effect=lambda fn, **kw: (fake_calls.append((kw["donate_argnums"], kw["input_output_aliases"], list(fn.__signature__.parameters))) or fn),
        ),
    ):
        op_ks = b1_moe_ops.get_step_c_kv_write_unified_6d_stack_op(46, 16, 2, kv_pack_bd4=True, has_k_summary=True)
        assert fake_calls[0][0] == (3, 4, 5)
        assert fake_calls[0][1] == {3: 0, 4: 1, 5: 2}
        assert "k_summary_root" in fake_calls[0][2]
        with FakeTensorMode():
            assert op_ks(
                torch.empty((60, 64, 1, 4, 128), dtype=torch.float8_e4m3fn),
                torch.empty((64, 1, 4, 128), dtype=torch.float8_e4m3fn),
                torch.empty((64, 1, 4, 128), dtype=torch.float8_e4m3fn),
                torch.empty((16, 46, 128, 1, 4, 128), dtype=torch.float8_e4m3fn),
                torch.empty((16, 16, 128, 1, 4, 128), dtype=torch.float8_e4m3fn),
                torch.empty((16, 4, 256), dtype=torch.float8_e4m3fn),
                torch.empty((64,), dtype=torch.int32),
                torch.empty((64,), dtype=torch.int32),
                torch.empty((64,), dtype=torch.int32),
                torch.empty((65,), dtype=torch.int32),
                torch.empty((65,), dtype=torch.int32),
                torch.empty((3,), dtype=torch.int32),
                torch.empty((62,), dtype=torch.int32),
                torch.empty((62,), dtype=torch.int32),
            ) is None

    c_swa = torch.zeros((8, 46, 128, 1, 4, 128), dtype=torch.float8_e4m3fn)
    c_ful = torch.zeros((8, 16, 128, 1, 4, 128), dtype=torch.float8_e4m3fn)
    k_root = torch.zeros((128, 4, 256), dtype=torch.float8_e4m3fn)
    kvl = torch.zeros((64,), dtype=torch.int32)
    pg_s = torch.zeros((64,), dtype=torch.int32)
    pg_f = torch.zeros((64,), dtype=torch.int32)
    cq = torch.arange(65, dtype=torch.int32)
    ckv = torch.arange(65, dtype=torch.int32) * 512
    dist = torch.tensor([64, 64, 64], dtype=torch.int32)
    lids_s = [torch.tensor(i, dtype=torch.int32) for i in range(46)]
    lids_f = [torch.tensor(i * 8, dtype=torch.int32) for i in range(16)]
    swa_slots = [i for i in range(60) if (i % 4) != 2][:45]
    ful_slots = [i for i in range(60) if i not in swa_slots][:15]
    seen_ks_uni: list[tuple] = []

    def _run_ks_flush(kv_st, e0_t, e1_t):
        kv_mid, e0_mid, e1_mid = kv_st.clone(), e0_t.clone(), e1_t.clone()
        pending = [(c_swa, kvl, pg_s, cq, ckv, dist, lids_s[0], e0_mid, False, True, (True, True, 0, False, True), 0)]
        for oi, si in enumerate(swa_slots, start=1):
            pending.append((c_swa, kvl, pg_s, cq, ckv, dist, lids_s[oi], kv_mid, False, True, (True, True, 0, False, True), oi, None, si))
        for oi, si in enumerate(ful_slots):
            pending.append((c_ful, kvl, pg_f, cq, ckv, dist, lids_f[oi], kv_mid, False, True, (True, False, -1, False, True), oi, k_root, si))
        pending.append((c_ful, kvl, pg_f, cq, ckv, dist, lids_f[15], e1_mid, False, True, (True, False, -1, False, True), 61, k_root))
        b1_moe_ops.flush_pending_step_c_kv_writes(pending)
        return kv_mid[0, 0, 0, 0, 0]

    torch._dynamo.reset()
    with (
        mock.patch.dict(b1_moe_ops._STEP_C_KV_WRITE_UNIFIED_6D_STACK_OPS, {(46, 16, 2, False, True, True): lambda *a: seen_ks_uni.append(a)}),
        mock.patch.object(b1_moe_ops, "_flush_quest_k_summaries", side_effect=AssertionError("should fold k_summary into unified 6d")),
    ):
        torch.compile(_run_ks_flush, backend="eager", fullgraph=True)(
            torch.zeros((60, 64, 1, 4, 128), dtype=torch.float8_e4m3fn),
            torch.zeros((64, 1, 4, 128), dtype=torch.float8_e4m3fn),
            torch.zeros((64, 1, 4, 128), dtype=torch.float8_e4m3fn),
        )
    assert len(seen_ks_uni) == 1 and seen_ks_uni[0][5] is k_root


def test_w103_unified_6d_stack_pw3_b384_and_pw5_lc_parity_and_aot():
    """Verify w103 eff_pw=3 (B>=384) and eff_pw=5 (pg_pre_gathered LC B<=128) parity + AOT."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import ml_dtypes
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        write_decode_kv_multi_layer_jax,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import (
        write_decode_kv_unified_6d_stack_jax,
    )

    ip_on_wait = pltpu.InterpretParams(
        dma_execution_mode="on_wait", detect_races=True, uninitialized_memory="nan"
    )
    f8 = ml_dtypes.float8_e4m3fn

    # 1. Interpret bit-exact parity for eff_pw=3 (B=384) and eff_pw=5 (pg_pre_gathered LC B=64).
    for B_c, pps_c, bd4_c in ((384, 1, True), (64, 2000, False)):
        rng = np.random.default_rng(10300 + B_c)
        phys_c = 128 if bd4_c else 256
        nb_c = 32
        n_live = B_c - 7
        kvl_np = np.zeros((B_c,), dtype=np.int32)
        kvl_np[:n_live] = np.array([10, 513, 1026, 257, 300, 515], dtype=np.int32)[
            np.arange(n_live) % 6
        ]
        pg_s = rng.integers(0, nb_c, size=(B_c * pps_c,), dtype=np.int32)
        pg_f = rng.integers(0, nb_c, size=(B_c * pps_c,), dtype=np.int32)
        ks_j = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x20, 0x4E, size=(4, B_c, 1, 4, 128), dtype=np.uint8)), f8
        )
        e0_j = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x20, 0x4E, size=(B_c, 1, 4, 128), dtype=np.uint8)), f8
        )
        e1_j = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x20, 0x4E, size=(B_c, 1, 4, 128), dtype=np.uint8)), f8
        )
        cs_j = jax.lax.bitcast_convert_type(jnp.full((nb_c, 4, phys_c, 1, 4, 128), 0x38, dtype=np.uint8), f8)
        cf_j = jax.lax.bitcast_convert_type(jnp.full((nb_c, 2, phys_c, 1, 4, 128), 0x38, dtype=np.uint8), f8)
        cq_j = jnp.asarray(np.concatenate([np.arange(n_live + 1), np.full((B_c - n_live,), n_live)], dtype=np.int32))
        ckv_j = jnp.arange(B_c + 1, dtype=np.int32) * (pps_c * 512)
        dist_j = jnp.asarray([n_live, n_live, n_live], dtype=np.int32)
        all_kv = tuple(ks_j[i] for i in range(4)) + (e0_j, e1_j)
        src_l = [4, 0, 1, 2, 3, 5]
        ref_s = write_decode_kv_multi_layer_jax(
            tuple(all_kv[i] for i in src_l[:4]), cs_j, jnp.asarray(kvl_np), jnp.asarray(pg_s),
            cq_j, ckv_j, dist_j, layer_ids=jnp.arange(4, dtype=np.int32),
            kv_pack_dense2=(not bd4_c), kv_pack_bd4=bd4_c, assume_decode_q1=True, interpret=ip_on_wait,
        )
        ref_f = write_decode_kv_multi_layer_jax(
            tuple(all_kv[i] for i in src_l[4:]), cf_j, jnp.asarray(kvl_np), jnp.asarray(pg_f),
            cq_j, ckv_j, dist_j, layer_ids=jnp.arange(2, dtype=np.int32),
            kv_pack_dense2=(not bd4_c), kv_pack_bd4=bd4_c, assume_decode_q1=True, interpret=ip_on_wait,
        )
        got_s, got_f = write_decode_kv_unified_6d_stack_jax(
            ks_j, (e0_j, e1_j), cs_j, cf_j, jnp.asarray(kvl_np), jnp.asarray(pg_s),
            jnp.asarray(pg_f), cq_j, ckv_j, dist_j, jnp.asarray(src_l, dtype=np.int32),
            jnp.asarray(list(range(4)) + list(range(2)), dtype=np.int32),
            n_swa=4, n_ful=2, kv_pack_dense2=(not bd4_c), kv_pack_bd4=bd4_c,
            assume_decode_q1=True, interpret=ip_on_wait,
        )
        assert np.array_equal(np.asarray(ref_s).view(np.uint8), np.asarray(got_s).view(np.uint8))
        assert np.array_equal(np.asarray(ref_f).view(np.uint8), np.asarray(got_f).view(np.uint8))

    # 2. TPU7x AOT + eff_pw scratch shape spy across B=64/128/256/384, 1K/256K, BD4/D2, and has_ksum guard.
    tpu_devs = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
    orig_pc = pl.pallas_call
    for B_a, pps_a, bd4_a, has_ks, want_pw in (
        (384, 1, True, False, 3),
        (384, 544, False, False, 3),
        (64, 544, True, False, 5),
        (128, 544, False, False, 5),
        (64, 5, True, False, 4),
        (128, 5, False, False, 4),
        (256, 544, True, False, 4),
        (384, 544, True, True, 4),
    ):
        phys_a = 128 if bd4_a else 256
        ks_s = jax.ShapeDtypeStruct((60, B_a, 1, 4, 128), f8)
        e0_s = jax.ShapeDtypeStruct((B_a, 1, 4, 128), f8)
        e1_s = jax.ShapeDtypeStruct((B_a, 1, 4, 128), f8)
        cs_s = jax.ShapeDtypeStruct((64, 46, phys_a, 1, 4, 128), f8)
        cf_s = jax.ShapeDtypeStruct((64, 16, phys_a, 1, 4, 128), f8)
        kvl_s = jax.ShapeDtypeStruct((B_a,), jnp.int32)
        pg_s = jax.ShapeDtypeStruct((B_a * pps_a,), jnp.int32)
        cq_s = jax.ShapeDtypeStruct((B_a + 1,), jnp.int32)
        dist_s = jax.ShapeDtypeStruct((3,), jnp.int32)
        srows_s = jax.ShapeDtypeStruct((62,), jnp.int32)
        lids_s = jax.ShapeDtypeStruct((62,), jnp.int32)
        kr_s = jax.ShapeDtypeStruct((64 * 16, 4, 256), f8) if has_ks else None
        seen_rmw_rows: list[int] = []

        def _spy_pc(fn, *args, **kwargs):
            nm = str(kwargs.get("name", ""))
            if "StepC_write_kv_unified_6d_stack_" in nm:
                seen_rmw_rows.append(int(kwargs["grid_spec"].scratch_shapes[1].shape[0]))
            return orig_pc(fn, *args, **kwargs)

        in_s = (
            (ks_s, e0_s, e1_s, cs_s, cf_s, kr_s, kvl_s, pg_s, pg_s, cq_s, cq_s, dist_s, srows_s, lids_s)
            if has_ks
            else (ks_s, e0_s, e1_s, cs_s, cf_s, kvl_s, pg_s, pg_s, cq_s, cq_s, dist_s, srows_s, lids_s)
        )
        in_sp = (P(),) * len(in_s)
        with (
            mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7),
            mock.patch.object(pl, "pallas_call", side_effect=_spy_pc),
        ):
            if has_ks:
                hlo = jax.jit(
                    jax.shard_map(
                        lambda ks, e0, e1, cs, cf, kr, kl, ps, pf, cq, ck, dt, sr, li: write_decode_kv_unified_6d_stack_jax(
                            ks, (e0, e1), cs, cf, kl, ps, pf, cq, ck, dt, sr, li,
                            n_swa=46, n_ful=16, kv_pack_dense2=(not bd4_a), kv_pack_bd4=bd4_a,
                            assume_decode_q1=False, k_summary_root=kr,
                        ),
                        mesh=mesh, in_specs=in_sp, out_specs=(P(), P(), P()), check_vma=False,
                    ),
                    donate_argnums=(3, 4, 5),
                ).lower(*in_s).compile().as_text()
            else:
                hlo = jax.jit(
                    jax.shard_map(
                        lambda ks, e0, e1, cs, cf, kl, ps, pf, cq, ck, dt, sr, li: write_decode_kv_unified_6d_stack_jax(
                            ks, (e0, e1), cs, cf, kl, ps, pf, cq, ck, dt, sr, li,
                            n_swa=46, n_ful=16, kv_pack_dense2=(not bd4_a), kv_pack_bd4=bd4_a,
                            assume_decode_q1=False,
                        ),
                        mesh=mesh, in_specs=in_sp, out_specs=(P(), P()), check_vma=False,
                    ),
                    donate_argnums=(3, 4),
                ).lower(*in_s).compile().as_text()
        assert "StepC_write_kv_unified_6d_stack_" in hlo
        assert seen_rmw_rows == [2 * want_pw * B_a], (B_a, pps_a, bd4_a, has_ks, seen_rmw_rows, want_pw)
