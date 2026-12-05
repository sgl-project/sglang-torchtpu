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
    # Packed fast path now covers B<=384; 512B and B>384 keep the per-layer fallback.
    assert not _packed_kv_write_fallback_eligible(384, 384, tail, f8, kv_pack_dense2=dense2, kv_pack_bd4=bd4)
    assert _packed_kv_write_fallback_eligible(392, 392, tail, f8, kv_pack_dense2=dense2, kv_pack_bd4=bd4)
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
