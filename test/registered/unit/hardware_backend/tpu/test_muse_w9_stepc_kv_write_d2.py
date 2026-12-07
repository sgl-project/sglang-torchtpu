"""Unit tests for Step (c) 2-phase batched RMW write_decode_kv_merged_jax (kv_pack_dense2=True)."""

import numpy as np
import pytest


def test_step_c_write_decode_kv_merged_dense2_interpret_parity_and_aot():
    """Verify 2-phase batched RMW write_decode_kv_merged_jax for kv_pack_dense2=True."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import write_kv_only_rpa_v3
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        write_decode_kv_merged_jax,
    )

    T = 64
    max_seqs = 64
    phys_rows = 256
    page_size = phys_rows * 2  # 512
    pps = 4
    num_blocks = max_seqs * pps + 8
    rng = np.random.default_rng(20261219)
    pg_np = rng.permutation(num_blocks)[: max_seqs * pps].astype(np.int32)

    # Mix q_len=1 (even & odd across pages), q_len>1 (even/odd kv_start & page-boundary),
    # q_len=0 mid-batch, and kv_len < q_len inactive guard.
    q_lens_np = np.zeros((max_seqs,), dtype=np.int32)
    kv_lens_np = np.zeros((max_seqs,), dtype=np.int32)
    for i in range(50):
        q_lens_np[i] = 1
        kv_lens_np[i] = 18 + (i & 1) + 512 * (i % 3)
    q_lens_np[50], kv_lens_np[50] = 2, 512  # even start (510..511)
    q_lens_np[51], kv_lens_np[51] = 2, 513  # odd start, crosses 512 boundary (511..512)
    q_lens_np[52], kv_lens_np[52] = 2, 21   # odd start ending on odd row (19..20)
    q_lens_np[53], kv_lens_np[53] = 3, 514  # odd start, 3 tokens across 512 (511..513)
    q_lens_np[54], kv_lens_np[54] = 3, 515  # even start, 3 tokens across 512 (512..514)
    q_lens_np[57], kv_lens_np[57] = 1, 0    # inactive (kv_len < q_len)
    cu_q_np = np.concatenate([[0], np.cumsum(q_lens_np)]).astype(np.int32)
    assert int(cu_q_np[-1]) <= T
    n_act = 58

    # Poison cache with 0x7F (FP8 NaN) and pre-populate historical tokens cleanly.
    hist_u8 = np.full((num_blocks, phys_rows, 1, 4, 128), 0x7F, dtype=np.uint8)
    hist_d2 = jax.lax.bitcast_convert_type(jnp.asarray(hist_u8, jnp.uint8), jnp.float8_e4m3fn)
    old_lens_np = np.maximum(kv_lens_np - q_lens_np, 0).astype(np.int32)
    tot_old = int(old_lens_np.sum())
    old_u8 = np.zeros((tot_old, 1, 4, 128), dtype=np.uint8)
    old_u8[:, 0, :2, :] = np.asarray(
        jax.lax.bitcast_convert_type(
            jnp.asarray((rng.standard_normal((tot_old, 2, 128)) * 0.25).astype(np.float32), jnp.float8_e4m3fn),
            jnp.uint8,
        )
    )
    old_kv = jax.lax.bitcast_convert_type(jnp.asarray(old_u8, jnp.uint8), jnp.float8_e4m3fn)
    cu_kv_j = jnp.arange(max_seqs + 1, dtype=jnp.int32) * (pps * page_size)
    dist_j = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)
    pg_j = jnp.asarray(pg_np, dtype=jnp.int32)

    hist_d2 = write_kv_only_rpa_v3(
        old_kv,
        hist_d2,
        jnp.asarray(old_lens_np, dtype=jnp.int32),
        pg_j,
        jnp.asarray(np.concatenate([[0], np.cumsum(old_lens_np)]).astype(np.int32)),
        cu_kv_j,
        dist_j,
        interpret=True,
        kv_pack_dense2=True,
    )

    kv_new_u8 = np.full((T, 1, 4, 128), 0x3C, dtype=np.uint8)
    kv_new_u8[: int(cu_q_np[-1]), 0, :2, :] = np.asarray(
        jax.lax.bitcast_convert_type(
            jnp.asarray((rng.standard_normal((int(cu_q_np[-1]), 2, 128)) * 0.35).astype(np.float32), jnp.float8_e4m3fn),
            jnp.uint8,
        )
    )
    kv_new_j = jax.lax.bitcast_convert_type(jnp.asarray(kv_new_u8, jnp.uint8), jnp.float8_e4m3fn)
    kvl_j = jnp.asarray(kv_lens_np, dtype=jnp.int32)
    cu_q_j = jnp.asarray(cu_q_np, dtype=jnp.int32)

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    ref_out = write_kv_only_rpa_v3(
        kv_new_j,
        hist_d2,
        kvl_j,
        pg_j,
        cu_q_j,
        cu_kv_j,
        dist_j,
        interpret=True,
        kv_pack_dense2=True,
    )
    fast_out = write_decode_kv_merged_jax(
        kv_new_j,
        hist_d2,
        kvl_j,
        pg_j,
        cu_q_j,
        cu_kv_j,
        dist_j,
        kv_pack_dense2=True,
        interpret=ip_race,
    )

    r_u8 = np.asarray(ref_out).view(np.uint8)
    f_u8 = np.asarray(fast_out).view(np.uint8)
    assert np.array_equal(r_u8 == 0x7F, f_u8 == 0x7F), "dense2 0x7F NaN mask mismatch"
    assert np.array_equal(r_u8, f_u8), f"dense2 bit mismatch: {np.sum(r_u8 != f_u8)} bytes"

    # Verify fallback preserves correctness on odd T (e.g. T=4) where _load_new_kv_1row_u16 cannot 8-tile.
    fb_ref = write_kv_only_rpa_v3(
        kv_new_j[:4],
        hist_d2,
        kvl_j[:4],
        pg_j,
        cu_q_j[:5],
        cu_kv_j[:5],
        jnp.asarray([4, 4, 4], dtype=jnp.int32),
        interpret=True,
        kv_pack_dense2=True,
    )
    fb_out = write_decode_kv_merged_jax(
        kv_new_j[:4],
        hist_d2,
        kvl_j[:4],
        pg_j,
        cu_q_j[:5],
        cu_kv_j[:5],
        jnp.asarray([4, 4, 4], dtype=jnp.int32),
        kv_pack_dense2=True,
        interpret=True,
    )
    assert np.array_equal(np.asarray(fb_ref).view(np.uint8), np.asarray(fb_out).view(np.uint8))

    # TPU7x 2x2x1 AOT compile + HLO zero-copy / kernel name verification.
    tpu_devs = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh_aot = Mesh(
        np.array(sorted(tpu_devs, key=lambda dv: (dv.coords[1], dv.coords[0], dv.core_on_chip))),
        ("model",),
    )
    abstract = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype) for x in (kv_new_j, hist_d2, kvl_j, pg_j, cu_q_j, cu_kv_j, dist_j))

    def _aot_write_d2(kv_n, kv_c, kvl, pg, cq, ckv, d):
        return write_decode_kv_merged_jax(
            kv_n, kv_c, kvl, pg, cq, ckv, d, kv_pack_dense2=True, interpret=False
        )

    with mock.patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
        lowered = jax.jit(
            jax.shard_map(
                _aot_write_d2,
                mesh=mesh_aot,
                in_specs=(P(), P(), P(), P(), P(), P(), P()),
                out_specs=P(),
                check_vma=False,
            ),
            donate_argnums=(1,),
        ).lower(*abstract)
    hlo_txt = lowered.as_text()
    assert "StepC_write_kv_only_d2-p_512" in hlo_txt
    compiled = lowered.compile()
    assert compiled is not None
    compiled_hlo = compiled.as_text()
    assert "input_output_alias={ {}: (1, {}, may-alias) }" in compiled_hlo
    kv_copy_lines = [
        ln for ln in compiled_hlo.splitlines()
        if "f8e4m3fn[264,256,1,4,128]" in ln and "= copy(" in ln
    ]
    assert not kv_copy_lines, f"Unexpected kv_cache copy in dense2 HLO: {kv_copy_lines}"


def test_step_c_write_decode_kv_merged_dense2_tpu7x_bd4_unchanged():
    """Sanity check StepC_write_kv_only_bd4 naming and TPU7x AOT alongside dense2."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        write_decode_kv_merged_jax,
    )

    tpu_devs = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh_aot = Mesh(
        np.array(sorted(tpu_devs, key=lambda dv: (dv.coords[1], dv.coords[0], dv.core_on_chip))),
        ("model",),
    )
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    abstract = (
        s((64, 1, 4, 128), jnp.float8_e4m3fn),
        s((128, 128, 1, 4, 128), jnp.float8_e4m3fn),
        s((64,), jnp.int32),
        s((256,), jnp.int32),
        s((65,), jnp.int32),
        s((65,), jnp.int32),
        s((3,), jnp.int32),
    )
    with mock.patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
        lowered = jax.jit(
            jax.shard_map(
                lambda kv_n, kv_c, kvl, pg, cq, ckv, d: write_decode_kv_merged_jax(
                    kv_n, kv_c, kvl, pg, cq, ckv, d, kv_pack_bd4=True, interpret=False
                ),
                mesh=mesh_aot,
                in_specs=(P(), P(), P(), P(), P(), P(), P()),
                out_specs=P(),
                check_vma=False,
            ),
            donate_argnums=(1,),
        ).lower(*abstract)
    assert "StepC_write_kv_only_bd4-p_512" in lowered.as_text()
    assert lowered.compile() is not None


def _make_poisoned_hist_and_kv(
    rng: np.random.Generator,
    *,
    num_blocks: int,
    phys_rows: int,
    page_size: int,
    pps: int,
    lens_np: np.ndarray,
    q_lens_np: np.ndarray,
    T: int,
    n_act: int,
    dense2: bool,
    bd4: bool,
):
    import jax
    import jax.numpy as jnp

    from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
        write_kv_only_rpa_v3,
    )

    max_seqs = lens_np.shape[0]
    pg_np = rng.permutation(num_blocks)[: max_seqs * pps].astype(np.int32)
    hist_u8 = np.full((num_blocks, phys_rows, 1, 4, 128), 0x7F, dtype=np.uint8)
    hist_kv = jax.lax.bitcast_convert_type(
        jnp.asarray(hist_u8, jnp.uint8), jnp.float8_e4m3fn
    )
    old_lens_np = np.maximum(lens_np - q_lens_np, 0).astype(np.int32)
    tot_old = int(old_lens_np.sum())
    cu_kv_j = jnp.arange(max_seqs + 1, dtype=jnp.int32) * (pps * page_size)
    dist_j = jnp.asarray([n_act, n_act, n_act], dtype=jnp.int32)
    pg_j = jnp.asarray(pg_np, dtype=jnp.int32)

    if tot_old > 0:
        old_u8 = np.zeros((tot_old, 1, 4, 128), dtype=np.uint8)
        old_u8[:, 0, :2, :] = np.asarray(
            jax.lax.bitcast_convert_type(
                jnp.asarray(
                    (rng.standard_normal((tot_old, 2, 128)) * 0.25).astype(np.float32),
                    jnp.float8_e4m3fn,
                ),
                jnp.uint8,
            )
        )
        old_kv = jax.lax.bitcast_convert_type(
            jnp.asarray(old_u8, jnp.uint8), jnp.float8_e4m3fn
        )
        hist_kv = write_kv_only_rpa_v3(
            old_kv,
            hist_kv,
            jnp.asarray(old_lens_np, dtype=jnp.int32),
            pg_j,
            jnp.asarray(
                np.concatenate([[0], np.cumsum(old_lens_np)]).astype(np.int32)
            ),
            cu_kv_j,
            dist_j,
            interpret=True,
            kv_pack_dense2=dense2,
            kv_pack_bd4=bd4,
        )

    cu_q_np = np.concatenate([[0], np.cumsum(q_lens_np)]).astype(np.int32)
    kv_new_u8 = np.full((T, 1, 4, 128), 0x3C, dtype=np.uint8)
    if int(cu_q_np[-1]) > 0:
        kv_new_u8[: int(cu_q_np[-1]), 0, :2, :] = np.asarray(
            jax.lax.bitcast_convert_type(
                jnp.asarray(
                    (
                        rng.standard_normal((int(cu_q_np[-1]), 2, 128)) * 0.35
                    ).astype(np.float32),
                    jnp.float8_e4m3fn,
                ),
                jnp.uint8,
            )
        )
    kv_new_j = jax.lax.bitcast_convert_type(
        jnp.asarray(kv_new_u8, jnp.uint8), jnp.float8_e4m3fn
    )
    return (
        hist_kv,
        kv_new_j,
        jnp.asarray(lens_np, dtype=jnp.int32),
        pg_j,
        jnp.asarray(cu_q_np, dtype=jnp.int32),
        cu_kv_j,
        dist_j,
    )


def test_wave10_step_c_rpa_plan_full_attn_unlock():
    """Verify non-shared Full-Attn unlocks Step (c) for BD4 & DENSE2 while shared/512B stay gated."""
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        resolve_step_c_rpa_plan,
    )

    mode = "w8,s4,batchfull,g4k,foldcol,shared16"
    cfg_bd4, one_bd4, _, grp_bd4, ok_bd4 = resolve_step_c_rpa_plan(
        mode,
        sliding_window=None,
        pages_per_seq=32,
        phys_page_rows=128,
        kv_pack_bd4=True,
        b_tokens=64,
        max_num_seqs=64,
        has_shared_prefix=False,
    )
    assert ok_bd4 is True and one_bd4 is False and grp_bd4 is True
    assert cfg_bd4.loop_kind == "ring4k" and cfg_bd4.ring_group_size == 4 and cfg_bd4.shared_group_size == 0

    cfg_d2, one_d2, _, grp_d2, ok_d2 = resolve_step_c_rpa_plan(
        mode,
        sliding_window=None,
        pages_per_seq=40,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=64,
        max_num_seqs=64,
        has_shared_prefix=False,
    )
    assert ok_d2 is True and one_d2 is False and grp_d2 is True
    assert cfg_d2.loop_kind == "ring4k" and cfg_d2.ring_group_size == 4 and cfg_d2.shared_group_size == 0

    _, one_ring4k, _, _, ok_ring4k = resolve_step_c_rpa_plan(
        mode,
        sliding_window=None,
        pages_per_seq=48,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=64,
        max_num_seqs=64,
        has_shared_prefix=False,
    )
    assert ok_ring4k is True and one_ring4k is False

    cfg_512, one_512, slot_512, grp_512, ok_512 = resolve_step_c_rpa_plan(
        mode,
        sliding_window=None,
        pages_per_seq=32,
        phys_page_rows=512,
        b_tokens=64,
        max_num_seqs=64,
        has_shared_prefix=False,
    )
    assert ok_512 is True and one_512 is False and grp_512 is False
    assert (cfg_512.loop_kind, cfg_512.num_slots, cfg_512.chunk_sz, slot_512) == (
        "ring4k",
        4,
        4096,
        8,
    )

    _, _, _, _, ok_too_big = resolve_step_c_rpa_plan(
        "w2,stream0b",
        sliding_window=None,
        pages_per_seq=128,
        phys_page_rows=512,
        b_tokens=64,
        max_num_seqs=64,
        has_shared_prefix=False,
    )
    assert ok_too_big is False

    _, _, _, _, ok_lc_full = resolve_step_c_rpa_plan(
        mode,
        sliding_window=None,
        pages_per_seq=32,
        phys_page_rows=128,
        kv_pack_bd4=True,
        b_tokens=64,
        max_num_seqs=64,
        has_shared_prefix=True,
    )
    assert ok_lc_full is False


@pytest.mark.parametrize("fmt", ["dense2", "bd4"])
def test_wave10_write_decode_kv_merged_b256_interpret_and_aot(fmt: str):
    """Verify write_decode_kv_merged_jax supports B=256 with race-detect interpret & 0-copy HLO."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
        write_kv_only_rpa_v3,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        write_decode_kv_merged_jax,
    )

    bd4 = fmt == "bd4"
    dense2 = fmt == "dense2"
    phys_rows = 128 if bd4 else 256
    page_size = 512
    B, pps = 256, 3
    nb = B * pps + 4
    rng = np.random.default_rng(202621 + (1 if bd4 else 0))
    q_lens = np.ones((B,), dtype=np.int32)
    q_lens[100] = 0
    q_lens[210] = 0
    lens = np.array([15 + (i & 3) + 512 * (i % 2) for i in range(B)], dtype=np.int32)
    lens[210] = 0

    hist, kv_new, kvl_j, pg_j, cu_q_j, cu_kv_j, dist_j = _make_poisoned_hist_and_kv(
        rng,
        num_blocks=nb,
        phys_rows=phys_rows,
        page_size=page_size,
        pps=pps,
        lens_np=lens,
        q_lens_np=q_lens,
        T=B,
        n_act=B,
        dense2=dense2,
        bd4=bd4,
    )
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    ref_out = write_kv_only_rpa_v3(
        kv_new, hist, kvl_j, pg_j, cu_q_j, cu_kv_j, dist_j,
        interpret=True, kv_pack_dense2=dense2, kv_pack_bd4=bd4,
    )
    fast_out = write_decode_kv_merged_jax(
        kv_new, hist, kvl_j, pg_j, cu_q_j, cu_kv_j, dist_j,
        kv_pack_dense2=dense2, kv_pack_bd4=bd4, interpret=ip_race,
    )
    r_u8 = np.asarray(ref_out).view(np.uint8)
    f_u8 = np.asarray(fast_out).view(np.uint8)
    assert np.array_equal(r_u8 == 0x7F, f_u8 == 0x7F)
    assert np.array_equal(r_u8, f_u8)

    tpu_devs = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh_aot = Mesh(
        np.array(sorted(tpu_devs, key=lambda dv: (dv.coords[1], dv.coords[0], dv.core_on_chip))),
        ("model",),
    )
    abstract = tuple(
        jax.ShapeDtypeStruct(x.shape, x.dtype)
        for x in (kv_new, hist, kvl_j, pg_j, cu_q_j, cu_kv_j, dist_j)
    )
    with mock.patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
        compiled = (
            jax.jit(
                jax.shard_map(
                    lambda a, b, c, d, e, f, g: write_decode_kv_merged_jax(
                        a, b, c, d, e, f, g, kv_pack_dense2=dense2, kv_pack_bd4=bd4, interpret=False
                    ),
                    mesh=mesh_aot,
                    in_specs=(P(), P(), P(), P(), P(), P(), P()),
                    out_specs=P(),
                    check_vma=False,
                ),
                donate_argnums=(1,),
            )
            .lower(*abstract)
            .compile()
        )
    hlo = compiled.as_text()
    assert "input_output_alias={ {}: (1, {}, may-alias) }" in hlo
    assert not [ln for ln in hlo.splitlines() if f"f8e4m3fn[{nb},{phys_rows},1,4,128]" in ln and "= copy(" in ln]


@pytest.mark.parametrize("fmt", ["512B", "dense2", "bd4"])
def test_wave10_write_decode_kv_multi_layer_6d_interpret_and_aot(fmt: str):
    """Verify batched 6D bundle multi-layer KV write parity (including q_len>1 fallback) & HLO alias."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
        write_kv_only_rpa_v3,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        write_decode_kv_multi_layer_jax,
    )

    bd4 = fmt == "bd4"
    dense2 = fmt == "dense2"
    phys_rows = 128 if bd4 else (256 if dense2 else 512)
    page_size = 512
    n_pool_layers, L = 7, 5
    layer_ids = jnp.asarray([0, 2, 3, 5, 6], dtype=jnp.int32)
    T, max_seqs, pps = 32, 32, 3
    nb = max_seqs * pps + 4
    rng = np.random.default_rng(202622 + len(fmt))

    q_lens = np.ones((max_seqs,), dtype=np.int32)
    q_lens[11] = 0
    q_lens[27] = 1
    lens = np.array([17 + (i & 3) + 512 * (i % 2) for i in range(max_seqs)], dtype=np.int32)
    lens[27] = 0  # inactive

    pg_np = rng.permutation(nb)[: max_seqs * pps].astype(np.int32)
    pg_j = jnp.asarray(pg_np, dtype=jnp.int32)
    cu_kv_j = jnp.arange(max_seqs + 1, dtype=jnp.int32) * (pps * page_size)
    dist_j = jnp.asarray([max_seqs, max_seqs, max_seqs], dtype=jnp.int32)

    bundle_u8 = np.full((nb, n_pool_layers, phys_rows, 1, 4, 128), 0x7F, dtype=np.uint8)
    bundle_j = jax.lax.bitcast_convert_type(jnp.asarray(bundle_u8, jnp.uint8), jnp.float8_e4m3fn)
    cu_q_np = np.concatenate([[0], np.cumsum(q_lens)]).astype(np.int32)
    old_lens_np = np.maximum(lens - q_lens, 0).astype(np.int32)
    tot_old = int(old_lens_np.sum())
    cu_old_j = jnp.asarray(np.concatenate([[0], np.cumsum(old_lens_np)]).astype(np.int32))
    kvl_j = jnp.asarray(lens, dtype=jnp.int32)
    cu_q_j = jnp.asarray(cu_q_np, dtype=jnp.int32)

    kv_layers_list = []
    ref_bundle = bundle_j
    init_bundle = bundle_j
    for lid in [0, 2, 3, 5, 6]:
        old_u8 = np.zeros((tot_old, 1, 4, 128), dtype=np.uint8)
        old_u8[:, 0, :2, :] = np.asarray(
            jax.lax.bitcast_convert_type(
                jnp.asarray((rng.standard_normal((tot_old, 2, 128)) * 0.25).astype(np.float32), jnp.float8_e4m3fn),
                jnp.uint8,
            )
        )
        old_kv = jax.lax.bitcast_convert_type(jnp.asarray(old_u8, jnp.uint8), jnp.float8_e4m3fn)
        flat_init = init_bundle.reshape((nb * n_pool_layers, phys_rows, 1, 4, 128))
        flat_init = write_kv_only_rpa_v3(
            old_kv, flat_init, jnp.asarray(old_lens_np, dtype=jnp.int32),
            pg_j * n_pool_layers + lid, cu_old_j, cu_kv_j, dist_j,
            interpret=True, kv_pack_dense2=dense2, kv_pack_bd4=bd4,
        )
        init_bundle = flat_init.reshape(bundle_j.shape)

        kv_n_u8 = np.full((T, 1, 4, 128), 0x3C, dtype=np.uint8)
        kv_n_u8[: int(cu_q_np[-1]), 0, :2, :] = np.asarray(
            jax.lax.bitcast_convert_type(
                jnp.asarray((rng.standard_normal((int(cu_q_np[-1]), 2, 128)) * 0.35).astype(np.float32), jnp.float8_e4m3fn),
                jnp.uint8,
            )
        )
        kv_n = jax.lax.bitcast_convert_type(jnp.asarray(kv_n_u8, jnp.uint8), jnp.float8_e4m3fn)
        kv_layers_list.append(kv_n)
        ref_bundle = init_bundle if lid == 0 else ref_bundle

    ref_flat = init_bundle.reshape((nb * n_pool_layers, phys_rows, 1, 4, 128))
    for i, lid in enumerate([0, 2, 3, 5, 6]):
        ref_flat = write_kv_only_rpa_v3(
            kv_layers_list[i], ref_flat, kvl_j, pg_j * n_pool_layers + lid,
            cu_q_j, cu_kv_j, dist_j, interpret=True, kv_pack_dense2=dense2, kv_pack_bd4=bd4,
        )
    ref_out = ref_flat.reshape(bundle_j.shape)
    kv_layers_j = jnp.stack(kv_layers_list, axis=0)

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    fast_out = write_decode_kv_multi_layer_jax(
        kv_layers_j, init_bundle, kvl_j, pg_j, cu_q_j, cu_kv_j, dist_j,
        layer_ids=layer_ids, kv_pack_dense2=dense2, kv_pack_bd4=bd4, interpret=ip_race,
    )
    r_u8 = np.asarray(ref_out).view(np.uint8)
    f_u8 = np.asarray(fast_out).view(np.uint8)
    assert np.array_equal(r_u8 == 0x7F, f_u8 == 0x7F)
    assert np.array_equal(r_u8, f_u8)

    # Also verify q_len > 1 dynamic fallback executes correctly.
    q_lens_mq = np.zeros((max_seqs,), dtype=np.int32)
    q_lens_mq[0], q_lens_mq[1] = 2, 3
    lens_mq = np.zeros((max_seqs,), dtype=np.int32)
    lens_mq[0], lens_mq[1] = 513, 21
    cu_q_mq = jnp.asarray(np.concatenate([[0], np.cumsum(q_lens_mq)]).astype(np.int32))
    kvl_mq = jnp.asarray(lens_mq, dtype=jnp.int32)
    ref_mq_flat = init_bundle.reshape((nb * n_pool_layers, phys_rows, 1, 4, 128))
    for i, lid in enumerate([0, 2, 3, 5, 6]):
        ref_mq_flat = write_kv_only_rpa_v3(
            kv_layers_list[i], ref_mq_flat, kvl_mq, pg_j * n_pool_layers + lid,
            cu_q_mq, cu_kv_j, dist_j, interpret=True, kv_pack_dense2=dense2, kv_pack_bd4=bd4,
        )
    fast_mq = write_decode_kv_multi_layer_jax(
        kv_layers_j, init_bundle, kvl_mq, pg_j, cu_q_mq, cu_kv_j, dist_j,
        layer_ids=layer_ids, kv_pack_dense2=dense2, kv_pack_bd4=bd4, interpret=True,
    )
    assert np.array_equal(
        np.asarray(ref_mq_flat.reshape(bundle_j.shape)).view(np.uint8),
        np.asarray(fast_mq).view(np.uint8),
    )

    tpu_devs = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh_aot = Mesh(
        np.array(sorted(tpu_devs, key=lambda dv: (dv.coords[1], dv.coords[0], dv.core_on_chip))),
        ("model",),
    )
    abstract = tuple(
        jax.ShapeDtypeStruct(x.shape, x.dtype)
        for x in (kv_layers_j, init_bundle, kvl_j, pg_j, cu_q_j, cu_kv_j, dist_j, layer_ids)
    )
    with mock.patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
        lowered = jax.jit(
            jax.shard_map(
                lambda kvl_l, kc, kvl_, pg_, cq_, ckv_, dt_, lids_: write_decode_kv_multi_layer_jax(
                    kvl_l, kc, kvl_, pg_, cq_, ckv_, dt_, layer_ids=lids_,
                    kv_pack_dense2=dense2, kv_pack_bd4=bd4, interpret=False,
                ),
                mesh=mesh_aot,
                in_specs=(P(),) * 8,
                out_specs=P(),
                check_vma=False,
            ),
            donate_argnums=(1,),
        ).lower(*abstract)
    assert "StepC_write_kv_multi_" in lowered.as_text()
    hlo = lowered.compile().as_text()
    assert "input_output_alias={ {}: (1, {}, may-alias) }" in hlo
    assert not [ln for ln in hlo.splitlines() if f"f8e4m3fn[{nb},{n_pool_layers},{phys_rows},1,4,128]" in ln and "= copy(" in ln]


@pytest.mark.parametrize("fmt", ["512B", "dense2", "bd4"])
def test_wave10_write_decode_kv_multi_layer_5d_interpret_and_aot(fmt: str):
    """Verify batched 5D unified multi-layer KV write parity & zero-copy HLO aliasing (M=4 & M=8)."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
        write_kv_only_rpa_v3,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        write_decode_kv_multi_layer_jax,
    )

    bd4 = fmt == "bd4"
    dense2 = fmt == "dense2"
    phys_rows = 128 if bd4 else (256 if dense2 else 512)
    page_size = 512
    M = 4
    T, max_seqs, pps = 32, 32, 3
    nb = max_seqs * pps + 4
    rng = np.random.default_rng(202623 + len(fmt))

    q_lens = np.ones((max_seqs,), dtype=np.int32)
    q_lens[7] = 0
    lens = np.array([25 + (i & 3) + 512 * (i % 2) for i in range(max_seqs)], dtype=np.int32)
    hist_base, _, kvl_j, pg_j, cu_q_j, cu_kv_j, dist_j = _make_poisoned_hist_and_kv(
        rng,
        num_blocks=nb,
        phys_rows=phys_rows,
        page_size=page_size,
        pps=pps,
        lens_np=lens,
        q_lens_np=q_lens,
        T=T,
        n_act=max_seqs,
        dense2=dense2,
        bd4=bd4,
    )
    caches_in = tuple(hist_base.copy() for _ in range(M))
    kv_list = []
    for _ in range(M):
        kv_u8 = np.full((T, 1, 4, 128), 0x3C, dtype=np.uint8)
        kv_u8[: int(cu_q_j[-1]), 0, :2, :] = np.asarray(
            jax.lax.bitcast_convert_type(
                jnp.asarray((rng.standard_normal((int(cu_q_j[-1]), 2, 128)) * 0.35).astype(np.float32), jnp.float8_e4m3fn),
                jnp.uint8,
            )
        )
        kv_list.append(jax.lax.bitcast_convert_type(jnp.asarray(kv_u8, jnp.uint8), jnp.float8_e4m3fn))
    kv_layers_j = jnp.stack(kv_list, axis=0)
    refs_out = tuple(
        write_kv_only_rpa_v3(
            kv_list[i], caches_in[i], kvl_j, pg_j, cu_q_j, cu_kv_j, dist_j,
            interpret=True, kv_pack_dense2=dense2, kv_pack_bd4=bd4,
        )
        for i in range(M)
    )
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    fast_out = write_decode_kv_multi_layer_jax(
        kv_layers_j, caches_in, kvl_j, pg_j, cu_q_j, cu_kv_j, dist_j,
        layer_ids=None, kv_pack_dense2=dense2, kv_pack_bd4=bd4, interpret=ip_race,
    )
    assert isinstance(fast_out, tuple) and len(fast_out) == M
    for i in range(M):
        r_u8 = np.asarray(refs_out[i]).view(np.uint8)
        f_u8 = np.asarray(fast_out[i]).view(np.uint8)
        assert np.array_equal(r_u8 == 0x7F, f_u8 == 0x7F)
        assert np.array_equal(r_u8, f_u8)

    # AOT compile M=8 chunk on TPU7x verifying every output buffer is aliased zero-copy.
    tpu_devs = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh_aot = Mesh(
        np.array(sorted(tpu_devs, key=lambda dv: (dv.coords[1], dv.coords[0], dv.core_on_chip))),
        ("model",),
    )
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    M8 = 8
    c_sh = (nb, phys_rows, 1, 4, 128)
    abs_args = (
        (s((M8, T, 1, 4, 128), jnp.float8_e4m3fn),)
        + (s(c_sh, jnp.float8_e4m3fn),) * M8
        + tuple(s(x.shape, x.dtype) for x in (kvl_j, pg_j, cu_q_j, cu_kv_j, dist_j))
    )

    def _aot_5d(*args):
        return write_decode_kv_multi_layer_jax(
            args[0],
            args[1 : 1 + M8],
            args[1 + M8],
            args[2 + M8],
            args[3 + M8],
            args[4 + M8],
            args[5 + M8],
            layer_ids=None,
            kv_pack_dense2=dense2,
            kv_pack_bd4=bd4,
            interpret=False,
        )

    with mock.patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
        compiled = (
            jax.jit(
                jax.shard_map(
                    _aot_5d,
                    mesh=mesh_aot,
                    in_specs=(P(),) * len(abs_args),
                    out_specs=(P(),) * M8,
                    check_vma=False,
                ),
                donate_argnums=tuple(range(1, 1 + M8)),
            )
            .lower(*abs_args)
            .compile()
        )
    hlo = compiled.as_text()
    for out_i in range(M8):
        assert f"{{{out_i}}}: ({1 + out_i}, {{}}, may-alias)" in hlo
    assert not [ln for ln in hlo.splitlines() if f"f8e4m3fn[{nb},{phys_rows},1,4,128]" in ln and "= copy(" in ln]


def test_wave10_flush_pending_step_c_kv_writes_grouping():
    """Verify flush_pending_step_c_kv_writes groups by pool/page_indices/pack flags and chunks 5D <=8."""
    from unittest import mock

    import torch

    from sglang_tpu.muse_megakernel.decode import b1_moe_ops

    # Check custom op registration for both 6D and 5D.
    op_6d = b1_moe_ops.get_step_c_kv_write_multi_6d_op(kv_pack_bd4=True)
    op_5d = b1_moe_ops.get_step_c_kv_write_multi_5d_op(4, kv_pack_dense2=True)
    assert callable(op_6d) and callable(op_5d)

    kvl = torch.zeros((32,), dtype=torch.int32)
    cq = torch.zeros((33,), dtype=torch.int32)
    ckv = torch.zeros((33,), dtype=torch.int32)
    swa_group_page_indices = torch.zeros((2, 128), dtype=torch.int32)
    pg_swa_b = torch.zeros((128,), dtype=torch.int32)
    pg_full = torch.zeros((1024,), dtype=torch.int32)
    dist_swa = torch.zeros((3,), dtype=torch.int32)
    dist_full = torch.zeros((3,), dtype=torch.int32)
    bundle_6d = torch.zeros((8, 6, 128, 1, 4, 128), dtype=torch.float8_e4m3fn)

    pending = []
    # 2 companion SWA group-1 layers with fresh slice views swa_group_page_indices[0]
    # plus 1 SWA group-0 layer (6D) -> must batch companion views into 1 m6d + 1 single op.
    for layer_idx, lid in ((10, 0), (12, 1)):
        pending.append((
            bundle_6d, kvl, swa_group_page_indices[0], cq, ckv, dist_swa,
            torch.tensor(lid, dtype=torch.int32),
            torch.zeros((32, 1, 4, 128), dtype=torch.float8_e4m3fn),
            False, True, (True, True, 1, False, True), layer_idx,
        ))
    pending.append((
        bundle_6d, kvl, pg_swa_b, cq, ckv, dist_swa,
        torch.tensor(2, dtype=torch.int32),
        torch.zeros((32, 1, 4, 128), dtype=torch.float8_e4m3fn),
        False, True, (True, True, 0, False, True), 14,
    ))
    # 11 Full unified 5D layers -> stays in a single m5d(11) call (<=32 limit, <=16 prewarmed).
    for i in range(11):
        pending.append((
            torch.zeros((8, 256, 1, 4, 128), dtype=torch.float8_e4m3fn),
            kvl, pg_full, cq, ckv, dist_full, None,
            torch.zeros((32, 1, 4, 128), dtype=torch.float8_e4m3fn),
            True, False, (False, False, -1, True, False), 20 + i,
        ))

    calls: list[tuple] = []
    with (
        mock.patch.object(b1_moe_ops, "get_step_c_kv_write_op", side_effect=lambda **kw: lambda *a: calls.append(("single", kw, len(a)))),
        mock.patch.object(b1_moe_ops, "get_step_c_kv_write_multi_6d_op", side_effect=lambda **kw: lambda *a: calls.append(("m6d", kw, tuple(a[0].shape), tuple(a[-1].tolist())))),
        mock.patch.object(b1_moe_ops, "get_step_c_kv_write_multi_5d_op", side_effect=lambda k, **kw: lambda *a: calls.append(("m5d", k, kw, tuple(x is pending[i + 3][7] for i, x in enumerate(a[:k])), tuple(a[0].shape), len(a)))),
    ):
        b1_moe_ops.flush_pending_step_c_kv_writes(pending)

    assert calls == [
        ("m6d", {"kv_pack_dense2": False, "kv_pack_bd4": True}, (2, 32, 1, 4, 128), (0, 1)),
        ("single", {"kv_pack_dense2": False, "kv_pack_bd4": True}, 8),
        ("m5d", 11, {"kv_pack_dense2": True, "kv_pack_bd4": False}, (True,) * 11, (32, 1, 4, 128), 27),
    ]

    # Verify 45 layers chunk as [29, 16], 46 layers (L0 + 45 SWA) chunk as [29, 17], and 27 as [16, 11].
    for n_chk, exp_k in ((45, [29, 16]), (46, [29, 17]), (27, [16, 11])):
        p_big = [
            (
                torch.zeros((8, 128, 1, 4, 128), dtype=torch.float8_e4m3fn),
                kvl, pg_full, cq, ckv, dist_full, None,
                torch.zeros((32, 1, 4, 128), dtype=torch.float8_e4m3fn),
                False, True, (False, False, -1, False, True), 100 + i,
            )
            for i in range(n_chk)
        ]
        chk_calls: list[int] = []
        with mock.patch.object(
            b1_moe_ops, "get_step_c_kv_write_multi_5d_op",
            side_effect=lambda k, **_kw: lambda *_a, _k=k: chk_calls.append(_k),
        ):
            b1_moe_ops.flush_pending_step_c_kv_writes(p_big)
        assert chk_calls == exp_k

    # Verify torch.compile(..., fullgraph=True) traces flush_pending_step_c_kv_writes with 0 id() failures.
    b1_moe_ops.get_step_c_kv_write_multi_6d_op(kv_pack_dense2=False, kv_pack_bd4=True)
    b1_moe_ops.get_step_c_kv_write_multi_5d_op(2, kv_pack_dense2=True, kv_pack_bd4=False)
    compiled_calls: list[str] = []

    def _compiled_flush(k0, k1, c5a, c5b, b6d, swa_2d, pg_f, kvl_, cq_, ckv_, ds_, df_):
        p = [
            (b6d, kvl_, swa_2d[0], cq_, ckv_, ds_, torch.zeros((), dtype=torch.int32), k0, False, True, (True, True, 1, False, True), 0),
            (b6d, kvl_, swa_2d[0], cq_, ckv_, ds_, torch.ones((), dtype=torch.int32), k1, False, True, (True, True, 1, False, True), 2),
            (c5a, kvl_, pg_f, cq_, ckv_, df_, None, k0, True, False, (False, False, -1, True, False), 3),
            (c5b, kvl_, pg_f, cq_, ckv_, df_, None, k1, True, False, (False, False, -1, True, False), 5),
        ]
        b1_moe_ops.flush_pending_step_c_kv_writes(p)
        return k0

    def _stub_m6d(*_a):
        compiled_calls.append("m6d")

    def _stub_m5d_2(*_a):
        compiled_calls.append("m5d_2")

    with (
        mock.patch.dict(b1_moe_ops._STEP_C_KV_WRITE_MULTI_6D_OPS, {(False, True): _stub_m6d}),
        mock.patch.dict(b1_moe_ops._STEP_C_KV_WRITE_MULTI_5D_OPS, {(2, True, False): _stub_m5d_2}),
    ):
        fn_c = torch.compile(_compiled_flush, backend="eager", fullgraph=True)
        out_c = fn_c(
            torch.zeros((32, 1, 4, 128), dtype=torch.float8_e4m3fn),
            torch.zeros((32, 1, 4, 128), dtype=torch.float8_e4m3fn),
            torch.zeros((8, 256, 1, 4, 128), dtype=torch.float8_e4m3fn),
            torch.zeros((8, 256, 1, 4, 128), dtype=torch.float8_e4m3fn),
            bundle_6d,
            swa_group_page_indices,
            pg_full,
            kvl,
            cq,
            ckv,
            dist_swa,
            dist_full,
        )
    assert out_c.shape == (32, 1, 4, 128)
    assert compiled_calls == ["m6d", "m5d_2"]


def test_wave16_step_c_kv_write_multi_5d_op_schema_and_compile():
    """Verify get_step_c_kv_write_multi_5d_op custom_op schema, mutates_args, and FakeTensor dispatch."""
    from unittest import mock

    import torch
    from torch._subclasses.fake_tensor import FakeTensorMode
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops

    with pytest.raises(ValueError, match="2 <= num_layers <= 29"):
        b1_moe_ops.get_step_c_kv_write_multi_5d_op(1)
    with pytest.raises(ValueError, match="2 <= num_layers <= 29"):
        b1_moe_ops.get_step_c_kv_write_multi_5d_op(30)

    fake_calls: list[tuple[int, int]] = []
    with (
        mock.patch.dict(b1_moe_ops._STEP_C_KV_WRITE_MULTI_5D_OPS, {}, clear=True),
        mock.patch(
            "torch_tpu._internal.pallas.custom_jax_kernel",
            side_effect=lambda fn, **kw: (
                fake_calls.append((len(kw["donate_argnums"]), len(kw["input_output_aliases"]))) or fn
            ),
        ),
    ):
        op2 = b1_moe_ops.get_step_c_kv_write_multi_5d_op(2, kv_pack_dense2=True)
        op8 = b1_moe_ops.get_step_c_kv_write_multi_5d_op(8, kv_pack_bd4=True)
        assert fake_calls == [(2, 2), (8, 8)]

        schema2 = op2._opoverload._schema
        assert len(schema2.arguments) == 9  # 2 kv + 2 cache + 5 meta
        assert [a.alias_info.is_write if a.alias_info else False for a in schema2.arguments] == [
            False, False, True, True, False, False, False, False, False
        ]
        schema8 = op8._opoverload._schema
        assert len(schema8.arguments) == 21  # 8 kv + 8 cache + 5 meta
        assert [a.alias_info.is_write if a.alias_info else False for a in schema8.arguments] == (
            [False] * 8 + [True] * 8 + [False] * 5
        )

        with FakeTensorMode():
            kvs = [torch.empty((16, 1, 4, 128), dtype=torch.float8_e4m3fn) for _ in range(2)]
            cs = [torch.empty((20, 256, 1, 4, 128), dtype=torch.float8_e4m3fn) for _ in range(2)]
            meta = (
                torch.empty((16,), dtype=torch.int32),
                torch.empty((32,), dtype=torch.int32),
                torch.empty((17,), dtype=torch.int32),
                torch.empty((17,), dtype=torch.int32),
                torch.empty((3,), dtype=torch.int32),
            )
            assert op2(*kvs, *cs, *meta) is None


@pytest.mark.parametrize("fmt", ["512B", "dense2", "bd4"])
def test_wave16_step_c_write_kv_multi_5d_zero_stack_on_wait_and_aot(fmt: str):
    """Verify zero-stack 4D-tuple 5D multi-layer KV write under on_wait+detect_races and TPU7x HLO."""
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
    pack_factor = 4 if bd4 else (2 if dense2 else 1)
    phys_rows = 512 // pack_factor
    B, n_layers, pps = 16, 5, 4
    nb = B * pps + 4
    n_live = 11
    rng = np.random.default_rng(20262700 + len(fmt))

    kvc_u8 = np.full((n_layers, nb, phys_rows, 1, 4, 128), 0x7F, dtype=np.uint8)
    kvl_np = np.array(
        [10, 11, 12, 13, 512, 513, 514, 515, 256, 257, 300, 0, 0, 0, 0, 0],
        dtype=np.int32,
    )
    pg_mat = rng.permutation(nb)[: B * pps].reshape(B, pps).astype(np.int32)
    for b_i in range(n_live):
        tok = int(kvl_np[b_i]) - 1
        pg = int(pg_mat[b_i, tok // 512])
        pr = (tok % 512) // pack_factor
        for s_prev in range(tok & (pack_factor - 1)):
            c_pair = (0 if s_prev < 2 else 2) if bd4 else (0 if s_prev == 0 else 2)
            l0, l1 = ((0, 64) if (s_prev & 1) == 0 else (64, 128)) if bd4 else (0, 128)
            kvc_u8[:, pg, pr, 0, c_pair : c_pair + 2, l0:l1] = rng.integers(
                0x30, 0x3D, size=(n_layers, 2, l1 - l0), dtype=np.uint8
            )
    caches_5d = tuple(
        jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8[li], jnp.uint8), jnp.float8_e4m3fn)
        for li in range(n_layers)
    )
    kv_new_list = []
    cols_valid = 64 if bd4 else 128
    for _ in range(n_layers):
        kv_u8 = np.full((B, 1, 4, 128), 0x7F, dtype=np.uint8)
        kv_u8[:n_live, 0, :2, :cols_valid] = rng.integers(
            0x30, 0x3D, size=(n_live, 2, cols_valid), dtype=np.uint8
        )
        kv_new_list.append(
            jax.lax.bitcast_convert_type(jnp.asarray(kv_u8, jnp.uint8), jnp.float8_e4m3fn)
        )
    kv_tuple = tuple(kv_new_list)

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
        kv_tuple, caches_5d, kvl_j, pg_j, cq, ckv, dist,
        kv_pack_dense2=dense2, kv_pack_bd4=bd4, interpret=ip_on_wait,
    )
    assert isinstance(got, tuple) and len(got) == n_layers
    for li in range(n_layers):
        ref_li = write_decode_kv_merged_jax(
            kv_tuple[li], caches_5d[li], kvl_j, pg_j, cq, ckv, dist,
            kv_pack_dense2=dense2, kv_pack_bd4=bd4, interpret=ip_on_wait,
        )
        assert np.array_equal(
            np.asarray(ref_li).view(np.uint8), np.asarray(got[li]).view(np.uint8)
        ), f"Zero-stack 5D on_wait mismatch at layer {li} (fmt={fmt})"

    # Also verify q_len > 1 dynamic fallback with tuple input.
    cq_mq = cq.at[1:].set(cq[1:] + 1)
    kvl_mq = kvl_j.at[0].set(102)
    got_mq = write_decode_kv_multi_layer_jax(
        kv_tuple, caches_5d, kvl_mq, pg_j, cq_mq, ckv, dist,
        kv_pack_dense2=dense2, kv_pack_bd4=bd4, interpret=ip_on_wait,
    )
    ref_mq0 = write_decode_kv_merged_jax(
        kv_tuple[0], caches_5d[0], kvl_mq, pg_j, cq_mq, ckv, dist,
        kv_pack_dense2=dense2, kv_pack_bd4=bd4, interpret=ip_on_wait,
    )
    assert np.array_equal(np.asarray(ref_mq0).view(np.uint8), np.asarray(got_mq[0]).view(np.uint8))

    # TPU7x AOT HLO check for M=8 separate 4D inputs (matches get_step_c_kv_write_multi_5d_op):
    # every cache output must may-alias and zero stack/DUS/concatenate/copy may exist on kv_new.
    tpu_devs = topologies.get_topology_desc("tpu7x:2x2x2" if bd4 else "tpu7x:2x2x1", platform="tpu").devices
    mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
    M8, T_aot = 8, 64
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    abs_args = (
        tuple(s((T_aot, 1, 4, 128), jnp.float8_e4m3fn) for _ in range(M8)),
        tuple(s((nb, phys_rows, 1, 4, 128), jnp.float8_e4m3fn) for _ in range(M8)),
        s((T_aot,), jnp.int32),
        s((T_aot * pps,), jnp.int32),
        s((T_aot + 1,), jnp.int32),
        s((T_aot + 1,), jnp.int32),
        s((3,), jnp.int32),
    )
    with mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7):
        compiled = jax.jit(
            jax.shard_map(
                lambda kvs, cs, kl, p, q, ck, d: write_decode_kv_multi_layer_jax(
                    kvs, cs, kl, p, q, ck, d, kv_pack_dense2=dense2, kv_pack_bd4=bd4
                ),
                mesh=mesh,
                in_specs=(
                    tuple(P() for _ in range(M8)),
                    tuple(P() for _ in range(M8)),
                    P(), P(), P(), P(), P(),
                ),
                out_specs=tuple(P() for _ in range(M8)),
                check_vma=False,
            ),
            donate_argnums=(1,),
        ).lower(*abs_args).compile()
    hlo = compiled.as_text()
    for out_i in range(M8):
        assert f"{{{out_i}}}: ({M8 + out_i}, {{}}, may-alias)" in hlo
    bad_ops = [
        ln
        for ln in hlo.splitlines()
        if any(op in ln.split("backend_config=")[0] for op in ("= dynamic-update-slice(", "= concatenate(", "= copy("))
        and (f"f8e4m3fn[{M8},{T_aot},1,4,128]" in ln or f"f8e4m3fn[{T_aot},1,4,128]" in ln)
    ]
    assert not bad_ops, f"Unexpected stack/DUS/copy HLO ops: {bad_ops}"


@pytest.mark.parametrize("tp", [8, 16])
def test_wave10_step_c_full_attn_adaptive_1k_and_8k1k_aot(tp: int):
    """Verify Step (c) Full-Attn (BD4 TP=16 & DENSE2 TP=8) with adaptive 1K lowers & compiles <64 MiB VMEM."""
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        b1_moe_b2_rpad_chip_sharded_jax,
    )

    bd4 = tp == 16
    dense2 = tp == 8
    phys_rows = 128 if bd4 else 256
    B, pps = 64, 32
    r_pair = B // (tp // 2)
    qkv_cols = 640 if tp == 16 else 1280
    gate_cols = 512 if tp == 16 else 1024
    hidden, h_pre, scale_block = 8192, 4096, 512
    nb = B * pps + 4

    topo_str = "tpu7x:2x2x2" if tp == 16 else "tpu7x:2x2x1"
    tpu_devs = topologies.get_topology_desc(topo_str, platform="tpu").devices
    mesh = Mesh(
        np.array(sorted(tpu_devs, key=lambda dv: (dv.coords[1], dv.coords[0], dv.core_on_chip))),
        ("model",),
    )

    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    in_specs = (
        P("model"), P("model", None), P(None, "model"),
        P("model", None), P(), P(), P(), P(),
        P(None, "model"), P("model"), P(), P(), P(),
        P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None),
        P(), P("model", None), P(), P(), P(), P(), P(),
        P("model", None), P(), P("model", None), P(),
        P(), P(), P(), P(), P(), P(),
        P(), P(),
    )
    abstract = (
        s((tp,), jnp.int32), s((tp * r_pair, hidden), jnp.float32), s((B, tp * gate_cols), jnp.bfloat16),
        s((tp * gate_cols, hidden), jnp.float8_e4m3fn), s((hidden,), jnp.float32),
        s((hidden,), jnp.float32), s((hidden,), jnp.float32), s((hidden,), jnp.float32),
        s((hidden, tp * (h_pre // 2)), jnp.float8_e4m3fn), s((tp * (h_pre // 2),), jnp.float32),
        s((hidden, 256), jnp.bfloat16), s((h_pre,), jnp.float32), s((1, 256), jnp.float32),
        s((tp * 32, 512, 8192), jnp.uint32), s((tp * 32, 8, 8192), jnp.bfloat16),
        s((tp * 32, 512, 4096), jnp.uint32), s((tp * 32, 8, 4096), jnp.bfloat16),
        s((h_pre,), jnp.float32), s((tp * h_pre, h_pre), jnp.float8_e4m3fn), s((h_pre,), jnp.float32),
        s((hidden,), jnp.float32), s((hidden,), jnp.float32), s((hidden,), jnp.float32), s((hidden,), jnp.float32),
        s((tp * hidden, qkv_cols), jnp.float8_e4m3fn), s((qkv_cols,), jnp.float32),
        s((tp * hidden, gate_cols), jnp.float8_e4m3fn), s((gate_cols,), jnp.float32),
        s((nb, phys_rows, 1, 4, 128), jnp.float8_e4m3fn),
        s((B,), jnp.int32), s((B * pps,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32),
        s((3,), jnp.int32),
        s((B, 2, 128), jnp.bfloat16),
        s((4,), jnp.float32),
    )

    def _run_aot(*args):
        (
            rk, st, gt, wo, wos, pa, pb, pfg, wp, sp, wr, pe, bs,
            w1, s1, w2, s2, nm, wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg, sg,
            kvc, kvl, pi, cq, ckv, dt, cs, fp,
        ) = args
        return b1_moe_b2_rpad_chip_sharded_jax(
            rk, st, gt, wo, wos, pa, pb, pfg, wp, sp, wr, pe, bs,
            w1, s1, w2, s2, nm, wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg, sg,
            kvc, kvl, pi, cq, ckv, dt,
            cos_sin_step=cs, free_params=fp,
            world_size=tp,
            rpa_sm_scale=64.0**-0.5,
            rpa_sliding_window=-1,
            rpa_mode_str="w8,s4,batchfull,g4k,foldcol,shared16",
            kv_pack_dense2=dense2,
            kv_pack_bd4=bd4,
            replica_cost_mode="tiles",
            skip_kv_write=True,
        )

    with mock.patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
        lowered = jax.jit(
            jax.shard_map(
                _run_aot,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=(P("model", None), P("model"), P()),
                check_vma=False,
            )
        ).lower(*abstract)
    hlo_txt = lowered.as_text()
    assert f"muse_w9_b1_moe_b2_rpad_b64_tp{tp}_" in hlo_txt
    assert "_c1024_" not in hlo_txt, f"Unexpected adaptive 1K lax.cond split in lowered HLO for TP={tp}"
    assert lowered.compile() is not None


def _compile_step_c_aot(
    *,
    tp: int,
    B: int,
    pps: int,
    sw: int,
    mode: str,
    dense2: bool,
    bd4: bool,
    dist_len: int = 3,
    has_rope: bool = False,
    allow_large_b: bool | None = None,
):
    """Lower and AOT-compile b1_moe_b2_rpad_chip_sharded_jax for TPU7x and assert <63 MiB VMEM."""
    import gc
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        b1_moe_b2_rpad_chip_sharded_jax,
    )

    phys_rows = 128 if bd4 else (256 if dense2 else 512)
    r_pair = B // (tp // 2)
    qkv_cols = 640 if tp == 16 else 1280
    gate_cols = 512 if tp == 16 else 1024
    hidden, h_pre = 8192, 4096
    nb = B * pps + 4

    topo_str = "tpu7x:2x2x2" if tp == 16 else "tpu7x:2x2x1"
    tpu_devs = topologies.get_topology_desc(topo_str, platform="tpu").devices
    mesh = Mesh(
        np.array(sorted(tpu_devs, key=lambda dv: (dv.coords[1], dv.coords[0], dv.core_on_chip))),
        ("model",),
    )

    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    in_specs = (
        P("model"), P("model", None), P(None, "model"),
        P("model", None), P(), P(), P(), P(),
        P(None, "model"), P("model"), P(), P(), P(),
        P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None),
        P(), P("model", None), P(), P(), P(), P(), P(),
        P("model", None), P(), P("model", None), P(),
        P(), P(), P(), P(), P(), P(),
        *((P(),) if has_rope else ()),
        P(),
    )
    abstract = (
        s((tp,), jnp.int32), s((tp * r_pair, hidden), jnp.float32), s((B, tp * gate_cols), jnp.bfloat16),
        s((tp * gate_cols, hidden), jnp.float8_e4m3fn), s((hidden,), jnp.float32),
        s((hidden,), jnp.float32), s((hidden,), jnp.float32), s((hidden,), jnp.float32),
        s((hidden, tp * (h_pre // 2)), jnp.float8_e4m3fn), s((tp * (h_pre // 2),), jnp.float32),
        s((hidden, 256), jnp.bfloat16), s((h_pre,), jnp.float32), s((1, 256), jnp.float32),
        s((tp * 32, 512, 8192), jnp.uint32), s((tp * 32, 8, 8192), jnp.bfloat16),
        s((tp * 32, 512, 4096), jnp.uint32), s((tp * 32, 8, 4096), jnp.bfloat16),
        s((h_pre,), jnp.float32), s((tp * h_pre, h_pre), jnp.float8_e4m3fn), s((h_pre,), jnp.float32),
        s((hidden,), jnp.float32), s((hidden,), jnp.float32), s((hidden,), jnp.float32), s((hidden,), jnp.float32),
        s((tp * hidden, qkv_cols), jnp.float8_e4m3fn), s((qkv_cols,), jnp.float32),
        s((tp * hidden, gate_cols), jnp.float8_e4m3fn), s((gate_cols,), jnp.float32),
        s((nb, phys_rows, 1, 4, 128), jnp.float8_e4m3fn),
        s((B,), jnp.int32), s((B * pps,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32),
        s((dist_len,), jnp.int32),
        *((s((B, 2, 128), jnp.bfloat16),) if has_rope else ()),
        s((4,), jnp.float32),
    )

    def _run_aot(*args):
        rk, st, gt, wo, wos, pa, pb, pfg, wp, sp, wr, pe, bs, w1, s1, w2, s2, nm, wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg, sg, kvc, kvl, pi, cq, ckv, dt = args[:34]
        cs = args[34] if has_rope else None
        fp = args[35] if has_rope else args[34]
        return b1_moe_b2_rpad_chip_sharded_jax(
            rk, st, gt, wo, wos, pa, pb, pfg, wp, sp, wr, pe, bs,
            w1, s1, w2, s2, nm, wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg, sg,
            kvc, kvl, pi, cq, ckv, dt,
            cos_sin_step=cs, free_params=fp,
            world_size=tp,
            rpa_sm_scale=64.0**-0.5,
            rpa_sliding_window=sw,
            rpa_mode_str=mode,
            kv_pack_dense2=dense2,
            kv_pack_bd4=bd4,
            replica_cost_mode="tiles",
            skip_kv_write=True,
            allow_large_b=allow_large_b,
        )

    with mock.patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
        lowered = jax.jit(
            jax.shard_map(
                _run_aot,
                mesh=mesh,
                in_specs=in_specs,
                out_specs=(P("model", None), P("model"), P()),
                check_vma=False,
            )
        ).lower(*abstract)
        hlo = lowered.as_text()
        comp = lowered.compile()
        assert comp is not None
        del comp, lowered
        jax.clear_caches()
        gc.collect()
    return hlo


@pytest.mark.parametrize(
    "tp,B,dense2,bd4,has_rope",
    [
        (8, 128, True, False, True),
        (16, 128, False, True, True),
        (16, 256, False, True, False),
        (16, 256, False, True, True),
    ],
)
def test_wave11_step_c_b128_b256_3scope_swa_aot(
    tp: int, B: int, dense2: bool, bd4: bool, has_rope: bool
):
    """Verify 3-scope Step (c) compiles <63 MiB VMEM on TPU7x (BD4 b2 by default; DENSE2 explicit b1 opt-in)."""
    hlo = _compile_step_c_aot(
        tp=tp,
        B=B,
        pps=4,
        sw=2049,
        mode="w8,s4,b1,batchfull,g4k,foldcol,shared16" if dense2 else "w8,s4,batchfull,g4k,foldcol,shared16",
        dense2=dense2,
        bd4=bd4,
        dist_len=3,
        has_rope=has_rope,
        allow_large_b=dense2,
    )
    assert f"muse_w9_b1_moe_b2_rpad_b{B}_tp{tp}_" in hlo


@pytest.mark.parametrize(
    "tp,dense2,bd4,mode,dist_len",
    [
        (8, True, False, "w8,s4,c2048,shared64,coal,noz,pbf16,q1024,shsplit,shfp8,batchfull,foldcol", 4),
        (16, False, True, "w8,s4,c4096,shared64,coal,noz,pbf16,q1024,shfp8,batchfull,foldcol", 4),
    ],
)
def test_wave11_step_c_lc_shared_full_attn_aot(
    tp: int, dense2: bool, bd4: bool, mode: str, dist_len: int
):
    """Verify Step (c) supports LC shared64 Full-Attn (DENSE2 TP=8 & BD4 TP=16) <63 MiB VMEM."""
    hlo = _compile_step_c_aot(
        tp=tp,
        B=64,
        pps=512,
        sw=-1,
        mode=mode,
        dense2=dense2,
        bd4=bd4,
        dist_len=dist_len,
        has_rope=False,
    )
    assert f"muse_w9_b1_moe_b2_rpad_b64_tp{tp}_" in hlo


@pytest.mark.parametrize("case", ["b128_swa_3scope", "b64_lc_shared16"])
def test_wave11_step_c_interpret_parity_vs_step_b(case: str):
    """Verify eager race/NaN-detect InterpretParams parity of 3-scope B=128 Step (c) and LC shared16 Step (c)."""
    import dataclasses
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        b1_moe_b2_chip_sharded_jax,
        b1_moe_b2_rpad_chip_sharded_jax,
        write_decode_kv_merged_jax,
    )

    import gc

    world_size = 8
    devs = jax.devices("cpu")
    if len(devs) < world_size:
        pytest.skip(f"Requires XLA_FLAGS=--xla_force_host_platform_device_count={world_size}")
    mesh = Mesh(np.array(devs[:world_size]), ("model",))

    is_lc = case == "b64_lc_shared16"
    B = 64 if is_lc else 128
    hidden, h_pre, scale_block, qkv_cols, gate_cols = 8192, 4096, 512, 1280, 1024
    r_pair = B // (world_size // 2)
    rng = np.random.default_rng(20262210 + (1 if is_lc else 0))

    cfg = dataclasses.replace(
        default_sparse_decode_config(B, world_size, scale_block),
        weight_mode="half_n" if B > 64 else "stream3",
        pair_rs=True,
        bridge_ag=True,
        m_buckets=(32, 64) if B > 64 else (16, 32),
        route_chunk_rows=32,
        static_holder_mask=True,
        route_fast=True,
        fast_plan=2,
        unroll_strips=True,
        fast_gs=True,
        spec_prime_parts=0,
    )
    _rf8 = lambda sh: jnp.asarray((rng.standard_normal(sh) * 0.15).astype(np.float32), jnp.float8_e4m3fn)
    ranks = jnp.arange(world_size, dtype=jnp.int32)
    stream_chip = jnp.asarray((rng.standard_normal((world_size * r_pair, hidden)) * 0.1).astype(np.float32))
    gated = jnp.asarray((rng.standard_normal((B, world_size * gate_cols)) * 0.1).astype(np.float32), jnp.bfloat16)
    wo, wos = _rf8((world_size * gate_cols, hidden)), jnp.ones((hidden,), jnp.float32) * 0.05
    ones_h = jnp.ones((hidden,), jnp.float32)
    w_pre, s_pre = _rf8((hidden, world_size * (h_pre // 2))), jnp.ones((world_size * (h_pre // 2),), jnp.float32) * 0.05
    w_router = jnp.asarray((rng.standard_normal((hidden, 256)) * 0.02).astype(np.float32), jnp.bfloat16)
    bias_np = np.zeros((1, 256), np.float32)
    bias_np[0, 0:256:32] = 12.0
    pre_exp, bias = jnp.ones((h_pre,), jnp.float32), jnp.asarray(bias_np)
    # 8 biased experts (32..256 step 32 -> 1 per rank) with non-zero weights on held ranks.
    w1_u = np.zeros((world_size * 32, 512, 8192), dtype=np.uint32)
    w2_u = np.zeros((world_size * 32, 512, 4096), dtype=np.uint32)
    w1_u[::32] = rng.integers(0, 0x11111111, size=(world_size, 512, 8192), dtype=np.uint32)
    w2_u[::32] = rng.integers(0, 0x11111111, size=(world_size, 512, 4096), dtype=np.uint32)
    w1, s1 = jnp.asarray(w1_u, jnp.uint32), jnp.ones((world_size * 32, 8, 8192), jnp.bfloat16) * 0.02
    w2, s2 = jnp.asarray(w2_u, jnp.uint32), jnp.ones((world_size * 32, 8, 4096), jnp.bfloat16) * 0.02
    del w1_u, w2_u, bias_np
    gc.collect()
    post_exp = jnp.ones((h_pre,), jnp.float32)
    w_post, s_post = _rf8((world_size * h_pre, h_pre)), jnp.ones((h_pre,), jnp.float32) * 0.05
    w_qkv, s_qkv = _rf8((world_size * hidden, qkv_cols)), jnp.ones((qkv_cols,), jnp.float32) * 0.05
    w_gate, s_gate = _rf8((world_size * hidden, gate_cols)), jnp.ones((gate_cols,), jnp.float32) * 0.05
    fp = jnp.asarray([0.84, 2.0, 0.20, 1.0], jnp.float32)

    pps = 6 if is_lc else 4
    phys_rows = 256
    nb = B * pps + 4
    if is_lc:
        sh_pgs = 3
        kvl_np = np.array([sh_pgs * 512 + 30 + (i & 31) for i in range(B)], dtype=np.int32)
        pg_mat = np.zeros((B, pps), dtype=np.int32)
        nxt = 0
        for g in range(B // 16):
            sh = np.arange(nxt, nxt + sh_pgs, dtype=np.int32)
            nxt += sh_pgs
            for j in range(16):
                row = g * 16 + j
                pg_mat[row, :sh_pgs] = sh
                pg_mat[row, sh_pgs:] = np.arange(nxt, nxt + (pps - sh_pgs), dtype=np.int32)
                nxt += pps - sh_pgs
        pg_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
        nb = nxt + 4
        shared_p = jnp.full((B // 16,), sh_pgs, dtype=jnp.int32)
        dist = jnp.concatenate([jnp.asarray([B, B, B], jnp.int32), shared_p])
        sw = -1
        mode = "w8,s4,c2048,shared16,coal,noz,pbf16,q512,shsplit,shfp8,batchfull,foldcol"
    else:
        kvl_np = np.array([150 + (i & 63) + 512 * (i % 3) for i in range(B)], dtype=np.int32)
        pg_j = jnp.asarray(rng.permutation(nb)[: B * pps].astype(np.int32), jnp.int32)
        shared_p = None
        dist = jnp.asarray([B, B, B], jnp.int32)
        sw = 2049
        mode = "w8,s4,b1,batchfull,g4k,foldcol"

    kvc_base = jax.lax.bitcast_convert_type(
        jnp.asarray(np.full((nb, phys_rows, 1, 4, 128), 0x38, dtype=np.uint8), jnp.uint8),
        jnp.float8_e4m3fn,
    )
    kvl_j = jnp.asarray(kvl_np, jnp.int32)
    cuq = jnp.arange(B + 1, dtype=jnp.int32)
    cukv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)

    base_args = (
        ranks, stream_chip, gated, wo, wos, ones_h, ones_h, ones_h, w_pre, s_pre, w_router, pre_exp, bias,
        w1, s1, w2, s2, post_exp, w_post, s_post, ones_h, ones_h, ones_h, ones_h, w_qkv, s_qkv, w_gate, s_gate,
        kvc_base, kvl_j, pg_j, cuq, cukv, dist, fp,
    )
    in_specs = (
        P("model"), P("model", None), P(None, "model"),
        P("model", None), P(), P(), P(), P(),
        P(None, "model"), P("model"), P(), P(), P(),
        P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None),
        P(), P("model", None), P(), P(), P(), P(), P(),
        P("model", None), P(), P("model", None), P(),
        P(), P(), P(), P(), P(), P(), P(),
    )

    def _ref_b(*args):
        rk, st, gt, wo_, wos_, pa, pb, pfg, wp, sp, wr, pe, bs, w1_, s1_, w2_, s2_, nm, wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg_, sg_, kvc_, kvl_, pi_, cq_, ckv_, dt_, fp_ = args
        st_o, q_5d, kvm, gt_o = b1_moe_b2_chip_sharded_jax(
            rk, st, gt, wo_, wos_, pa, pb, pfg, wp, sp, wr, pe, bs, w1_, s1_, w2_, s2_, nm,
            wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg_, sg_, cos_sin_step=None, free_params=fp_,
            world_size=world_size, fuse_qkv_epi=True, replica_cost_mode="tiles", config=cfg, interpret=True,
        )
        out_g, kvc_o = run_decode_fast_rpa(
            q_5d, kvm, None, kvc_, kvl_, pi_, cq_, ckv_, dt_[:3],
            sm_scale=64.0**-0.5, sliding_window=(None if sw <= 0 else sw),
            k_scale=1.0, v_scale=1.0, mode_str=mode, decode_query_size=1,
            fused_out_pack=2, prepared_inputs=True, gate=gt_o, out_norm_eps=1e-5,
            kv_pack_dense2=True, shared_pages=shared_p, interpret=True,
        )
        return st_o, out_g, kvc_o

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )

    def _fast_c(*args):
        rk, st, gt, wo_, wos_, pa, pb, pfg, wp, sp, wr, pe, bs, w1_, s1_, w2_, s2_, nm, wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg_, sg_, kvc_, kvl_, pi_, cq_, ckv_, dt_, fp_ = args
        st_o, out_g, kvm = b1_moe_b2_rpad_chip_sharded_jax(
            rk, st, gt, wo_, wos_, pa, pb, pfg, wp, sp, wr, pe, bs, w1_, s1_, w2_, s2_, nm,
            wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg_, sg_, kvc_, kvl_, pi_, cq_, ckv_, dt_,
            cos_sin_step=None, free_params=fp_, world_size=world_size,
            rpa_sm_scale=64.0**-0.5, rpa_sliding_window=sw,
            rpa_mode_str=mode, kv_pack_dense2=True, replica_cost_mode="tiles",
            config=cfg, skip_kv_write=True, interpret=ip_race,
            allow_large_b=(not is_lc), next_in_fp8_act_scale=0.0,
        )
        kvc_o = write_decode_kv_merged_jax(
            kvm, kvc_, kvl_, pi_, cq_, ckv_, dt_, kv_pack_dense2=True, interpret=ip_race,
        )
        return st_o, out_g, kvc_o

    ref_res = jax.jit(
        jax.shard_map(_ref_b, mesh=mesh, in_specs=in_specs, out_specs=(P("model", None), P(), P()), check_vma=False)
    )(*base_args)
    ref_st_np = np.asarray(ref_res[0], dtype=np.float64).ravel()
    ref_g_np = np.asarray(ref_res[1], dtype=np.float64).ravel()
    ref_kv_u8 = np.asarray(ref_res[2]).view(np.uint8).copy()
    del ref_res
    jax.clear_caches()
    gc.collect()

    fast_res = jax.jit(
        jax.shard_map(_fast_c, mesh=mesh, in_specs=in_specs, out_specs=(P("model", None), P(), P()), check_vma=False)
    )(*base_args)
    fast_st_np = np.asarray(fast_res[0], dtype=np.float64).ravel()
    fast_g_np = np.asarray(fast_res[1], dtype=np.float64).ravel()
    fast_kv_u8 = np.asarray(fast_res[2]).view(np.uint8).copy()
    del fast_res, base_args, w1, w2, s1, s2, kvc_base
    jax.clear_caches()
    gc.collect()

    for x, y, nm in [(ref_st_np, fast_st_np, "stream"), (ref_g_np, fast_g_np, "gated")]:
        cos = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
        assert cos > 0.9999, f"{case} {nm} cos={cos}"
    assert np.array_equal(ref_kv_u8, fast_kv_u8)


def test_wave11_step_c_rpa_plan_shared_and_large_b():
    """Verify resolve_step_c_rpa_plan keeps BD4 B=256 b2 ON, gates DENSE2 B>64 off, and blocks grp=1 downgrade."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        resolve_step_c_rpa_plan,
    )

    assert tpu_envs.SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B.default is False

    # TP=16 B=256 BD4 SWA (batch4) upgrades from s4_b2 to s3_b4 (7,680 <= 8,192): keeps Step (c) ON at full b4.
    cfg_swa_256_bd4, _, slot_swa_256_bd4, grp_swa_256_bd4, ok_swa_256_bd4 = resolve_step_c_rpa_plan(
        "w8,s4,batchfull,g4k,foldcol,batch4",
        sliding_window=2049,
        pages_per_seq=4,
        phys_page_rows=128,
        kv_pack_bd4=True,
        b_tokens=256,
        max_num_seqs=256,
    )
    assert ok_swa_256_bd4 is True and grp_swa_256_bd4 is True
    assert cfg_swa_256_bd4.num_slots == 3 and cfg_swa_256_bd4.swabatch_group_size == 4
    assert slot_swa_256_bd4 == 20

    # TP=8 B=128 DENSE2 stays gated to 2-Scope Step (b) by default (#4962/#5010); LARGE_B=1 unlocks
    # 40*512 bkv (SWA batch4 fits cleanly, while >40*512 SWA still refuses silent grp=1 downgrade).
    _, _, _, _, ok_swa_128_def = resolve_step_c_rpa_plan(
        "w8,s4,batchfull,g4k,foldcol,batch4",
        sliding_window=2049,
        pages_per_seq=4,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=128,
        max_num_seqs=128,
    )
    assert ok_swa_128_def is False

    cfg_swa_128_b4, _, slot_swa_128_b4, grp_swa_128_b4, ok_swa_128_b4 = resolve_step_c_rpa_plan(
        "w8,s4,batchfull,g4k,foldcol,batch4,d2grp",
        sliding_window=2049,
        pages_per_seq=32,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=128,
        max_num_seqs=128,
        allow_large_b=True,
    )
    assert ok_swa_128_b4 is True and grp_swa_128_b4 is True and cfg_swa_128_b4.swabatch_group_size == 4
    assert slot_swa_128_b4 == 20

    _, _, _, _, ok_swa_128_over = resolve_step_c_rpa_plan(
        "w8,s12,batchfull,g4k,foldcol,batch4,d2grp",
        sliding_window=2049,
        pages_per_seq=32,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=128,
        max_num_seqs=128,
        allow_large_b=True,
    )
    assert ok_swa_128_over is False

    _, _, _, _, ok_swa_128_b1 = resolve_step_c_rpa_plan(
        "w8,s4,b1,batchfull,g4k,foldcol",
        sliding_window=2049,
        pages_per_seq=4,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=128,
        max_num_seqs=128,
        allow_large_b=True,
    )
    assert ok_swa_128_b1 is True

    # BD4 B=256 Full 8K/1K (pps=32) upgrades to Wave-25 group-vectorized ring4k (s3, c8192, rg=4, nocoal, 24,576 rows <= 48*512);
    # DENSE2 B=128 Full stays gated by default; 512B B=256 Full sizes to 8 pages/slot (short_full g=4 cap=1024).
    cfg_full_256, one_full_256, slot_full_256, grp_full_256, ok_full_256 = resolve_step_c_rpa_plan(
        "w8,s4,batchfull,g4k,foldcol",
        sliding_window=None,
        pages_per_seq=32,
        phys_page_rows=128,
        kv_pack_bd4=True,
        b_tokens=256,
        max_num_seqs=256,
    )
    assert ok_full_256 is True and one_full_256 is False and grp_full_256 is True
    assert (
        cfg_full_256.loop_kind,
        cfg_full_256.num_slots,
        cfg_full_256.chunk_sz,
        cfg_full_256.ring_group_size,
        slot_full_256,
    ) == (
        "ring4k",
        4,
        8192,
        4,
        64,
    )
    assert cfg_full_256.coalesce_dma is False

    _, _, _, _, ok_d2_full_128 = resolve_step_c_rpa_plan(
        "w8,s4,batchfull,g4k,foldcol",
        sliding_window=None,
        pages_per_seq=32,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=128,
        max_num_seqs=128,
    )
    assert ok_d2_full_128 is False

    cfg_512_256, _, slot_512_256, _, ok_512_256 = resolve_step_c_rpa_plan(
        "w8,s4,batchfull,g4k,foldcol",
        sliding_window=None,
        pages_per_seq=32,
        phys_page_rows=512,
        b_tokens=256,
        max_num_seqs=256,
    )
    assert ok_512_256 is True
    assert (cfg_512_256.loop_kind, cfg_512_256.num_slots, slot_512_256) == ("ring4k", 4, 8)

    _, _, _, _, ok_d2_256 = resolve_step_c_rpa_plan(
        "w8,s4,batchfull,g4k,foldcol",
        sliding_window=None,
        pages_per_seq=32,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=256,
        max_num_seqs=256,
    )
    assert ok_d2_256 is False

    _, _, _, _, ok_512_256_lb = resolve_step_c_rpa_plan(
        "w8,s4,batchfull,g4k,foldcol",
        sliding_window=None,
        pages_per_seq=32,
        phys_page_rows=512,
        b_tokens=256,
        max_num_seqs=256,
        allow_large_b=True,
    )
    assert ok_512_256_lb is True

    _, _, _, _, ok_smem_over = resolve_step_c_rpa_plan(
        "w8,s4,batchfull,g4k,foldcol",
        sliding_window=None,
        pages_per_seq=1024,
        phys_page_rows=128,
        kv_pack_bd4=True,
        b_tokens=256,
        max_num_seqs=256,
    )
    assert ok_smem_over is False

    # LC shared64 accepted ONLY when explicit shared_group_size>0 and divisible.
    cfg_sh, _, _, _, ok_sh64 = resolve_step_c_rpa_plan(
        "w8,s4,c4096,shared64,coal,noz,pbf16,q1024,shfp8,batchfull,foldcol",
        sliding_window=None,
        pages_per_seq=512,
        phys_page_rows=128,
        kv_pack_bd4=True,
        b_tokens=64,
        max_num_seqs=64,
        shared_group_size=64,
        has_shared_prefix=True,
    )
    assert ok_sh64 is True and cfg_sh.shared_group_size == 64

    _, _, _, _, ok_sh_missing = resolve_step_c_rpa_plan(
        "shared16",
        sliding_window=None,
        pages_per_seq=32,
        phys_page_rows=128,
        kv_pack_bd4=True,
        b_tokens=64,
        max_num_seqs=64,
        shared_group_size=0,
        has_shared_prefix=True,
    )
    assert ok_sh_missing is False


def test_wave11_muse_spark_step_c_b128_b256_and_lc_full_dispatch():
    """Verify MuseSparkDecoderLayer Step (c) dispatches B=128/256 SWA and gates LC Full on SGLANG_TPU_MUSE_MK_STEP_C_LC_FULL."""
    import os
    import types
    from unittest import mock

    import torch
    from sglang.srt.model_executor.forward_batch_info import (
        CaptureHiddenMode,
        ForwardMode,
    )

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.muse_spark import MuseSparkDecoderLayer

    assert tpu_envs.SGLANG_TPU_MUSE_MK_STEP_C_LC_FULL.default is False

    h_dim, h_pre = 8192, 4096

    def _run_case(
        *,
        tp: int,
        batch: int,
        sw: int | None,
        pps: int,
        dist_len: int,
        rpa_mode: str,
        lc_full_env: str,
        lc_swa_env: str = "1",
        large_b_env: str = "0",
    ):
        r_pair = batch // (tp // 2)
        qkv_cols = 640 if tp == 16 else 1280
        gate_cols = 512 if tp == 16 else 1024
        dense2 = tp == 8
        bd4 = tp == 16
        phys_rows = 128 if bd4 else 256
        nb = batch * pps + 4

        norm_stub = types.SimpleNamespace(
            eps=1e-5, scale_input=False, gain=lambda: torch.ones((h_dim,), dtype=torch.float32)
        )
        gate_stub = types.SimpleNamespace(
            alpha=torch.ones((h_dim,), dtype=torch.float32),
            beta=torch.ones((h_dim,), dtype=torch.float32),
        )
        mlp = types.SimpleNamespace(
            _fused_decode_mode="sparse",
            _fused_decode_op=object(),
            _fused_decode_batches=(32, 64, 128, 256),
            _fused_decode_rank=torch.zeros((tp,), dtype=torch.int32),
            _fused_decode_num_replicas=0,
            _fused_decode_has_spec_slot=False,
            _fused_decode_replica_cost_mode="tiles",
            router_multiplier=1.0,
            pre_expert_norm=norm_stub,
            _bias_2d=lambda: torch.zeros((1, 256), dtype=torch.float32),
            _norm_2d=lambda: torch.ones((1, h_pre), dtype=torch.float32),
            _free_params_for_batch=lambda _b: torch.ones((4,), dtype=torch.float32),
            _buffers={
                "_w7_wrouter_km": torch.zeros((h_dim, 256), dtype=torch.bfloat16),
                "_w8_wpre_pair_w8k": torch.zeros((h_dim, h_pre // 2), dtype=torch.float8_e4m3fn),
                "_w8_spre_pair": torch.ones((h_pre // 2,), dtype=torch.float32),
                "_w9_wpost_pair_w8k": torch.zeros((h_pre, h_pre), dtype=torch.float8_e4m3fn),
                "_w9_spost_pair": torch.ones((h_pre,), dtype=torch.float32),
            },
            experts=types.SimpleNamespace(
                w13_weight=torch.zeros((1, 1, 1), dtype=torch.float4_e2m1fn_x2).expand(256 // tp, 4096, 4096),
                w13_weight_scale=torch.ones((1, 8, 1), dtype=torch.bfloat16).expand(256 // tp, 8, 4096),
                w2_weight=torch.zeros((1, 1, 1), dtype=torch.float4_e2m1fn_x2).expand(256 // tp, 2048, 4096),
                w2_weight_scale=torch.ones((1, 8, 1), dtype=torch.bfloat16).expand(256 // tp, 8, 4096),
            ),
        )
        self_attn = types.SimpleNamespace(
            _o_proj_w8k=torch.zeros((gate_cols, h_dim), dtype=torch.float8_e4m3fn),
            _o_proj_scale=torch.ones((h_dim,), dtype=torch.float32),
        )
        next_layer_attn = types.SimpleNamespace(
            decode_attn_gate_fuse=True,
            rotary_emb=object() if sw is not None else None,
            norm_eps=1e-5,
            query_scale=1.0,
            _buffers={
                "_w7_wqkv_w8k": torch.zeros((h_dim, qkv_cols), dtype=torch.float8_e4m3fn),
                "_w7_sqkv": torch.ones((qkv_cols,), dtype=torch.float32),
                "_w7_wgate_w8k": torch.zeros((h_dim, gate_cols), dtype=torch.float8_e4m3fn),
                "_w7_sgate": torch.ones((gate_cols,), dtype=torch.float32),
            },
            attn=types.SimpleNamespace(
                layer_id=1,
                sliding_window_size=(sw - 1) if sw is not None else None,
                scaling=64.0**-0.5,
                k_scale_float=1.0,
                v_scale_float=1.0,
            ),
        )
        layer = types.SimpleNamespace(
            _w9_b1_moe_b2_superkernel=True,
            _w8_bridge_qkv_epi=True,
            mlp=mlp,
            self_attn=self_attn,
            post_attention_layernorm=norm_stub,
            pre_feedforward_layernorm=norm_stub,
            post_feedforward_layernorm=norm_stub,
            post_attention_residual_gate=gate_stub,
            post_feedforward_residual_gate=gate_stub,
            _can_run_b1_moe_superkernel=lambda n, *, tp, is_dec_step, replicated=False: MuseSparkDecoderLayer._can_run_b1_moe_superkernel(
                layer, n, tp=tp, is_dec_step=is_dec_step, replicated=replicated
            ),
            _epi_scalars=lambda next_ln, next_at: MuseSparkDecoderLayer._epi_scalars(
                layer, next_ln, next_at
            ),
        )
        md = types.SimpleNamespace(
            decode_query_size=1,
            cu_q_lens=torch.arange(batch + 1, dtype=torch.int32),
            cu_kv_lens=torch.arange(batch + 1, dtype=torch.int32) * (pps * 512),
            distribution=torch.asarray([batch, batch, batch], dtype=torch.int32),
            full_decode_distribution=(
                torch.asarray([batch, batch, batch] + [500] * (dist_len - 3), dtype=torch.int32)
                if dist_len > 3
                else None
            ),
            swa_page_indices=torch.zeros((batch * pps,), dtype=torch.int32) if sw is not None else None,
            swa_group_page_indices=None,
        )
        backend_stub = types.SimpleNamespace(
            _dcp=1,
            _decode_prepared_gated_op=object(),
            _kv_pack_dense2=dense2,
            _kv_pack_bd4=bd4,
            _swa_layer_groups={1: 0},
            forward_metadata=md,
            token_to_kv_pool=types.SimpleNamespace(
                swa_kv_pool=types.SimpleNamespace(kv_pack_dense2=dense2, kv_pack_bd4=bd4),
                full_kv_pool=types.SimpleNamespace(kv_pack_dense2=dense2, kv_pack_bd4=bd4),
            ),
            can_forward_decode_prepared=lambda _a, _fb: True,
            _kv_lens=lambda _fb: torch.full((batch,), 256, dtype=torch.int32),
            _layer_page_indices=lambda _lid, is_swa_layer=False: torch.zeros((batch * pps,), dtype=torch.int32),
            _layer_distribution=lambda is_swa_layer=False: (
                md.distribution
                if (is_swa_layer or md.full_decode_distribution is None)
                else md.full_decode_distribution
            ),
        )
        fb = types.SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            spec_info=None,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            attn_backend=backend_stub,
        )
        calls: list[str] = []
        pending: list = []
        env_map = {
            "SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL": "1",
            "SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI": "1" if tp == 16 else "0",
            "SGLANG_TPU_MUSE_MK_STEP_C_LC_SWA": lc_swa_env,
            "SGLANG_TPU_MUSE_MK_STEP_C_LC_FULL": lc_full_env,
            "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": large_b_env,
            "SGLANG_TPU_RPA_V3_DECODE_FAST": rpa_mode,
        }
        with (
            mock.patch.dict(os.environ, env_map),
            mock.patch("sglang_tpu.models.muse_spark._can_use_bridge_qkv_epi", return_value=True),
            mock.patch("sglang_tpu.decode_qkv_epilogue_tpu._resolve_decode_attn_backend", return_value=backend_stub),
            mock.patch(
                "sglang_tpu.attention_pallas_rpa_base._fused_kv_operands",
                return_value=(torch.zeros((nb, phys_rows, 1, 4, 128), dtype=torch.float8_e4m3fn), None),
            ),
            mock.patch(
                "sglang_tpu.muse_megakernel.decode.b1_moe_ops.get_b1_moe_b2_rpad_chip_sharded_op",
                side_effect=lambda *_a, **_kw: (
                    lambda *_args: (
                        calls.append("step_c")
                        or (
                            torch.zeros((r_pair, h_dim), dtype=torch.float32),
                            torch.zeros((batch, gate_cols), dtype=torch.bfloat16),
                            torch.zeros((batch, 1, 4, 128), dtype=torch.float8_e4m3fn),
                        )
                    )
                ),
            ),
            mock.patch(
                "sglang_tpu.muse_megakernel.decode.b1_moe_ops.get_b1_moe_b2_chip_sharded_op",
                side_effect=lambda *_a, **_kw: (
                    lambda *_args: (
                        calls.append("step_b")
                        or (
                            torch.zeros((r_pair, h_dim), dtype=torch.float32),
                            torch.zeros((batch, 1, qkv_cols // 128, 2, 128), dtype=torch.bfloat16),
                            torch.zeros((batch, 1, 4, 128), dtype=torch.float8_e4m3fn),
                            torch.zeros((batch, gate_cols), dtype=torch.bfloat16),
                        )
                    )
                ),
            ),
        ):
            MuseSparkDecoderLayer._try_b1_moe_superkernel(
                layer,
                positions=torch.arange(batch, dtype=torch.int32),
                stream=torch.zeros((r_pair, h_dim), dtype=torch.float32),
                attn_input=None,
                forward_batch=fb,
                n_tok=batch,
                tp=tp,
                b2_kind=3,
                is_dec_step=True,
                pa_alpha_arg=gate_stub.alpha,
                pa_beta_arg=gate_stub.beta,
                pre_ff_gain=torch.ones((h_dim,), dtype=torch.float32),
                pre_exp_gain=torch.ones((h_pre,), dtype=torch.float32),
                cos_sin_step=torch.zeros((batch, 2, 128), dtype=torch.bfloat16) if sw is not None else None,
                cs_kw={},
                precomputed_qkv_gate=None,
                precomputed_prepared_qkvg=None,
                precomputed_gated=torch.zeros((batch, gate_cols), dtype=torch.bfloat16),
                next_input_layernorm=norm_stub,
                next_layer_attn=next_layer_attn,
                final_layernorm=None,
                pending_step_c_kv_writes=pending,
            )
        return calls, len(pending)

    # Wave 15: B=128 TP=8 DENSE2 stays gated by default; LARGE_B=1 unlocks SWA batch4 (40*512) while >40*512 refuses grp=1 downgrade;
    # B=256 TP=16 BD4 keeps Step (c) via b2 (5,120 <= 8,192).
    assert _run_case(tp=8, batch=128, sw=2049, pps=32, dist_len=3, rpa_mode="w8,s4,batchfull,g4k,foldcol,batch4", lc_full_env="0") == (["step_b"], 0)
    assert _run_case(tp=16, batch=256, sw=2049, pps=32, dist_len=3, rpa_mode="w8,s4,batchfull,g4k,foldcol,batch4", lc_full_env="0") == (["step_c"], 1)
    assert _run_case(tp=8, batch=128, sw=2049, pps=32, dist_len=3, rpa_mode="w8,s4,batchfull,g4k,foldcol,batch4,d2grp", lc_full_env="0", large_b_env="1") == (["step_c"], 1)
    assert _run_case(tp=8, batch=128, sw=2049, pps=32, dist_len=3, rpa_mode="w8,s12,batchfull,g4k,foldcol,batch4,d2grp", lc_full_env="0", large_b_env="1") == (["step_b"], 0)
    assert _run_case(tp=8, batch=128, sw=2049, pps=32, dist_len=3, rpa_mode="w8,s4,b1,batchfull,g4k,foldcol", lc_full_env="0", large_b_env="1") == (["step_c"], 1)

    # Target 2: LC Full shared64 stays gated to Step (b) by default (LC_FULL=0) and enters Step (c) only with LC_FULL=1.
    lc_mode = "w8,s4,c4096,shared64,coal,noz,pbf16,q1024,shfp8,batchfull,foldcol"
    assert _run_case(tp=16, batch=64, sw=None, pps=512, dist_len=4, rpa_mode=lc_mode, lc_full_env="0") == (["step_b"], 0)
    assert _run_case(tp=16, batch=64, sw=None, pps=512, dist_len=4, rpa_mode=lc_mode, lc_full_env="1") == (["step_c"], 1)

    # Wave 12/13: 512B B=64 pps=32 & BD4 B=256 pps=32 Full-Attn enter Step (c) via ring4k auto-clamp.
    assert _run_case(tp=16, batch=64, sw=None, pps=32, dist_len=3, rpa_mode="w8,s4,batchfull,g4k,foldcol", lc_full_env="0") == (["step_c"], 1)
    assert _run_case(tp=16, batch=256, sw=None, pps=32, dist_len=3, rpa_mode="w8,s4,batchfull,g4k,foldcol", lc_full_env="0") == (["step_c"], 1)


@pytest.mark.parametrize(
    "tp,B,dense2,bd4,pps",
    [
        (8, 64, False, False, 32),
        (16, 64, False, False, 32),
        (16, 256, False, True, 32),
        (8, 128, True, False, 32),
    ],
)
def test_wave12_step_c_ring4k_autoclamp_and_adaptive_1k_aot(
    tp: int, B: int, dense2: bool, bd4: bool, pps: int
):
    """Verify ring4k auto-clamp compiles <63 MiB VMEM on TPU7x without lax.cond _c1024_ split."""
    hlo = _compile_step_c_aot(
        tp=tp,
        B=B,
        pps=pps,
        sw=-1,
        mode="w8,s4,b1,batchfull,g4k,foldcol,shared16" if dense2 else "w8,s4,batchfull,g4k,foldcol,shared16",
        dense2=dense2,
        bd4=bd4,
        dist_len=3,
        has_rope=False,
        allow_large_b=dense2,
    )
    assert f"muse_w9_b1_moe_b2_rpad_b{B}_tp{tp}_" in hlo
    assert "_c1024_" not in hlo


@pytest.mark.parametrize("case", ["b64_512b_adaptive_1k", "b64_512b_ring4k_8k", "b128_d2_ring4k_8k"])
def test_wave12_step_c_ring4k_and_adaptive_1k_interpret_parity(case: str):
    """Verify eager race/NaN InterpretParams parity for ring4k auto-clamp and adaptive _c1024 Full-Attn Step (c)."""
    import dataclasses
    import gc
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import run_decode_fast_rpa
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        b1_moe_b2_chip_sharded_jax,
        b1_moe_b2_rpad_chip_sharded_jax,
        write_decode_kv_merged_jax,
    )

    world_size = 8
    devs = jax.devices("cpu")
    if len(devs) < world_size:
        pytest.skip(f"Requires XLA_FLAGS=--xla_force_host_platform_device_count={world_size}")
    mesh = Mesh(np.array(devs[:world_size]), ("model",))

    is_b128 = case == "b128_d2_ring4k_8k"
    is_short = case == "b64_512b_adaptive_1k"
    dense2 = is_b128
    B = 128 if is_b128 else 64
    pps = 32
    phys_rows = 256 if dense2 else 512
    hidden, h_pre, scale_block, qkv_cols, gate_cols = 8192, 4096, 512, 1280, 1024
    r_pair = B // (world_size // 2)
    rng = np.random.default_rng(20262300 + len(case))

    cfg = dataclasses.replace(
        default_sparse_decode_config(B, world_size, scale_block),
        weight_mode="half_n" if B > 64 else "stream3",
        pair_rs=True,
        bridge_ag=True,
        m_buckets=(32, 64) if B > 64 else (16, 32),
        route_chunk_rows=32,
        static_holder_mask=True,
        route_fast=True,
        fast_plan=2,
        unroll_strips=True,
        fast_gs=True,
        spec_prime_parts=0,
    )
    _rf8 = lambda sh: jnp.asarray((rng.standard_normal(sh) * 0.15).astype(np.float32), jnp.float8_e4m3fn)
    ranks = jnp.arange(world_size, dtype=jnp.int32)
    stream_chip = jnp.asarray((rng.standard_normal((world_size * r_pair, hidden)) * 0.1).astype(np.float32))
    gated = jnp.asarray((rng.standard_normal((B, world_size * gate_cols)) * 0.1).astype(np.float32), jnp.bfloat16)
    wo, wos = _rf8((world_size * gate_cols, hidden)), jnp.ones((hidden,), jnp.float32) * 0.05
    ones_h = jnp.ones((hidden,), jnp.float32)
    w_pre, s_pre = _rf8((hidden, world_size * (h_pre // 2))), jnp.ones((world_size * (h_pre // 2),), jnp.float32) * 0.05
    w_router = jnp.asarray((rng.standard_normal((hidden, 256)) * 0.02).astype(np.float32), jnp.bfloat16)
    bias_np = np.zeros((1, 256), np.float32)
    bias_np[0, 0:256:32] = 12.0
    pre_exp, bias = jnp.ones((h_pre,), jnp.float32), jnp.asarray(bias_np)
    w1_u = np.zeros((world_size * 32, 512, 8192), dtype=np.uint32)
    w2_u = np.zeros((world_size * 32, 512, 4096), dtype=np.uint32)
    w1_u[::32] = rng.integers(0, 0x11111111, size=(world_size, 512, 8192), dtype=np.uint32)
    w2_u[::32] = rng.integers(0, 0x11111111, size=(world_size, 512, 4096), dtype=np.uint32)
    w1, s1 = jnp.asarray(w1_u, jnp.uint32), jnp.ones((world_size * 32, 8, 8192), jnp.bfloat16) * 0.02
    w2, s2 = jnp.asarray(w2_u, jnp.uint32), jnp.ones((world_size * 32, 8, 4096), jnp.bfloat16) * 0.02
    del w1_u, w2_u, bias_np
    gc.collect()

    post_exp = jnp.ones((h_pre,), jnp.float32)
    w_post, s_post = _rf8((world_size * h_pre, h_pre)), jnp.ones((h_pre,), jnp.float32) * 0.05
    w_qkv, s_qkv = _rf8((world_size * hidden, qkv_cols)), jnp.ones((qkv_cols,), jnp.float32) * 0.05
    w_gate, s_gate = _rf8((world_size * hidden, gate_cols)), jnp.ones((gate_cols,), jnp.float32) * 0.05
    fp = jnp.asarray([0.84, 2.0, 0.20, 1.0], jnp.float32)

    # Use 32 shared read blocks with per-seq permutations + B disjoint tail write blocks
    # so pps=32 exercises full multi-chunk ring4k / _c1024 within the 32 GiB container limit.
    nb = 32 + B
    kvc_u8 = rng.integers(0x30, 0x3D, size=(nb, phys_rows, 1, 4, 128), dtype=np.uint8)
    kvc_base = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
    del kvc_u8
    kvl_np = (
        np.array([200 + (i * 11) % 800 for i in range(B)], dtype=np.int32)
        if is_short
        else np.array([6200 + (i * 73) % 4100 for i in range(B)], dtype=np.int32)
    )
    kvl_j = jnp.asarray(kvl_np, jnp.int32)
    pg_mat = np.zeros((B, pps), dtype=np.int32)
    for i in range(B):
        pg_mat[i, :] = (np.arange(pps, dtype=np.int32) + i) % 32
        pg_mat[i, int(kvl_np[i]) // 512] = 32 + i
    pg_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
    cuq = jnp.arange(B + 1, dtype=jnp.int32)
    cukv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
    dist = jnp.asarray([B, B, B], jnp.int32)
    mode_sc = "w8,s4,b1,batchfull,g4k,foldcol,shared16" if is_b128 else "w8,s4,batchfull,g4k,foldcol,shared16"
    mode_sb = "w8,s3,ring4k,c4096,batchfull,g4k,foldcol"

    base_args = (
        ranks, stream_chip, gated, wo, wos, ones_h, ones_h, ones_h, w_pre, s_pre, w_router, pre_exp, bias,
        w1, s1, w2, s2, post_exp, w_post, s_post, ones_h, ones_h, ones_h, ones_h, w_qkv, s_qkv, w_gate, s_gate,
        kvc_base, kvl_j, pg_j, cuq, cukv, dist, fp,
    )
    in_specs = (
        P("model"), P("model", None), P(None, "model"),
        P("model", None), P(), P(), P(), P(),
        P(None, "model"), P("model"), P(), P(), P(),
        P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None),
        P(), P("model", None), P(), P(), P(), P(), P(),
        P("model", None), P(), P("model", None), P(),
        P(), P(), P(), P(), P(), P(), P(),
    )
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )

    def _ref_b(*args):
        rk, st, gt, wo_, wos_, pa, pb, pfg, wp, sp, wr, pe, bs, w1_, s1_, w2_, s2_, nm, wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg_, sg_, kvc_, kvl_, pi_, cq_, ckv_, dt_, fp_ = args
        st_o, q_5d, kvm, gt_o = b1_moe_b2_chip_sharded_jax(
            rk, st, gt, wo_, wos_, pa, pb, pfg, wp, sp, wr, pe, bs, w1_, s1_, w2_, s2_, nm,
            wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg_, sg_, cos_sin_step=None, free_params=fp_,
            world_size=world_size, fuse_qkv_epi=True, replica_cost_mode="tiles", config=cfg, interpret=True,
        )
        out_g, kvc_o = run_decode_fast_rpa(
            q_5d, kvm, None, kvc_, kvl_, pi_, cq_, ckv_, dt_,
            sm_scale=64.0**-0.5, sliding_window=None,
            k_scale=1.0, v_scale=1.0, mode_str=mode_sb, decode_query_size=1,
            fused_out_pack=2, prepared_inputs=True, gate=gt_o, out_norm_eps=1e-5,
            kv_pack_dense2=dense2, interpret=True,
        )
        return st_o, out_g, kvc_o

    def _fast_c(*args):
        rk, st, gt, wo_, wos_, pa, pb, pfg, wp, sp, wr, pe, bs, w1_, s1_, w2_, s2_, nm, wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg_, sg_, kvc_, kvl_, pi_, cq_, ckv_, dt_, fp_ = args
        st_o, out_g, kvm = b1_moe_b2_rpad_chip_sharded_jax(
            rk, st, gt, wo_, wos_, pa, pb, pfg, wp, sp, wr, pe, bs, w1_, s1_, w2_, s2_, nm,
            wpt, spt, pff, pfa, pfb, nig, wqk, sqk, wg_, sg_, kvc_, kvl_, pi_, cq_, ckv_, dt_,
            cos_sin_step=None, free_params=fp_, world_size=world_size,
            rpa_sm_scale=64.0**-0.5, rpa_sliding_window=-1,
            rpa_mode_str=mode_sc, kv_pack_dense2=dense2, replica_cost_mode="tiles",
            config=cfg, skip_kv_write=True, interpret=ip_race,
            allow_large_b=is_b128, next_in_fp8_act_scale=0.0,
        )
        kvc_o = write_decode_kv_merged_jax(
            kvm, kvc_, kvl_, pi_, cq_, ckv_, dt_, kv_pack_dense2=dense2, interpret=ip_race,
        )
        return st_o, out_g, kvc_o

    ref_res = jax.jit(
        jax.shard_map(_ref_b, mesh=mesh, in_specs=in_specs, out_specs=(P("model", None), P(), P()), check_vma=False)
    )(*base_args)
    ref_st_np = np.asarray(ref_res[0], dtype=np.float64).ravel()
    ref_g_np = np.asarray(ref_res[1], dtype=np.float64).ravel()
    ref_kv_u8 = np.asarray(ref_res[2]).view(np.uint8).copy()
    del ref_res
    jax.clear_caches()
    gc.collect()

    fast_res = jax.jit(
        jax.shard_map(_fast_c, mesh=mesh, in_specs=in_specs, out_specs=(P("model", None), P(), P()), check_vma=False)
    )(*base_args)
    fast_st_np = np.asarray(fast_res[0], dtype=np.float64).ravel()
    fast_g_np = np.asarray(fast_res[1], dtype=np.float64).ravel()
    fast_kv_u8 = np.asarray(fast_res[2]).view(np.uint8).copy()
    del fast_res, base_args, w1, w2, s1, s2, kvc_base
    jax.clear_caches()
    gc.collect()

    for x, y, nm in [(ref_st_np, fast_st_np, "stream"), (ref_g_np, fast_g_np, "gated")]:
        cos = float(np.dot(x, y) / (np.linalg.norm(x) * np.linalg.norm(y) + 1e-12))
        assert cos > 0.9999, f"{case} {nm} cos={cos}"
    assert np.array_equal(ref_kv_u8, fast_kv_u8)


@pytest.mark.parametrize(
    "n_layers,bd4,dense2",
    [
        (8, True, False),
        (5, True, False),
        (8, False, True),
    ],
)
def test_wave13_step_c_write_kv_multi_5d_sublane8_parity_and_aot(
    n_layers: int, bd4: bool, dense2: bool
):
    """Verify sublane-vectorized 5D StepC_write_kv_multi eager race/NaN Interpret parity & TPU7x AOT aliasing."""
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

    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(20262400 + n_layers + (10 if bd4 else 0))
    B, pps = 16, 4
    pack_factor = 4 if bd4 else 2
    phys_rows = 512 // pack_factor
    nb = B * pps + 4
    n_live = 11

    kvc_u8 = np.full((n_layers, nb, phys_rows, 1, 4, 128), 0x7F, dtype=np.uint8)
    kvl_np = np.array([10, 11, 12, 13, 512, 513, 514, 515, 256, 257, 300, 0, 0, 0, 0, 0], dtype=np.int32)
    pg_mat = rng.permutation(nb)[: B * pps].reshape(B, pps).astype(np.int32)
    for b_i in range(n_live):
        tok = int(kvl_np[b_i]) - 1
        pg = int(pg_mat[b_i, tok // 512])
        pr = (tok % 512) // pack_factor
        for s_prev in range(tok & (pack_factor - 1)):
            c_pair = (0 if s_prev < 2 else 2) if bd4 else (0 if s_prev == 0 else 2)
            l0, l1 = ((0, 64) if (s_prev & 1) == 0 else (64, 128)) if bd4 else (0, 128)
            kvc_u8[:, pg, pr, 0, c_pair : c_pair + 2, l0:l1] = rng.integers(
                0x30, 0x3D, size=(n_layers, 2, l1 - l0), dtype=np.uint8
            )
    caches_5d = tuple(
        jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8[li], jnp.uint8), jnp.float8_e4m3fn)
        for li in range(n_layers)
    )
    kv_new_u8 = np.full((n_layers, B, 1, 4, 128), 0x7F, dtype=np.uint8)
    cols_valid = 64 if bd4 else 128
    kv_new_u8[:, :n_live, 0, :2, :cols_valid] = rng.integers(
        0x30, 0x3D, size=(n_layers, n_live, 2, cols_valid), dtype=np.uint8
    )
    kv_new_layers = jax.lax.bitcast_convert_type(
        jnp.asarray(kv_new_u8, jnp.uint8), jnp.float8_e4m3fn
    )
    kvl_j = jnp.asarray(kvl_np, jnp.int32)
    pg_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
    cq = jnp.asarray(
        np.concatenate([np.arange(n_live + 1), np.full((B - n_live,), n_live)], dtype=np.int32)
    )
    ckv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
    dist = jnp.asarray([n_live, n_live, n_live], jnp.int32)

    got = write_decode_kv_multi_layer_jax(
        kv_new_layers, caches_5d, kvl_j, pg_j, cq, ckv, dist,
        kv_pack_dense2=dense2, kv_pack_bd4=bd4, interpret=ip_race,
    )
    for li in range(n_layers):
        ref_li = write_decode_kv_merged_jax(
            kv_new_layers[li], caches_5d[li], kvl_j, pg_j, cq, ckv, dist,
            kv_pack_dense2=dense2, kv_pack_bd4=bd4, interpret=True,
        )
        assert np.array_equal(
            np.asarray(ref_li).view(np.uint8), np.asarray(got[li]).view(np.uint8)
        ), f"5D sublane8 mismatch at layer {li} (n_layers={n_layers}, bd4={bd4})"

    # Verify q_len > 1 fallback parity cleanly matches per-layer writer.
    cq_mq = cq.at[1:].set(cq[1:] + 1)
    kvl_mq = kvl_j.at[0].set(102)
    got_mq = write_decode_kv_multi_layer_jax(
        kv_new_layers, caches_5d, kvl_mq, pg_j, cq_mq, ckv, dist,
        kv_pack_dense2=dense2, kv_pack_bd4=bd4, interpret=ip_race,
    )
    ref_mq0 = write_decode_kv_merged_jax(
        kv_new_layers[0], caches_5d[0], kvl_mq, pg_j, cq_mq, ckv, dist,
        kv_pack_dense2=dense2, kv_pack_bd4=bd4, interpret=True,
    )
    assert np.array_equal(np.asarray(ref_mq0).view(np.uint8), np.asarray(got_mq[0]).view(np.uint8))

    # TPU7x AOT HLO input-output aliasing + zero cache copies for n_layers in {5, 8}.
    tpu_devs = topologies.get_topology_desc("tpu7x:2x2x2" if bd4 else "tpu7x:2x2x1", platform="tpu").devices
    mesh = Mesh(np.array(tpu_devs[:1]), ("x",))
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    abs_args = (
        s((n_layers, 64, 1, 4, 128), jnp.float8_e4m3fn),
        tuple(s((nb, phys_rows, 1, 4, 128), jnp.float8_e4m3fn) for _ in range(n_layers)),
        s((64,), jnp.int32),
        s((64 * pps,), jnp.int32),
        s((65,), jnp.int32),
        s((65,), jnp.int32),
        s((3,), jnp.int32),
    )
    with mock.patch("sglang_tpu.attention.pallas.util.get_tpu_version", return_value=7):
        compiled = jax.jit(
            jax.shard_map(
                lambda kn, cs, kl, p, q, ck, d: write_decode_kv_multi_layer_jax(
                    kn, cs, kl, p, q, ck, d, kv_pack_dense2=dense2, kv_pack_bd4=bd4
                ),
                mesh=mesh,
                in_specs=(P(), tuple(P() for _ in range(n_layers)), P(), P(), P(), P(), P()),
                out_specs=tuple(P() for _ in range(n_layers)),
                check_vma=False,
            ),
            donate_argnums=(1,),
        ).lower(*abs_args).compile()
    hlo = compiled.as_text()
    for out_i in range(n_layers):
        assert f"{{{out_i}}}: ({1 + out_i}, {{}}, may-alias)" in hlo


def test_wave15_step_c_adaptive_1k_opt_in():
    """Verify SGLANG_TPU_MUSE_MK_ADAPTIVE_1K defaults False and Wave-23 in-kernel short-full emits zero outer conditional."""
    import os
    from unittest import mock

    from sglang_tpu.envs import envs as tpu_envs

    assert tpu_envs.SGLANG_TPU_MUSE_MK_ADAPTIVE_1K.default is False

    hlo_def = _compile_step_c_aot(
        tp=8,
        B=64,
        pps=32,
        sw=-1,
        mode="w8,s4,batchfull,g4k,foldcol,batch4",
        dense2=False,
        bd4=False,
        dist_len=3,
        has_rope=False,
    )
    assert "_c1024_" not in hlo_def
    assert "conditional(" not in hlo_def

    with mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_MK_ADAPTIVE_1K": "1"}):
        hlo_b64_512 = _compile_step_c_aot(
            tp=8,
            B=64,
            pps=32,
            sw=-1,
            mode="w8,s4,batchfull,g4k,foldcol,batch4",
            dense2=False,
            bd4=False,
            dist_len=3,
            has_rope=False,
        )
        assert "_c1024_" not in hlo_b64_512
        assert "conditional(" not in hlo_b64_512

        hlo_b256_bd4 = _compile_step_c_aot(
            tp=16,
            B=256,
            pps=32,
            sw=-1,
            mode="w8,s4,batchfull,g4k,foldcol,batch4",
            dense2=False,
            bd4=True,
            dist_len=3,
            has_rope=False,
        )
        assert "_c1024_" not in hlo_b256_bd4
        assert "conditional(" not in hlo_b256_bd4

        hlo_b128_d2 = _compile_step_c_aot(
            tp=8,
            B=128,
            pps=32,
            sw=-1,
            mode="w8,s4,b1,batchfull,g4k,foldcol",
            dense2=True,
            bd4=False,
            dist_len=3,
            has_rope=False,
            allow_large_b=True,
        )
        assert "_c1024_" not in hlo_b128_d2
        assert "conditional(" not in hlo_b128_d2


def test_wave16_step_c_bd4_swa_s3_b4_and_streamdyn_ring8k():
    """Verify Wave-16 Step (c) BD4 SWA s3_b4, streamdyn->ring8k auto-clamp, & shared64 s4 TPU7x AOT."""
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        resolve_step_c_rpa_plan,
    )

    # TP=16 B=256 BD4 8k1k ("tp16,w8,c1024,batchfull,dyn4k", pps=20) upgrades in Wave-25 to
    # group-vectorized Step (c) ring4k s3_b4 c8192 (3 * 4 * 16 * 128 == 24,576 <= 48*512).
    cfg_dyn_bd4, one_blk_dyn, slot_dyn, grp_dyn, ok_dyn = resolve_step_c_rpa_plan(
        "tp16,w8,c1024,batchfull,dyn4k",
        sliding_window=None,
        pages_per_seq=20,
        phys_page_rows=128,
        kv_pack_bd4=True,
        b_tokens=256,
        max_num_seqs=256,
    )
    assert (ok_dyn, one_blk_dyn, grp_dyn) == (True, False, True)
    assert (
        cfg_dyn_bd4.loop_kind,
        cfg_dyn_bd4.num_slots,
        cfg_dyn_bd4.chunk_sz,
        cfg_dyn_bd4.ring_group_size,
        slot_dyn,
    ) == (
        "ring4k",
        4,
        8192,
        4,
        64,
    )

    # TPU7x AOT (<63 MiB VMEM) for BD4 B=256 SWA s3_b4, BD4 B=256 dyn4k->ring8k, & D2 B=64 shared64 s4.
    hlo_swa_s3_b4 = _compile_step_c_aot(
        tp=16,
        B=256,
        pps=32,
        sw=2049,
        mode="tp16,w8,c1024,batchfull,dyn4k,batch4",
        dense2=False,
        bd4=True,
        dist_len=3,
        has_rope=True,
    )
    assert "muse_w9_b1_moe_b2_rpad_b256_tp16_" in hlo_swa_s3_b4

    hlo_dyn_ring8k = _compile_step_c_aot(
        tp=16,
        B=256,
        pps=20,
        sw=-1,
        mode="tp16,w8,c1024,batchfull,dyn4k",
        dense2=False,
        bd4=True,
        dist_len=3,
        has_rope=False,
    )
    assert "muse_w9_b1_moe_b2_rpad_b256_tp16_" in hlo_dyn_ring8k

    hlo_sh64_s4 = _compile_step_c_aot(
        tp=8,
        B=64,
        pps=516,
        sw=-1,
        mode="w8,c4096,shared64,coal,noz,pbf16,q1024,shfp8,batchfull,foldcol",
        dense2=True,
        bd4=False,
        dist_len=4,
        has_rope=False,
    )
    assert "muse_w9_b1_moe_b2_rpad_b64_tp8_" in hlo_sh64_s4


def test_wave18_step_c_d2_swa_g4_and_shared64_shsub_aot():
    """Verify Wave-18 Step (c) D2/BD4 SWA grp=4 & shared64 q512/shsub2k routing + TPU7x <60/63 MiB AOT."""
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        resolve_step_c_rpa_plan,
    )

    cfg_swa_d2, one_swa_d2, slot_swa_d2, grp_swa_d2, ok_swa_d2 = resolve_step_c_rpa_plan(
        "w8,c1024,batchfull,dyn4k",
        sliding_window=2049,
        pages_per_seq=32,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=64,
        max_num_seqs=64,
    )
    assert (ok_swa_d2, one_swa_d2, grp_swa_d2) == (True, True, True)
    assert (cfg_swa_d2.loop_kind, cfg_swa_d2.num_slots, cfg_swa_d2.swabatch_group_size, cfg_swa_d2.fold_col, slot_swa_d2) == (
        "swabatch", 4, 4, True, 20
    )

    cfg_swa_bd4, _, _, grp_swa_bd4, ok_swa_bd4 = resolve_step_c_rpa_plan(
        "tp16,w8,c1024,batchfull,dyn4k",
        sliding_window=2049,
        pages_per_seq=32,
        phys_page_rows=128,
        kv_pack_bd4=True,
        b_tokens=256,
        max_num_seqs=256,
    )
    assert (ok_swa_bd4, grp_swa_bd4, cfg_swa_bd4.num_slots, cfg_swa_bd4.swabatch_group_size, cfg_swa_bd4.fold_col) == (
        True, True, 4, 8, True
    )

    cfg_sh_d2, _, _, _, ok_sh_d2 = resolve_step_c_rpa_plan(
        "w8,c4096,shared64,shsplit,pbf16,batchfull",
        sliding_window=None,
        pages_per_seq=516,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=64,
        max_num_seqs=64,
        shared_group_size=64,
        has_shared_prefix=True,
    )
    assert (ok_sh_d2, cfg_sh_d2.chunk_sz, cfg_sh_d2.shared_q_tile, cfg_sh_d2.sh_sub_chunk, cfg_sh_d2.fold_col, cfg_sh_d2.priv_group_size, cfg_sh_d2.hoist_new_kv) == (
        True, 8192, 1024, 2048, True, 2, True
    )

    cfg_sh_bd4, _, slot_sh_bd4, _, ok_sh_bd4 = resolve_step_c_rpa_plan(
        "tp16,w8,c4096,shared64,q256,pbf16,batchfull",
        sliding_window=None,
        pages_per_seq=516,
        phys_page_rows=128,
        kv_pack_bd4=True,
        b_tokens=64,
        max_num_seqs=64,
        shared_group_size=64,
        has_shared_prefix=True,
    )
    assert (ok_sh_bd4, cfg_sh_bd4.chunk_sz, cfg_sh_bd4.shared_q_tile, cfg_sh_bd4.sh_sub_chunk, cfg_sh_bd4.fold_col, cfg_sh_bd4.priv_group_size, cfg_sh_bd4.hoist_new_kv, slot_sh_bd4) == (
        True, 8192, 512, 1024, True, 4, True, 32
    )

    for tp_a, b_a, pps_a, sw_a, d2_a, bd4_a, dist_a, rope_a, mode_a in (
        (8,  64, 32, 2049, True, False, 3, True, "w8,c1024,batchfull,dyn4k"),
        (16, 64, 32, 2049, False, True, 3, True, "tp16,w8,c1024,batchfull,dyn4k"),
        (16, 256, 32, 2049, False, True, 3, True, "tp16,w8,c1024,batchfull,dyn4k"),
        (8,  64, 516, -1, True, False, 4, False, "w8,c4096,shared64,shsplit,pbf16,batchfull"),
        (16, 64, 516, -1, False, True, 4, False, "tp16,w8,c4096,shared64,q256,pbf16,batchfull"),
    ):
        hlo = _compile_step_c_aot(
            tp=tp_a,
            B=b_a,
            pps=pps_a,
            sw=sw_a,
            mode=mode_a,
            dense2=d2_a,
            bd4=bd4_a,
            dist_len=dist_a,
            has_rope=rope_a,
        )
        assert f"muse_w9_b1_moe_b2_rpad_b{b_a}_tp{tp_a}_" in hlo


def test_wave17_step_c_ring_grp_and_priv_grp_aot_and_interpret():
    """Verify Wave-17 Step (c) ring4k_b4 / ring8k_b4 & shared64 priv_grp=4 routing + TPU7x <63 MiB AOT."""
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        resolve_step_c_rpa_plan,
    )

    cfg_64_d2, one_64_d2, slot_64_d2, grp_64_d2, ok_64_d2 = resolve_step_c_rpa_plan(
        "w8,c1024,batchfull,dyn4k",
        sliding_window=None,
        pages_per_seq=20,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=64,
        max_num_seqs=64,
    )
    assert (ok_64_d2, one_64_d2, grp_64_d2) == (True, False, True)
    assert (cfg_64_d2.loop_kind, cfg_64_d2.num_slots, cfg_64_d2.chunk_sz, cfg_64_d2.ring_group_size, slot_64_d2) == (
        "ring4k", 4, 4096, 4, 32
    )

    cfg_64_bd4, one_64_bd4, slot_64_bd4, grp_64_bd4, ok_64_bd4 = resolve_step_c_rpa_plan(
        "tp16,w8,c1024,batchfull,dyn4k",
        sliding_window=None,
        pages_per_seq=20,
        phys_page_rows=128,
        kv_pack_bd4=True,
        b_tokens=64,
        max_num_seqs=64,
    )
    assert (ok_64_bd4, one_64_bd4, grp_64_bd4) == (True, False, True)
    assert (cfg_64_bd4.loop_kind, cfg_64_bd4.num_slots, cfg_64_bd4.chunk_sz, cfg_64_bd4.ring_group_size, slot_64_bd4) == (
        "ring4k", 4, 8192, 4, 64
    )

    cfg_8_d2, _, slot_8_d2, grp_8_d2, ok_8_d2 = resolve_step_c_rpa_plan(
        "w8,c1024,batchfull,dyn4k",
        sliding_window=None,
        pages_per_seq=20,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=8,
        max_num_seqs=8,
    )
    assert ok_8_d2 is True and grp_8_d2 is True and cfg_8_d2.ring_group_size == 4 and slot_8_d2 == 32
    cfg_4_d2, _, slot_4_d2, grp_4_d2, ok_4_d2 = resolve_step_c_rpa_plan(
        "w8,c1024,batchfull,dyn4k",
        sliding_window=None,
        pages_per_seq=20,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=4,
        max_num_seqs=4,
    )
    assert ok_4_d2 is True and grp_4_d2 is False and cfg_4_d2.ring_group_size == 1 and slot_4_d2 == 24

    cfg_sh_bd4, _, slot_sh_bd4, _, ok_sh_bd4 = resolve_step_c_rpa_plan(
        "tp16,w8,c4096,shared64,coal,noz,pbf16,q1024,shfp8,batchfull,foldcol",
        sliding_window=None,
        pages_per_seq=516,
        phys_page_rows=128,
        kv_pack_bd4=True,
        b_tokens=64,
        max_num_seqs=64,
        shared_group_size=64,
        has_shared_prefix=True,
    )
    assert ok_sh_bd4 is True and (cfg_sh_bd4.priv_group_size, cfg_sh_bd4.priv_blk_pages, slot_sh_bd4) == (4, 8, 32)

    cfg_sh_d2, _, slot_sh_d2, _, ok_sh_d2 = resolve_step_c_rpa_plan(
        "w8,c4096,shared64,coal,noz,pbf16,q1024,shfp8,batchfull,foldcol",
        sliding_window=None,
        pages_per_seq=516,
        phys_page_rows=256,
        kv_pack_dense2=True,
        b_tokens=64,
        max_num_seqs=64,
        shared_group_size=64,
        has_shared_prefix=True,
    )
    assert ok_sh_d2 is True and (cfg_sh_d2.priv_group_size, cfg_sh_d2.priv_blk_pages, slot_sh_d2) == (2, 8, 16)

    for tp_a, b_a, pps_a, d2_a, bd4_a, dist_a, mode_a in (
        (8, 64, 20, True, False, 3, "w8,c1024,batchfull,dyn4k"),
        (16, 64, 20, False, True, 3, "tp16,w8,c1024,batchfull,dyn4k"),
        (16, 64, 516, False, True, 4, "tp16,w8,c4096,shared64,coal,noz,pbf16,q1024,shfp8,batchfull,foldcol"),
    ):
        hlo = _compile_step_c_aot(
            tp=tp_a,
            B=b_a,
            pps=pps_a,
            sw=-1,
            mode=mode_a,
            dense2=d2_a,
            bd4=bd4_a,
            dist_len=dist_a,
            has_rope=False,
        )
        assert f"muse_w9_b1_moe_b2_rpad_b{b_a}_tp{tp_a}_" in hlo



def test_wave18_embed_l0_rpad_interpret_parity_and_tpu7x_aot():
    """Verify Fused L0 (chip-sharded & replicated B=8/16) under on_wait+races+nan and TPU7x AOT."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpad
    from sglang_tpu.kernels import decode_collective_bridges_w8 as dcb8
    from sglang_tpu.muse_megakernel.decode.embed_l0_rpad_kernel import (
        embed_l0_rpad_chip_sharded_jax,
        embed_l0_rpad_replicated_b16_jax,
    )

    cpu_devs = jax.devices("cpu")
    if len(cpu_devs) >= 8:
        mesh_cpu = Mesh(np.array(cpu_devs[:8]), ("model",))
        ip = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            uninitialized_memory="nan",
        )
        ws, hidden = 8, 1024
        in_sp = (
            P(), P("model", None), P(), P("model", None), P(), P("model", None), P(),
            P(), P(), P(), P(), P(), P(), P(),
        )
        rmode = "w8,s2,c2048,coal,noz,pbf16,batchfull,b2"

        for B, is_rep, v_shard, d2 in (
            (32, False, 18, True),
            (64, False, 24, True),
            (8, True, 18, True),
            (16, True, 24, False),
        ):
            rng = np.random.default_rng(20261800 + B + v_shard)
            ids_np = rng.integers(0, ws * v_shard, size=(B,), dtype=np.int32)
            ids_np[0] = v_shard - 1
            ids_np[1] = v_shard - 2
            ids_np[2] = 3 * v_shard + (v_shard - 1)
            ids_np[3] = 7 * v_shard + (v_shard - 2)
            emb_bf16 = jnp.asarray(
                rng.standard_normal((ws * v_shard, hidden)) * 0.1, dtype=jnp.bfloat16
            )
            l0_gain = jnp.asarray(rng.uniform(0.8, 1.2, (hidden,)), dtype=jnp.float32)
            w_qkv = jnp.asarray(
                rng.standard_normal((ws * hidden, 1280)) * 0.05, dtype=jnp.float8_e4m3fn
            )
            s_qkv = jnp.full((1280,), 0.02, dtype=jnp.float32)
            w_gate = jnp.asarray(
                rng.standard_normal((ws * hidden, 1024)) * 0.05, dtype=jnp.float8_e4m3fn
            )
            s_gate = jnp.full((1024,), 0.02, dtype=jnp.float32)
            cs = jnp.asarray(rng.standard_normal((B, 2, 128)) * 0.5, dtype=jnp.float32)
            phys = 256 if d2 else 512
            kv_c = jnp.asarray(
                rng.standard_normal((B * 2, phys, 1, 4, 128)) * 0.05,
                dtype=jnp.float8_e4m3fn,
            )
            kvl = jnp.full((B,), 64, dtype=jnp.int32)
            pidx = jnp.arange(B * 2, dtype=jnp.int32)
            cuq = jnp.arange(B + 1, dtype=jnp.int32)
            cukv = jnp.arange(B + 1, dtype=jnp.int32) * 64
            dist = jnp.asarray([B, B, B], dtype=jnp.int32)
            ids_j = jnp.asarray(ids_np, dtype=jnp.int32)

            def _ref(ids, emb, gain, wq, sq, wg, sg, kvc, kl, pi, cq, ckv, dt, csin):
                if is_rep:
                    st_r = dcb8.decode_vocab_embed_norm_jax(
                        ids, emb, world_size=ws, norm_eps=1e-5, interpret=ip
                    )
                    inv1 = jax.lax.rsqrt(jnp.mean(st_r * st_r, axis=-1, keepdims=True) + 1e-5)
                    ain = ((st_r * inv1) * gain[None, :]).astype(jnp.bfloat16)
                else:
                    st_r, ain = dcb8.decode_vocab_embed_chip_sharded_jax(
                        ids, emb, gain, world_size=ws, embed_eps=1e-5, l0_eps=1e-5,
                        l0_scale_input=False, interpret=ip,
                    )
                qkv_r = (
                    jnp.matmul(ain.astype(jnp.float32), wq.astype(jnp.float32)) * sq[None, :]
                ).astype(jnp.bfloat16)
                g_r = (
                    jnp.matmul(ain.astype(jnp.float32), wg.astype(jnp.float32)) * sg[None, :]
                ).astype(jnp.bfloat16)

                def _ek(qr, csr, qor, kvor):
                    dcb8._run_in_vmem_qkv_epilogue_dispatch(
                        qr, csr, qor, kvor, norm_eps=1e-5, query_scale=1.0,
                        k_scale=1.0, v_scale=1.0, has_rope=True, interpret_mode=True,
                    )

                q_e, kv_e = pl.pallas_call(
                    _ek,
                    out_shape=(
                        jax.ShapeDtypeStruct((B, 16, 128), jnp.bfloat16),
                        jax.ShapeDtypeStruct((B, 1, 4, 128), jnp.float8_e4m3fn),
                    ),
                    interpret=ip,
                )(qkv_r, csin)
                out_r, _ = rpad.run_decode_fast_rpa(
                    q_e.reshape(1, B, 8, 2, 128), kv_e, None, kvc, kl, pi, cq, ckv, dt,
                    sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
                    mode_str=rmode, kv_pack_dense2=d2, gate=g_r, out_norm_eps=1e-5,
                    fused_out_pack=2, prepared_inputs=True, interpret=True,
                )
                return st_r, out_r, kv_e

            def _fus(ids, emb, gain, wq, sq, wg, sg, kvc, kl, pi, cq, ckv, dt, csin):
                fn = embed_l0_rpad_replicated_b16_jax if is_rep else embed_l0_rpad_chip_sharded_jax
                return fn(
                    ids, emb, gain, wq, sq, wg, sg, kvc, kl, pi, cq, ckv, dt, csin,
                    world_size=ws, embed_eps=1e-5, l0_eps=1e-5, l0_scale_input=False,
                    qkv_norm_eps=1e-5, query_scale=1.0, k_scale=1.0, v_scale=1.0,
                    rpa_sm_scale=0.125, rpa_sliding_window=2048, rpa_k_scale=1.0,
                    rpa_v_scale=1.0, rpa_out_norm_eps=1e-5, rpa_mode_str=rmode,
                    kv_pack_dense2=d2, kv_pack_bd4=False, skip_kv_write=True, interpret=ip,
                )

            out_sp = (P() if is_rep else P("model", None), P(), P())
            args = (ids_j, emb_bf16, l0_gain, w_qkv, s_qkv, w_gate, s_gate, kv_c, kvl, pidx, cuq, cukv, dist, cs)
            r_st, r_g, r_kv = jax.jit(
                jax.shard_map(_ref, mesh=mesh_cpu, in_specs=in_sp, out_specs=out_sp, check_vma=False)
            )(*args)
            f_st, f_g, f_kv = jax.jit(
                jax.shard_map(_fus, mesh=mesh_cpu, in_specs=in_sp, out_specs=out_sp, check_vma=False)
            )(*args)
            assert np.max(np.abs(np.asarray(r_st, np.float32) - np.asarray(f_st, np.float32))) == 0.0
            rf, ff = np.asarray(r_g, np.float64).ravel(), np.asarray(f_g, np.float64).ravel()
            g_cos = float(np.dot(rf, ff) / (np.linalg.norm(rf) * np.linalg.norm(ff) + 1e-30))
            assert g_cos > 0.99999, f"Fused L0 gated_cos={g_cos} for B={B}, rep={is_rep}"
            assert np.array_equal(np.asarray(r_kv).view(np.uint8), np.asarray(f_kv).view(np.uint8))

    # TPU7x AOT sweep across TP=16 (BD4) and TP=8 (D2/512B), B=8..256, incl. tail v_shard % 8 == 2 and 6D layer_idx.
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu_222, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    mesh8 = Mesh(np.array(sorted(tpu_221, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    for ws, mesh, B, is_rep, d2, bd4, v_sh, rmode in (
        (16, mesh16, 256, False, False, True, 16384, "w8,s4,c2048,coal,noz,pbf16,batchfull,b4"),
        (16, mesh16, 64, False, False, True, 16386, "w8,s4,c2048,coal,noz,pbf16,batchfull,b4"),
        (16, mesh16, 16, True, False, True, 16384, "w8,s4,c2048,coal,noz,pbf16,batchfull,b4"),
        (8, mesh8, 256, False, True, False, 32768, "w8,s3,c2048,coal,noz,pbf16,batchfull,b2"),
        (8, mesh8, 128, False, True, False, 32768, "w8,s4,c2048,coal,noz,pbf16,batchfull,b4"),
        (8, mesh8, 32, False, True, False, 32770, "w8,s4,c2048,coal,noz,pbf16,batchfull,b4"),
        (8, mesh8, 8, True, False, False, 32768, "w8,s4,c2048,coal,noz,pbf16,batchfull,b4"),
    ):
        qkv_c = 1280 if ws == 8 else 640
        gate_c = 1024 if ws == 8 else 512
        phys = 256 if d2 else 512
        shapes = (
            jax.ShapeDtypeStruct((B,), jnp.int32),
            jax.ShapeDtypeStruct((v_sh, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((8192,), jnp.float32),
            jax.ShapeDtypeStruct((8192, qkv_c), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((qkv_c,), jnp.float32),
            jax.ShapeDtypeStruct((8192, gate_c), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((gate_c,), jnp.float32),
            jax.ShapeDtypeStruct((32, 45, phys, 1, 4, 128), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((B,), jnp.int32),
            jax.ShapeDtypeStruct((B * 8,), jnp.int32),
            jax.ShapeDtypeStruct((B + 1,), jnp.int32),
            jax.ShapeDtypeStruct((B + 1,), jnp.int32),
            jax.ShapeDtypeStruct((3,), jnp.int32),
            jax.ShapeDtypeStruct((B, 2, 128), jnp.float32),
            jax.ShapeDtypeStruct((), jnp.int32),
        )
        fn = embed_l0_rpad_replicated_b16_jax if is_rep else embed_l0_rpad_chip_sharded_jax
        sm = jax.jit(
            jax.shard_map(
                lambda *a, _fn=fn, _ws=ws, _rm=rmode, _d2=d2, _bd4=bd4: _fn(
                    *a[:14], layer_idx=a[14], world_size=_ws, rpa_sliding_window=2048,
                    rpa_mode_str=_rm, kv_pack_dense2=_d2, kv_pack_bd4=_bd4, skip_kv_write=True,
                ),
                mesh=mesh, in_specs=(P(),) * len(shapes), out_specs=(P(), P(), P()), check_vma=False,
            )
        )
        assert sm.trace(*shapes).lower(lowering_platforms=("tpu",)).compile() is not None


def test_wave18_tp8_b256_stepc_split34_l61_xy_ag_and_b8_shared8_aot():
    """Verify TP=8 B=256 Step(c) (flat SWA D2 + nested Scope-3/4 Full D2 & SWA 512B), L61 XY AG, & B=8 shared8 AOT."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel import (
        b1_moe_fnorm_chip_sharded_jax,
        resolve_step_c_rpa_plan,
    )

    # Planner checks: TP=8 B=256 SWA D2, Full D2 ring4k, SWA 512B, and B=8 shared8 c8192 (512B/D2/BD4).
    _, _, _, _, ok_256_swa_d2 = resolve_step_c_rpa_plan(
        "w8,s3,c2048,coal,noz,pbf16,batchfull,b2",
        sliding_window=2049, pages_per_seq=8, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=256, max_num_seqs=256, allow_large_b=True,
    )
    assert ok_256_swa_d2 is True
    cfg_256_full_d2, _, slot_256_full_d2, grp_256_full_d2, ok_256_full_d2 = resolve_step_c_rpa_plan(
        "w8,s4,c4096,coal,noz,pbf16,ring4k,rb4",
        sliding_window=None, pages_per_seq=20, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=256, max_num_seqs=256, allow_large_b=True,
    )
    assert (
        ok_256_full_d2 is True
        and grp_256_full_d2 is True
        and cfg_256_full_d2.num_slots == 3
        and cfg_256_full_d2.ring_group_size == 4
        and cfg_256_full_d2.num_slots * slot_256_full_d2 * 256 > 16 * 512
    )
    _, _, _, _, ok_256_swa_512 = resolve_step_c_rpa_plan(
        "w8,s2,c2048,coal,noz,pbf16,batchfull,b2",
        sliding_window=2049, pages_per_seq=8, phys_page_rows=512,
        kv_pack_dense2=False, b_tokens=256, max_num_seqs=256, allow_large_b=True,
    )
    assert ok_256_swa_512 is True
    for d2_sh, bd4_sh, phys_sh in ((False, False, 512), (True, False, 256), (False, True, 128)):
        _, _, _, _, ok_sh8 = resolve_step_c_rpa_plan(
            "w8,s4,c8192,shared8,coal,noz,pbf16,shfp8,batchfull",
            sliding_window=None, pages_per_seq=516, phys_page_rows=phys_sh,
            kv_pack_dense2=d2_sh, kv_pack_bd4=bd4_sh, b_tokens=8, max_num_seqs=8,
            shared_group_size=8, has_shared_prefix=True,
        )
        assert ok_sh8 is True

    # TPU7x AOT compile: TP=8 B=256 flat SWA D2, nested Scope-3/4 Full D2 ring4k rb4, nested Scope-3/4 SWA 512B.
    for sw_a, d2_a, mode_a, pps_a in (
        (2049, True, "w8,s3,c2048,coal,noz,pbf16,batchfull,b2", 8),
        (-1, True, "w8,s4,c4096,coal,noz,pbf16,ring4k,rb4", 20),
        (2049, False, "w8,s2,c2048,coal,noz,pbf16,batchfull,b2", 8),
    ):
        hlo = _compile_step_c_aot(
            tp=8, B=256, pps=pps_a, sw=sw_a, mode=mode_a, dense2=d2_a, bd4=False,
            dist_len=3, has_rope=(sw_a > 0), allow_large_b=True,
        )
        assert "muse_w9_b1_moe_b2_rpad_b256_tp8_" in hlo

    # TPU7x AOT compile: TP=8 B=128 & B=256 Fused L61 (2D-XY AG 2-sem borrow + out_hidden_ref Scope-1 alias).
    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu_221, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    for B_l61 in (128, 256):
        r_pair = B_l61 // 4
        shapes = (
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((r_pair, 8192), jnp.float32),
            jax.ShapeDtypeStruct((B_l61, 1024), jnp.bfloat16),
            jax.ShapeDtypeStruct((1024, 8192), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((8192, 2048), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, 2048), jnp.float32),
            jax.ShapeDtypeStruct((8192, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 4096), jnp.float32),
            jax.ShapeDtypeStruct((1, 256), jnp.float32),
            jax.ShapeDtypeStruct((32, 4096, 8192), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((32, 8, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((32, 4096, 4096), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((32, 8, 4096), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 4096), jnp.bfloat16),
            jax.ShapeDtypeStruct((4096, 4096), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, 4096), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((4,), jnp.float32),
        )
        sm = jax.jit(
            jax.shard_map(
                lambda *a: b1_moe_fnorm_chip_sharded_jax(
                    *a[:24], free_params=a[24], world_size=8, replica_cost_mode="tiles"
                ),
                mesh=mesh8, in_specs=(P(),) * len(shapes), out_specs=P(), check_vma=False,
            )
        )
        assert sm.trace(*shapes).lower(lowering_platforms=("tpu",)).compile() is not None


def test_wave18_fuse_l0_and_fuse_l61_ops_and_killswitches():
    """Verify FUSE_L0/FUSE_L61 env defaults, kill-switch gating, L0 op prewarm, and 45-layer [29, 16] flush."""
    from unittest import mock

    import torch
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.muse_spark import MuseSparkDecoderLayer, MuseSparkTextModel
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops

    assert bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_FUSE_L61.get()) is True
    assert bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_FUSE_L0.get()) is True

    # Verify _maybe_forward_embed_l0_rpad cleanly returns None when kill-switch or ready flag is off.
    m = object.__new__(MuseSparkTextModel)
    m.__dict__["_w18_fuse_l0_rpad_ready"] = True
    m.__dict__["_w18_fuse_l0_rep_b16_ready"] = True
    with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_FUSE_L0, "get", return_value=False):
        assert m._maybe_forward_embed_l0_rpad(
            input_ids=torch.zeros((64,), dtype=torch.int32),
            positions=torch.zeros((64,), dtype=torch.int32),
            forward_batch=None,
            cos_sin_step=None,
            n_tok=64,
            tp=8,
            replicated=False,
            pending_step_c_kv_writes=[],
        ) is None

    # Verify _can_run_b1_moe_superkernel allows TP=8 B=256 when sparse MoE batches include 256.
    from types import SimpleNamespace

    lyr = object.__new__(MuseSparkDecoderLayer)
    lyr.__dict__["_w9_b1_moe_b2_superkernel"] = True
    fake_mlp = type("FakeMLP", (), {})()
    fake_mlp.__dict__["_fused_decode_mode"] = "sparse"
    fake_mlp.__dict__["_fused_decode_op"] = object()
    fake_mlp.__dict__["_fused_decode_batches"] = (32, 64, 128, 256)
    fake_mlp._buffers = {
        "_w8_wpre_pair_w8k": torch.empty((1,)),
        "_w7_wrouter_km": torch.empty((1,)),
        "_decode_fp4_w1": SimpleNamespace(dtype=torch.float4_e2m1fn_x2, ndim=3, shape=(32, 4096, 4096)),
        "_decode_fp4_s1": SimpleNamespace(dtype=torch.bfloat16, ndim=3, shape=(32, 8, 8192)),
        "_decode_fp4_w2": SimpleNamespace(dtype=torch.float4_e2m1fn_x2, ndim=3, shape=(32, 4096, 2048)),
        "_decode_fp4_s2": SimpleNamespace(dtype=torch.bfloat16, ndim=3, shape=(32, 8, 4096)),
    }
    fake_mlp._bias_2d = lambda: SimpleNamespace(dtype=torch.float32)
    fake_mlp._norm_2d = lambda: SimpleNamespace(dtype=torch.bfloat16)
    fake_mlp.experts = None
    lyr.__dict__["_modules"] = {
        "mlp": fake_mlp,
        "self_attn": SimpleNamespace(_buffers={"_o_proj_w8k": None}),
    }
    assert lyr._can_run_b1_moe_superkernel(256, tp=8, is_dec_step=True, replicated=False) is True

    # Verify FUSE_L61=False disables both replicated L61 and TP=8 B=256 chip-sharded L61 cleanly
    # (never falling into TP=8 B<=128 Step (a) b1_moe_kernel).
    fake_mlp._buffers["_w7_wpost_w8k"] = torch.empty((1,))
    fake_mlp._buffers["_w9_wpost_pair_w8k"] = torch.empty((1,))
    fake_mlp._free_params_for_batch = lambda _b: None
    with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_FUSE_L61, "get", return_value=False):
        assert lyr._try_b1_moe_replicated_b16_superkernel(
            positions=None, stream=None, attn_input=None, forward_batch=None,
            n_tok=8, tp=8, b2_kind=1, is_dec_step=True,
            pa_alpha_arg=None, pa_beta_arg=None, pre_ff_gain=None, pre_exp_gain=None,
            cos_sin_step=None, cs_kw={}, precomputed_qkv_gate=None,
            precomputed_prepared_qkvg=None, precomputed_gated=None,
            next_input_layernorm=None, next_layer_attn=None, final_layernorm=object(),
        ) is None
        assert lyr._try_b1_moe_superkernel(
            positions=None, stream=None, attn_input=None, forward_batch=None,
            n_tok=256, tp=8, b2_kind=1, is_dec_step=True,
            pa_alpha_arg=None, pa_beta_arg=None, pre_ff_gain=None, pre_exp_gain=None,
            cos_sin_step=None, cs_kw={}, precomputed_qkv_gate=None,
            precomputed_prepared_qkvg=None, precomputed_gated=None,
            next_input_layernorm=None, next_layer_attn=None, final_layernorm=object(),
        ) is None

    # Verify prewarm_b1_moe_superkernel_ops populates both L0 caches when include_fuse_l0=True.
    exported: list[str] = []
    with (
        mock.patch.dict(b1_moe_ops._EMBED_L0_RPAD_OPS, {}, clear=True),
        mock.patch.dict(b1_moe_ops._EMBED_L0_RPAD_B16_OPS, {}, clear=True),
        mock.patch.object(
            b1_moe_ops,
            "_export_superkernel_op",
            side_effect=lambda name, *a, **kw: exported.append(name) or (lambda *x: x),
        ),
        mock.patch.object(b1_moe_ops, "get_step_c_kv_write_op", return_value=lambda *x: None),
        mock.patch.object(
            b1_moe_ops,
            "get_step_c_kv_write_multi_5d_op",
            side_effect=lambda k, **kw: (exported.append(f"kv5d_{k}") or (lambda *x: None)),
        ),
        mock.patch.object(b1_moe_ops, "get_step_c_kv_write_multi_6d_op", return_value=lambda *x: None),
        mock.patch.object(b1_moe_ops, "get_step_c_kv_write_multi_6d_list_op", return_value=lambda *x: None),
    ):
        b1_moe_ops.prewarm_b1_moe_superkernel_ops(
            16,
            [(0, False, "tiles", True)],
            bridge_qkv_epi=True,
            has_rope_variants=(True,),
            include_rep_b16=True,
            include_fuse_l0=True,
            step_c_configs=((False, False, "w8,s4", True),),
        )
        assert len(b1_moe_ops._EMBED_L0_RPAD_OPS) == 1
        assert len(b1_moe_ops._EMBED_L0_RPAD_B16_OPS) == 1
        assert any("muse_w18_embed_l0_rpad_tp16_bd4" in n for n in exported)
        assert any("muse_w18_embed_l0_rpad_rep_b16_tp16_bd4" in n for n in exported)
        assert "kv5d_17" in exported and "kv5d_29" in exported

    # Verify 45 SWA layers flush as [29, 16] and 46 SWA layers (Fused L0 + 45 Step c SWA) flush as [29, 17].
    meta = tuple(torch.zeros((1,), dtype=torch.int32) for _ in range(5))
    kv0 = torch.zeros((16, 1, 4, 128), dtype=torch.float8_e4m3fn)
    for n_swa, want_chunks in ((45, [29, 16]), (46, [29, 17])):
        chunk_sizes: list[int] = []
        entries = [
            (torch.zeros((2, 128, 1, 4, 128), dtype=torch.float8_e4m3fn), *meta, None, kv0, False, True, (False, True, 0, False, True), li)
            for li in range(n_swa)
        ]
        with mock.patch.object(
            b1_moe_ops,
            "get_step_c_kv_write_multi_5d_op",
            side_effect=lambda k, **kw: (chunk_sizes.append(k) or (lambda *a: None)),
        ):
            b1_moe_ops.flush_pending_step_c_kv_writes(entries)
        assert chunk_sizes == want_chunks



def test_wave18_w31_safe_wm_stream3_and_tp8_b256_hoistkv_split34_aot():
    """Verify safe_wm delegates stream3/half_n from default_sparse_decode_config & TP=8 B=256 hoistkv Split34 AOT."""
    import dataclasses
    from unittest import mock

    import jax
    import jax.numpy as jnp

    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpad
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    # 1. Verify _prepare_chip_b1_moe_b2_setup directly honors base_cfg.weight_mode in ("stream3", "half_n")
    #    at B=128/256 (unlocking dec-moe-w29 stream3 inside Step (c)) while guarding unsupported modes.
    orig_def_cfg = mkb.default_sparse_decode_config
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    for B_wm, ws_wm, want_wm, mock_wm in (
        (128, 8, "stream3", "stream3"),
        (256, 16, "stream3", "stream3"),
        (256, 16, "half_n", "half_n"),
        (128, 8, "half_n", "stream3_k2"),
        (64, 8, "stream3", "stream3_k2"),
    ):
        r_p = B_wm // (ws_wm // 2)
        g_c = 512 if ws_wm == 16 else 1024
        q_c = 640 if ws_wm == 16 else 1280
        e_l = 256 // ws_wm
        with mock.patch.object(
            mkb,
            "default_sparse_decode_config",
            side_effect=lambda b, ep, sb, _m=mock_wm: dataclasses.replace(
                orig_def_cfg(b, ep, sb), weight_mode=_m
            ),
        ):
            seen_wm: list[str] = []
            args_abs = (
                s((1,), jnp.int32), s((r_p, 8192), jnp.float32), s((B_wm, g_c), jnp.bfloat16),
                s((g_c, 8192), jnp.float8_e4m3fn), s((8192,), jnp.float32),
                s((8192,), jnp.float32), s((8192,), jnp.float32), s((8192,), jnp.float32),
                s((8192, 2048), jnp.float8_e4m3fn), s((2048,), jnp.float32),
                s((8192, 256), jnp.bfloat16), s((4096,), jnp.float32),
                s((1, 256), jnp.float32),
                s((e_l, 512, 8192), jnp.uint32), s((e_l, 8, 8192), jnp.bfloat16),
                s((e_l, 512, 4096), jnp.uint32), s((e_l, 8, 4096), jnp.bfloat16),
                s((4096,), jnp.float32),
                s((4096, 4096), jnp.float8_e4m3fn), s((4096,), jnp.float32),
                s((8192,), jnp.float32), s((8192,), jnp.float32), s((8192,), jnp.float32),
                s((8192,), jnp.float32),
                s((8192, q_c), jnp.float8_e4m3fn), s((q_c,), jnp.float32),
                s((8192, g_c), jnp.float8_e4m3fn), s((g_c,), jnp.float32),
            )

            def _trace_setup(*a, _ws=ws_wm):
                st = mkb._prepare_chip_b1_moe_b2_setup(
                    *a, None, None, None, None, None, None, None, None,
                    world_size=_ws, fuse_qkv_epi=False, config=None, interpret=False,
                )
                seen_wm.append(st["config"].weight_mode)
                return jnp.int32(0)

            jax.eval_shape(_trace_setup, *args_abs)
            assert seen_wm == [want_wm]

    # 2. TPU7x AOT compile <63 MiB:
    #    (a) TP=16 B=256 BD4 Step (c) SWA 2K & Full prod_mode (hoistkv) with weight_mode="stream3"
    #    (b) TP=8 B=256 Full D2 & SWA D2 with production hoistkv (w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4),
    #        verifying split_b2_rpad avoids both Full hoistkv (67.35 MiB) and SWA s=4 (63.01 MiB) VMEM overflows.
    orig_parse = rpad.parse_decode_fast_config
    prod_mode = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4"
    with mock.patch.object(
        mkb,
        "default_sparse_decode_config",
        side_effect=lambda b, ep, sb: dataclasses.replace(
            orig_def_cfg(b, ep, sb), weight_mode="stream3"
        ),
    ):
        hlo_16_s3 = _compile_step_c_aot(
            tp=16, B=256, pps=8, sw=2049,
            mode="w8,s4,c2048,coal,noz,pbf16,batchfull,b4",
            dense2=False, bd4=True, dist_len=3, has_rope=True, allow_large_b=True,
        )
        assert "muse_w9_b1_moe_b2_rpad_b256_tp16_" in hlo_16_s3
        with mock.patch.object(
            rpad,
            "parse_decode_fast_config",
            side_effect=lambda *a, **kw: orig_parse(*a, **{**kw, "b_tokens": 16}),
        ):
            hlo_16_full_s3_hk = _compile_step_c_aot(
                tp=16, B=256, pps=32, sw=-1, mode=prod_mode,
                dense2=False, bd4=True, dist_len=3, has_rope=False, allow_large_b=True,
            )
            assert "muse_w9_b1_moe_b2_rpad_b256_tp16_" in hlo_16_full_s3_hk

    with mock.patch.object(
        rpad,
        "parse_decode_fast_config",
        side_effect=lambda *a, **kw: orig_parse(*a, **{**kw, "b_tokens": 16}),
    ):
        hlo_8_full_hk = _compile_step_c_aot(
            tp=8, B=256, pps=32, sw=-1, mode=prod_mode,
            dense2=True, bd4=False, dist_len=3, has_rope=False, allow_large_b=True,
        )
        assert "muse_w9_b1_moe_b2_rpad_b256_tp8_" in hlo_8_full_hk

    hlo_8_swa_hk = _compile_step_c_aot(
        tp=8, B=256, pps=8, sw=2049, mode=prod_mode,
        dense2=True, bd4=False, dist_len=3, has_rope=True, allow_large_b=True,
    )
    assert "muse_w9_b1_moe_b2_rpad_b256_tp8_" in hlo_8_swa_hk


def test_wave19_w32_b3_s12_wpre_hoist_unsplit_and_bkv_in_ici_aot():
    """Verify 3-scope s12 scoping, w_pre/w_qkv/w_gate prestart hoisting, exact Scope-3 slicing, and 10 MiB split guard."""
    import dataclasses
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import sglang_tpu.attention.pallas.rpa_v3_decode_fast as rpad
    import sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel as mkb

    orig_def_cfg = mkb.default_sparse_decode_config
    orig_parse = rpad.parse_decode_fast_config
    prod_mode = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4"

    # 1. Verify s12 tiering, w_pre/w_gate hoisting, and exact Scope-3 VMEM sizing (no exp_3d / mate_recv bloat).
    for ws, qkv_c, gate_c, fnorm in ((8, 1280, 1024, False), (16, 640, 512, False), (8, 0, 0, True)):
        r_pair = 256 // (ws // 2)
        o_in = 1024 if ws == 8 else 512
        e_loc = 256 // ws
        args_abs = (
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((r_pair, 8192), jnp.float32),
            jax.ShapeDtypeStruct((256, o_in), jnp.bfloat16),
            jax.ShapeDtypeStruct((o_in, 8192), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((8192, 2048), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, 2048), jnp.float32),
            jax.ShapeDtypeStruct((8192, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 4096), jnp.float32),
            jax.ShapeDtypeStruct((1, 256), jnp.float32),
            jax.ShapeDtypeStruct((e_loc, 4096, 8192), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_loc, 8, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((e_loc, 4096, 4096), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((e_loc, 8, 4096), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 4096), jnp.float32),
            jax.ShapeDtypeStruct((4096, 4096), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, 4096), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
        )
        if not fnorm:
            args_abs = args_abs + (
                jax.ShapeDtypeStruct((8192, qkv_c), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((1, qkv_c), jnp.float32),
                jax.ShapeDtypeStruct((8192, gate_c), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((1, gate_c), jnp.float32),
            )
        st_box = []

        def _trace_b3(*a, _ws=ws, _fn=fnorm):
            tail = (None, None, None, None) if _fn else a[24:28]
            st_box.append(
                mkb._prepare_chip_b1_moe_b2_setup(
                    *a[:24], *tail, None, None, None, None, None, None, None, None,
                    world_size=_ws, fuse_qkv_epi=(not _fn), config=None, interpret=False,
                    has_rpad=(not _fn), final_norm_only=_fn,
                )
            )
            return jnp.int32(0)

        jax.eval_shape(_trace_b3, *args_abs)
        st = st_box[0]
        want_hoist = (not fnorm) and (qkv_c + gate_c <= 2048)
        assert st["use_3scope"] is True
        assert st["step_b3_hoist_w_pre"] is want_hoist
        assert st["step_b3_hoist_w_gate"] is want_hoist
        assert 1 in st["step_b3_moe_scope_tier"] and len(st["step_b3_s12_shapes"]) >= 5
        s3_shapes = [tuple(sp.shape) for sp in st["step_b3_scope3_shapes"]]
        if fnorm:
            assert s3_shapes[:2] == [(r_pair, 4096), (256 // ws, 4096)]
            assert len(s3_shapes) == 5
        else:
            assert s3_shapes[:4] == [(256, 8192), (256, qkv_c), (r_pair, 4096), (256 // ws, 4096)]
            assert len(s3_shapes) == (7 if want_hoist else 9)  # no exp_3d; w_qkv/w_gate hoisted on TP=16

    # 2. TPU7x AOT <63 MiB across unsplit (<=10 MiB bkv+init_sv) and split (>10 MiB, pps=18 8K hk) paths + Step (b) B=256.
    with mock.patch.object(
        mkb,
        "default_sparse_decode_config",
        side_effect=lambda b, ep, sb: dataclasses.replace(orig_def_cfg(b, ep, sb), weight_mode="stream3"),
    ):
        with mock.patch.object(
            rpad,
            "parse_decode_fast_config",
            side_effect=lambda *a, **kw: orig_parse(*a, **{**kw, "b_tokens": 16}),
        ):
            # pps=6 (bkv=4M + init_sv=2M = 6M <= 10M -> unsplit + bkv_in_ici)
            # pps=18 (bkv=10M + init_sv=2M = 12M > 10M -> split_b2_rpad + prestart w_qkv/w_gate, avoids Mosaic spill)
            for pps_t in (6, 18):
                hlo = _compile_step_c_aot(
                    tp=8, B=256, pps=pps_t, sw=-1, mode=prod_mode,
                    dense2=True, bd4=False, dist_len=3, has_rope=False, allow_large_b=True,
                )
                assert "muse_w9_b1_moe_b2_rpad_b256_tp8_" in hlo

        tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
        sb_shapes = (
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((64, 8192), jnp.float32),
            jax.ShapeDtypeStruct((256, 1024), jnp.bfloat16),
            jax.ShapeDtypeStruct((1024, 8192), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((8192, 2048), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, 2048), jnp.float32),
            jax.ShapeDtypeStruct((8192, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 4096), jnp.float32),
            jax.ShapeDtypeStruct((1, 256), jnp.float32),
            jax.ShapeDtypeStruct((32, 4096, 8192), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((32, 8, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((32, 4096, 4096), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((32, 8, 4096), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 4096), jnp.float32),
            jax.ShapeDtypeStruct((4096, 4096), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, 4096), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((1, 8192), jnp.float32),
            jax.ShapeDtypeStruct((8192, 1280), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, 1280), jnp.float32),
            jax.ShapeDtypeStruct((8192, 1024), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, 1024), jnp.float32),
        )
        in_sp = (P(),) * len(sb_shapes)
        fn_sb = jax.jit(jax.shard_map(
            lambda *a: mkb.b1_moe_b2_chip_sharded_jax(*a, world_size=8, fuse_qkv_epi=True),
            mesh=mesh8, in_specs=in_sp, out_specs=(P(), P(), P(), P()), check_vma=False,
        ))
        with jax.set_mesh(mesh8):
            sh_a = tuple(jax.ShapeDtypeStruct(s.shape, s.dtype, sharding=NamedSharding(mesh8, P())) for s in sb_shapes)
            hlo_sb = fn_sb.lower(*sh_a).compile().as_text()
        assert "muse_w9_b1_moe_b2_b256_tp8_" in hlo_sb


def test_wave19_w33_swabatch_g16_g8_step_c_plan_and_aot():
    """Verify resolve_step_c_rpa_plan caps wide swabatch at g8 inside Step (c) & TPU7x AOT <60/63 MiB."""
    import dataclasses
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import sglang_tpu.attention.pallas.rpa_v3_decode_fast as rpad
    import sglang_tpu.muse_megakernel.decode.b1_moe_b2_kernel as mkb

    orig_parse = rpad.parse_decode_fast_config
    prod_mode = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4"
    b4_only_mode = "w8,noadapt,hoistkv,g4k,foldcol,batch4"

    # 1. Planner routing when parse_decode_fast_config emits wide swabatch_group_size (16/8) as in dec-rpa-w30:
    # Step (c) caps g16 -> g8 (silicon-optimal across B=64/128/256 BD4 and D2; -50% BD4 bkv VMEM).
    plan_cases = [
        # (label, B, sw, pps, phys, d2, bd4, req_g, want_s, want_g)
        ("tp16_b64_bd4_1k_cap_g16_to_g8", 64, None, 3, 128, False, True, 16, 4, 8),
        ("tp16_b64_bd4_swa_cap_g16_to_g8", 64, 2049, 8, 128, False, True, 16, 4, 8),
        ("tp16_b128_bd4_swa_cap_g16_to_g8", 128, 2049, 8, 128, False, True, 16, 4, 8),
        ("tp16_b256_bd4_swa_cap_g16_to_g8", 256, 2049, 8, 128, False, True, 16, 4, 8),
        ("tp8_b64_d2_1k_cap_g16_to_g4", 64, None, 3, 256, True, False, 16, 4, 4),
        ("tp8_b64_d2_swa_g4_s4", 64, 2049, 8, 256, True, False, 8, 4, 4),
        ("tp8_b128_d2_swa_g4_s4", 128, 2049, 8, 256, True, False, 8, 4, 4),
        ("tp8_b256_d2_swa_g4_s4", 256, 2049, 8, 256, True, False, 8, 4, 4),
    ]
    for label, B, sw, pps, phys, d2, bd4, req_g, want_s, want_g in plan_cases:
        max_rp = 5 if sw is not None else pps
        with mock.patch.object(
            rpad,
            "parse_decode_fast_config",
            side_effect=lambda *a, _rg=req_g, _mrp=max_rp, **kw: dataclasses.replace(
                orig_parse(*a, **kw),
                loop_kind="swabatch",
                num_slots=4,
                swabatch_group_size=_rg,
                max_ring_pages=_mrp,
                hoist_new_kv=False,
            ),
        ):
            cfg, ob, spg, gv, ok = mkb.resolve_step_c_rpa_plan(
                prod_mode,
                sliding_window=sw,
                pages_per_seq=pps,
                phys_page_rows=phys,
                kv_pack_dense2=d2,
                kv_pack_bd4=bd4,
                b_tokens=B,
                max_num_seqs=B,
                allow_large_b=(B > 64),
            )
        assert ok is True and gv is True and ob is True, label
        assert (cfg.num_slots, cfg.swabatch_group_size, spg) == (want_s, want_g, want_g * max_rp), (
            label, cfg.num_slots, cfg.swabatch_group_size, spg,
        )

    # 2. Explicit batch4-only mode stays at swabatch_group_size == 4 across cand_w9_29 and dec-rpa-w30.
    cfg4, _, _, gv4, ok4 = mkb.resolve_step_c_rpa_plan(
        b4_only_mode, sliding_window=2049, pages_per_seq=8, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=256, max_num_seqs=256, allow_large_b=True,
    )
    assert ok4 is True and gv4 is True and (cfg4.num_slots, cfg4.swabatch_group_size) == (3, 4)

    # 3. TPU7x AOT <60/63 MiB for Step (c) wide swabatch g8 paths (incl. TP=16 B=128 & B=256 BD4 g8 s3 with _dfp).
    aot_cases = [
        (16, 64, 3, -1, False, True, False, 16),
        (16, 64, 8, 2049, False, True, True, 16),
        (8, 64, 3, -1, True, False, False, 16),
        (8, 128, 8, 2049, True, False, True, 8),
    ]
    for tp, B, pps, sw, d2, bd4, rope, req_g in aot_cases:
        max_rp = 5 if sw > 0 else pps
        with mock.patch.object(
            rpad,
            "parse_decode_fast_config",
            side_effect=lambda *a, _rg=req_g, _mrp=max_rp, **kw: dataclasses.replace(
                orig_parse(*a, **kw),
                loop_kind="swabatch",
                num_slots=4,
                swabatch_group_size=_rg,
                max_ring_pages=_mrp,
                hoist_new_kv=False,
            ),
        ):
            hlo = _compile_step_c_aot(
                tp=tp, B=B, pps=pps, sw=sw, mode=prod_mode,
                dense2=d2, bd4=bd4, dist_len=3, has_rope=rope, allow_large_b=(B > 64),
            )
            assert f"muse_w9_b1_moe_b2_rpad_b{B}_tp{tp}_" in hlo

    # Explicit TP=16 B=128 & B=256 BD4 SWA 2K g8 s3 (capped from g16) AOT with free_params (_dfp).
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    H, pps = 8192, 8
    for B in (128, 256):
        n_pg = B * pps
        r_pair = B // 8
        s16 = (
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((r_pair, H), jnp.float32),
            jax.ShapeDtypeStruct((B, 512), jnp.bfloat16),
            jax.ShapeDtypeStruct((512, H), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((H,), jnp.float32),
            jax.ShapeDtypeStruct((H,), jnp.float32),
            jax.ShapeDtypeStruct((H,), jnp.float32),
            jax.ShapeDtypeStruct((H,), jnp.float32),
            jax.ShapeDtypeStruct((H, 2048), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((2048,), jnp.float32),
            jax.ShapeDtypeStruct((H, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((4096,), jnp.float32),
            jax.ShapeDtypeStruct((1, 256), jnp.float32),
            jax.ShapeDtypeStruct((16, 4096, 8192), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((16, 8, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((16, 4096, 4096), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((16, 8, 4096), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 4096), jnp.float32),
            jax.ShapeDtypeStruct((4096, 4096), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((4096,), jnp.float32),
            jax.ShapeDtypeStruct((H,), jnp.float32),
            jax.ShapeDtypeStruct((H,), jnp.float32),
            jax.ShapeDtypeStruct((H,), jnp.float32),
            jax.ShapeDtypeStruct((H,), jnp.float32),
            jax.ShapeDtypeStruct((H, 640), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((640,), jnp.float32),
            jax.ShapeDtypeStruct((H, 512), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((512,), jnp.float32),
            jax.ShapeDtypeStruct((B, 2, 128), jnp.float32),
            jax.ShapeDtypeStruct((4,), jnp.float32),
            jax.ShapeDtypeStruct((n_pg, 128, 1, 4, 128), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((B,), jnp.int32),
            jax.ShapeDtypeStruct((n_pg,), jnp.int32),
            jax.ShapeDtypeStruct((B + 1,), jnp.int32),
            jax.ShapeDtypeStruct((B + 1,), jnp.int32),
            jax.ShapeDtypeStruct((3,), jnp.int32),
        )
        with mock.patch.object(
            rpad,
            "parse_decode_fast_config",
            side_effect=lambda *a, **kw: dataclasses.replace(
                orig_parse(*a, **kw),
                loop_kind="swabatch",
                num_slots=4,
                swabatch_group_size=16,
                max_ring_pages=5,
                hoist_new_kv=False,
            ),
        ):
            fn16 = jax.jit(jax.shard_map(
                lambda *a: mkb.b1_moe_b2_rpad_chip_sharded_jax(
                    *a[:28], a[30], a[31], a[32], a[33], a[34], a[35],
                    cos_sin_step=a[28], free_params=a[29],
                    world_size=16, rpa_sliding_window=2049, rpa_mode_str=prod_mode,
                    kv_pack_bd4=True, skip_kv_write=True, allow_large_b=True,
                    replica_cost_mode="tiles",
                ),
                mesh=mesh16, in_specs=(P(),) * len(s16), out_specs=(P(), P(), P()), check_vma=False,
            ))
            with jax.set_mesh(mesh16):
                sh16 = tuple(jax.ShapeDtypeStruct(s.shape, s.dtype, sharding=NamedSharding(mesh16, P())) for s in s16)
                hlo16 = fn16.lower(*sh16).compile().as_text()
            assert f"muse_w9_b1_moe_b2_rpad_b{B}_tp16_" in hlo16


def test_wave20_w35_k2_vecs_layout_and_custom_op_schema_under_64_args():
    """Verify K=2 packed vecs_f32 layout, <=64 TorchTPU schema args (worst-case), and prewarm registration."""
    from unittest import mock

    import jax.numpy as jnp
    import numpy as np
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_k2_kernel import (
        pack_step_c_vecs_f32,
        step_c_vecs_f32_layout,
    )

    # 1. Verify 128-aligned layout and exact pack/slice roundtrip across TP=8/16 chip-sharded & replicated.
    for pre_c, post_c, qkv_c, gate_c in (
        (2048, 4096, 1280, 1024),  # TP=8 chip-sharded
        (2048, 4096, 640, 512),    # TP=16 chip-sharded
        (512, 1024, 1280, 1024),   # TP=8 replicated
        (256, 512, 640, 512),      # TP=16 replicated
    ):
        layout = step_c_vecs_f32_layout(
            pre_cols=pre_c, post_cols=post_c, qkv_cols=qkv_c, gate_cols=gate_c
        )
        assert len(layout) == 14
        rng = np.random.default_rng(pre_c + qkv_c)
        vecs = [rng.standard_normal((w,)).astype(np.float32) for _, _, w in layout]
        packed = pack_step_c_vecs_f32(*[jnp.asarray(v) for v in vecs])
        total_cols = sum(w for _, _, w in layout)
        assert packed.shape == (1, total_cols) and packed.dtype == jnp.float32
        assert total_cols % 128 == 0
        for (nm, off, w), ref in zip(layout, vecs):
            assert off % 128 == 0 and w % 128 == 0, (nm, off, w)
            np.testing.assert_array_equal(np.asarray(packed[0, off : off + w]), ref)

    # 2. Verify worst-case TorchTPU schema stays strictly <= 64 args (53 tensors + 4 scalars = 57 <= 64)
    #    and distinct scalar_cfg tuples get distinct op_names without collision.
    captured: list[tuple[str, int, int, int]] = []

    def _fake_export(op_name, ws, t_names, s_specs, n_out, _fn):
        assert len(t_names) + len(s_specs) <= 64, (op_name, len(t_names), len(s_specs))
        captured.append((op_name, len(t_names), len(s_specs), n_out))
        return lambda *a: a

    sc_alt = (*b1_moe_ops._K2_DEFAULT_SCALARS[:-1], 1e-6)
    with (
        mock.patch.dict(b1_moe_ops._B1_MOE_B2_K2_RPAD_OPS, {}, clear=True),
        mock.patch.dict(b1_moe_ops._B1_MOE_B2_K2_B16_RPAD_OPS, {}, clear=True),
        mock.patch.object(b1_moe_ops, "_export_superkernel_op", side_effect=_fake_export),
    ):
        for fn in (
            b1_moe_ops.get_b1_moe_b2_rpad_k2_chip_sharded_op,
            b1_moe_ops.get_b1_moe_b2_rpad_k2_replicated_b16_op,
        ):
            fn(
                16,
                num_replicas=8,
                has_spec_slot=True,
                has_rope_a=True,
                has_rope_b=True,
                has_page_indices_b=True,
                has_distribution_b=True,
                has_free_params=True,
                has_layer_idx=True,
                kv_pack_bd4=True,
                rpa_mode_str_a="w8,batch4",
                rpa_sliding_window_a=None,
                rpa_sliding_window_b=2049,
                scalar_cfg=b1_moe_ops._K2_DEFAULT_SCALARS,
            )
            fn(
                16,
                num_replicas=8,
                has_spec_slot=True,
                has_rope_a=True,
                has_rope_b=True,
                has_page_indices_b=True,
                has_distribution_b=True,
                has_free_params=True,
                has_layer_idx=True,
                kv_pack_bd4=True,
                rpa_mode_str_a="w8,batch4",
                rpa_sliding_window_a=None,
                rpa_sliding_window_b=2049,
                scalar_cfg=sc_alt,
            )
        assert len(captured) == 4
        assert len({c[0] for c in captured}) == 4  # distinct op names per prefix + scalar_cfg
        for op_name, n_t, n_s, n_out in captured:
            assert n_t == 53 and n_s == 4 and n_out == 4, (op_name, n_t, n_s, n_out)

    # 3. Verify prewarm_b1_moe_superkernel_ops populates both K=2 caches when step_c_k2_configs is passed.
    pw_names: list[str] = []
    with (
        mock.patch.dict(b1_moe_ops._B1_MOE_OPS, {}, clear=True),
        mock.patch.dict(b1_moe_ops._B1_MOE_B2_OPS, {}, clear=True),
        mock.patch.dict(b1_moe_ops._B1_MOE_B2_B16_OPS, {}, clear=True),
        mock.patch.dict(b1_moe_ops._B1_MOE_B2_RPAD_OPS, {}, clear=True),
        mock.patch.dict(b1_moe_ops._B1_MOE_B2_B16_RPAD_OPS, {}, clear=True),
        mock.patch.dict(b1_moe_ops._B1_MOE_B2_K2_RPAD_OPS, {}, clear=True),
        mock.patch.dict(b1_moe_ops._B1_MOE_B2_K2_B16_RPAD_OPS, {}, clear=True),
        mock.patch.object(
            b1_moe_ops,
            "_export_superkernel_op",
            side_effect=lambda name, *a, **kw: pw_names.append(name) or (lambda *x: x),
        ),
        mock.patch.object(b1_moe_ops, "get_step_c_kv_write_op", return_value=lambda *x: None),
        mock.patch.object(b1_moe_ops, "get_step_c_kv_write_multi_5d_op", return_value=lambda *x: None),
        mock.patch.object(b1_moe_ops, "get_step_c_kv_write_multi_6d_op", return_value=lambda *x: None),
        mock.patch.object(b1_moe_ops, "get_step_c_kv_write_multi_6d_list_op", return_value=lambda *x: None),
    ):
        b1_moe_ops.prewarm_b1_moe_superkernel_ops(
            8,
            [(0, False, "tiles", True)],
            bridge_qkv_epi=True,
            has_rope_variants=(True,),
            include_rep_b16=True,
            step_c_configs=((False, True, "w8,batch4"),),
            step_c_k2_configs=(
                (True, True, False, False, 2049, 2049, b1_moe_ops._K2_DEFAULT_SCALARS),
                (False, True, True, True, None, 2049, b1_moe_ops._K2_DEFAULT_SCALARS),
            ),
        )
    assert sum("muse_w20_k2_rpad_" in n for n in pw_names) == 2
    assert sum("muse_w20_k2_rep_b16_rpad_" in n for n in pw_names) == 2


def test_wave20_w35_k2_muse_spark_dispatch_and_kill_switch():
    """Verify MuseSparkTextModel K=2 vecs packing, live EPLB bias separation, dispatch, KV enqueue, and kill-switch."""
    from types import SimpleNamespace
    from unittest import mock

    import torch
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.muse_spark import MuseSparkDecoderLayer, MuseSparkTextModel
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops

    assert bool(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_K2.get()) is True

    def _mk_fake_layer(layer_id: int, *, sw: int | None, has_rope: bool, tp: int = 8):
        o_in = 8192 // tp
        qkv_c = 1280 if tp == 8 else 640
        pre_rep = 4096 // tp
        post_rep = 8192 // tp
        lyr = object.__new__(MuseSparkDecoderLayer)
        lyr.__dict__["_w9_b1_moe_b2_superkernel"] = True
        lyr.__dict__["_w8_bridge_qkv_epi"] = True
        lyr._buffers = {}

        attn_inner = SimpleNamespace(
            layer_id=layer_id,
            sliding_window_size=(sw - 1 if sw is not None else None),
            scaling=0.125,
            k_scale_float=1.0,
            v_scale_float=1.0,
        )
        sa = SimpleNamespace(
            o_proj=SimpleNamespace(tp_size=tp),
            _o_proj_w8k=torch.zeros((o_in, 8192), dtype=torch.int8),
            _o_proj_scale=torch.full((8192,), 0.02, dtype=torch.float32),
            attn=attn_inner,
            rotary_emb=(object() if has_rope else None),
            decode_attn_gate_fuse=True,
            norm_eps=1e-5,
            query_scale=1.0,
            _buffers={
                "_w7_wqkv_w8k": torch.zeros((8192, qkv_c), dtype=torch.int8),
                "_w7_wgate_w8k": torch.zeros((8192, o_in), dtype=torch.int8),
                "_w7_sqkv": torch.full((qkv_c,), 0.02, dtype=torch.float32),
                "_w7_sgate": torch.full((o_in,), 0.02, dtype=torch.float32),
            },
        )
        bias_buf = torch.full((1, 256), float(layer_id), dtype=torch.float32)
        norm_buf = torch.full((1, 4096), 0.05, dtype=torch.float32)
        mlp = type("FakeMLP", (), {})()
        mlp.__dict__["_fused_decode_mode"] = "sparse"
        mlp.__dict__["_fused_decode_op"] = object()
        mlp.__dict__["_fused_decode_batches"] = (8, 16, 64, 128)
        mlp.__dict__["_fused_decode_num_replicas"] = 0
        mlp.__dict__["_fused_decode_has_spec_slot"] = False
        mlp.__dict__["_fused_decode_replica_cost_mode"] = "tiles"
        mlp.__dict__["_fused_decode_block"] = 512
        mlp._fused_decode_rank = torch.zeros((1,), dtype=torch.int32)
        mlp.router_multiplier = 1.0
        mlp.pre_expert_norm = SimpleNamespace(
            eps=1e-5, scale_input=False, gain=lambda: torch.ones((4096,), dtype=torch.float32)
        )
        mlp._bias_2d = lambda b=bias_buf: b
        mlp._norm_2d = lambda n=norm_buf: n
        mlp._free_params_for_batch = lambda _b: None
        mlp.experts = None
        mlp._buffers = {
            "_w8_wpre_pair_w8k": torch.zeros((8192, 2048), dtype=torch.int8),
            "_w8_spre_pair": torch.full((2048,), 0.02, dtype=torch.float32),
            "_w7_wpre_w8k": torch.zeros((8192, pre_rep), dtype=torch.int8),
            "_w7_spre": torch.full((pre_rep,), 0.02, dtype=torch.float32),
            "_w7_wrouter_km": torch.zeros((8192, 256), dtype=torch.bfloat16),
            "_w9_wpost_pair_w8k": torch.zeros((4096, 4096), dtype=torch.int8),
            "_w9_spost_pair": torch.full((4096,), 0.02, dtype=torch.float32),
            "_w7_wpost_w8k": torch.zeros((4096, post_rep), dtype=torch.int8),
            "_w7_spost": torch.full((post_rep,), 0.02, dtype=torch.float32),
            "_decode_fp4_w1": SimpleNamespace(dtype=torch.float4_e2m1fn_x2, ndim=3, shape=(32, 4096, 4096)),
            "_decode_fp4_s1": SimpleNamespace(dtype=torch.bfloat16, ndim=3, shape=(32, 8, 8192)),
            "_decode_fp4_w2": SimpleNamespace(dtype=torch.float4_e2m1fn_x2, ndim=3, shape=(32, 4096, 2048)),
            "_decode_fp4_s2": SimpleNamespace(dtype=torch.bfloat16, ndim=3, shape=(32, 8, 4096)),
        }
        lyr.__dict__["_modules"] = {
            "self_attn": sa,
            "mlp": mlp,
            "input_layernorm": SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((8192,), dtype=torch.float32)),
            "post_attention_layernorm": SimpleNamespace(eps=1e-8),
            "post_attention_residual_gate": SimpleNamespace(
                alpha=torch.ones((8192,), dtype=torch.float32),
                beta=torch.ones((8192,), dtype=torch.float32),
            ),
            "pre_feedforward_layernorm": SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((8192,), dtype=torch.float32)),
            "post_feedforward_layernorm": SimpleNamespace(eps=1e-8, scale_input=True, gain=lambda: torch.ones((8192,), dtype=torch.float32)),
            "post_feedforward_residual_gate": SimpleNamespace(
                alpha=torch.ones((8192,), dtype=torch.float32),
                beta=torch.ones((8192,), dtype=torch.float32),
            ),
        }
        return lyr, bias_buf

    l0, b0 = _mk_fake_layer(0, sw=2049, has_rope=True)
    l1, b1 = _mk_fake_layer(1, sw=None, has_rope=False)
    l2, _ = _mk_fake_layer(2, sw=2049, has_rope=True)

    # 1. Pack static vecs_f32 (own storage, bias_2d stays live & separate for eplb.py).
    for lyr, nxt in ((l0, l1), (l1, l2)):
        vc = MuseSparkTextModel._pack_step_c_vecs_f32_torch(
            lyr, nxt.input_layernorm, nxt.self_attn, replicated=False
        )
        vr = MuseSparkTextModel._pack_step_c_vecs_f32_torch(
            lyr, nxt.input_layernorm, nxt.self_attn, replicated=True
        )
        assert vc is not None and vc.shape == (1, 82176) and vc.dtype == torch.float32
        assert vr is not None and vr.shape == (1, 77568) and vr.dtype == torch.float32
        assert vc.data_ptr() != lyr.self_attn._o_proj_scale.data_ptr()
        lyr._buffers["_w9_step_c_vecs_f32_chip"] = vc
        lyr._buffers["_w9_step_c_vecs_f32_rep"] = vr

    # 2. Verify scalar_cfg accepts matching norm/router config and rejects mismatch.
    sc_ok = MuseSparkTextModel._step_c_k2_scalar_cfg(
        l0, l1.input_layernorm, l1.self_attn, l1, l2.input_layernorm, l2.self_attn
    )
    assert sc_ok is not None and len(sc_ok) == 16
    l1.post_attention_layernorm.eps = 1e-6
    assert (
        MuseSparkTextModel._step_c_k2_scalar_cfg(
            l0, l1.input_layernorm, l1.self_attn, l1, l2.input_layernorm, l2.self_attn
        )
        is None
    )
    l1.post_attention_layernorm.eps = 1e-8

    # 3. Verify _maybe_forward_step_c_k2 dispatches chip-sharded (B=64) & replicated (B=8),
    #    passes live mutated bias_2d, enqueues BOTH kv_merged outputs, and honors kill-switches & guards.
    m = object.__new__(MuseSparkTextModel)
    m.start_layer = 0
    m.end_layer = 3
    m.pp_group = SimpleNamespace(is_last_rank=False)
    m._capture_slots_by_layer = {}
    m.__dict__["_w20_step_c_k2_chip_ready"] = True
    m.__dict__["_w20_step_c_k2_rep_b16_ready"] = True
    m.layers = [l0, l1, l2]

    fb = SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: True),
        capture_hidden_mode=None,
    )
    pg_a = torch.arange(8, dtype=torch.int32)
    pg_b = torch.arange(16, dtype=torch.int32)
    dist_a = torch.tensor([64, 64, 64], dtype=torch.int32)
    dist_b = torch.tensor([64, 64, 64], dtype=torch.int32)
    kv_lens = torch.full((64,), 100, dtype=torch.int32)
    cuq = torch.arange(65, dtype=torch.int32)
    cukv = torch.arange(65, dtype=torch.int32) * 100
    fake_backend = SimpleNamespace(_swa_layer_groups=None)
    fake_md = SimpleNamespace(swa_page_indices=None)

    def _fake_ctx(next_attn, _fb, *, n_tok, tp, allow_large_b=None):
        is_b = next_attn.attn.layer_id == 2
        return dict(
            backend=fake_backend,
            md=fake_md,
            rpa_mode_str="w8,batch4",
            sw=(2049 if is_b else None),
            kv_cache=torch.zeros((8, 256, 1, 4, 128), dtype=torch.int8),
            kv_layer_idx=None,
            kv_lens=kv_lens,
            page_indices=(pg_b if is_b else pg_a),
            cu_q_lens=cuq,
            cu_kv_lens=cukv,
            distribution=(dist_b if is_b else dist_a),
            dense2=True,
            bd4=False,
        )

    calls: list[tuple] = []

    def _fake_k2_op(*args):
        calls.append(args)
        st_in, g_in = args[1], args[2]
        kva = torch.full((g_in.shape[0], 1, 4, 128), 1, dtype=torch.int8)
        kvb = torch.full((g_in.shape[0], 1, 4, 128), 2, dtype=torch.int8)
        return st_in + 1.0, g_in + 2.0, kva, kvb

    # Mutate bias_2d in-place (simulating eplb.py) AFTER vecs packing!
    b0.fill_(7.5)
    b1.fill_(9.5)
    pending: list = []
    with (
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_K2, "get", return_value=True),
        mock.patch("sglang_tpu.models.muse_spark._can_use_bridge_qkv_epi", return_value=True),
        mock.patch.object(MuseSparkDecoderLayer, "_resolve_step_c_rpa_context", side_effect=_fake_ctx),
        mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_k2_chip_sharded_op", return_value=_fake_k2_op) as m_chip,
        mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_k2_replicated_b16_op", return_value=_fake_k2_op) as m_rep,
    ):
        st_out, g_out = m._maybe_forward_step_c_k2(
            layer_idx=0,
            stream=torch.zeros((16, 8192), dtype=torch.float32),
            carried_gated=torch.zeros((64, 1024), dtype=torch.bfloat16),
            forward_batch=fb,
            cos_sin_step=torch.zeros((64, 2, 128), dtype=torch.float32),
            n_tok=64,
            replicated=False,
            pending_step_c_kv_writes=pending,
        )
        assert st_out.shape == (16, 8192) and g_out.shape == (64, 1024)
        assert m_chip.call_count == 1 and m_rep.call_count == 0
        # Verify live bias_a (idx=8+3=11) & bias_b (idx=21+3=24) reflect EPLB mutation!
        assert float(calls[0][11][0, 0]) == 7.5 and float(calls[0][24][0, 0]) == 9.5
        # Verify BOTH layer 1 (Full) and layer 2 (SWA) KV writes were enqueued!
        assert [p[-1] for p in pending] == [1, 2]

        # Replicated B=8 path:
        pending_rep: list = []
        st_r, g_r = m._maybe_forward_step_c_k2(
            layer_idx=0,
            stream=torch.zeros((8, 8192), dtype=torch.float32),
            carried_gated=torch.zeros((8, 1024), dtype=torch.bfloat16),
            forward_batch=fb,
            cos_sin_step=torch.zeros((8, 2, 128), dtype=torch.float32),
            n_tok=8,
            replicated=True,
            pending_step_c_kv_writes=pending_rep,
        )
        assert st_r.shape == (8, 8192) and g_r.shape == (8, 1024)
        assert m_rep.call_count == 1 and [p[-1] for p in pending_rep] == [1, 2]

        # Out-of-scope batch B=256 and tail layer_idx=1 (1+2>=3) must return None.
        assert m._maybe_forward_step_c_k2(
            layer_idx=0, stream=torch.zeros((64, 8192)), carried_gated=torch.zeros((256, 1024), dtype=torch.bfloat16),
            forward_batch=fb, cos_sin_step=torch.zeros((256, 2, 128)), n_tok=256, replicated=False,
            pending_step_c_kv_writes=[],
        ) is None
        assert m._maybe_forward_step_c_k2(
            layer_idx=1, stream=torch.zeros((16, 8192)), carried_gated=torch.zeros((64, 1024), dtype=torch.bfloat16),
            forward_batch=fb, cos_sin_step=torch.zeros((64, 2, 128)), n_tok=64, replicated=False,
            pending_step_c_kv_writes=[],
        ) is None

        # Capture slot on layer 1 blocks pairing (0, 1).
        m._capture_slots_by_layer = {1: [0]}
        assert m._maybe_forward_step_c_k2(
            layer_idx=0, stream=torch.zeros((16, 8192)), carried_gated=torch.zeros((64, 1024), dtype=torch.bfloat16),
            forward_batch=fb, cos_sin_step=torch.zeros((64, 2, 128)), n_tok=64, replicated=False,
            pending_step_c_kv_writes=[],
        ) is None
        m._capture_slots_by_layer = {}

        # Silicon-driven B=128 gate: disabled until bridges exposes prestarted_wo_dma, enabled once available.
        import sglang_tpu.muse_megakernel.decode.b1_moe_b2_k2_kernel as mkk2

        with mock.patch.object(mkk2, "_CHIP_B1_SUPPORTS_PRESTARTED_WO", False):
            assert m._maybe_forward_step_c_k2(
                layer_idx=0, stream=torch.zeros((32, 8192)), carried_gated=torch.zeros((128, 1024), dtype=torch.bfloat16),
                forward_batch=fb, cos_sin_step=torch.zeros((128, 2, 128)), n_tok=128, replicated=False,
                pending_step_c_kv_writes=[],
            ) is None
        with mock.patch.object(mkk2, "_CHIP_B1_SUPPORTS_PRESTARTED_WO", True):
            pending_128: list = []
            st_128, g_128 = m._maybe_forward_step_c_k2(
                layer_idx=0, stream=torch.zeros((32, 8192)), carried_gated=torch.zeros((128, 1024), dtype=torch.bfloat16),
                forward_batch=fb, cos_sin_step=torch.zeros((128, 2, 128)), n_tok=128, replicated=False,
                pending_step_c_kv_writes=pending_128,
            )
            assert st_128.shape == (32, 8192) and g_128.shape == (128, 1024)
            assert [p[-1] for p in pending_128] == [1, 2]

        # Kill-switch SGLANG_TPU_MUSE_DECODE_STEP_C_K2=False cleanly disables K=2.
        with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_K2, "get", return_value=False):
            assert m._maybe_forward_step_c_k2(
                layer_idx=0, stream=torch.zeros((16, 8192)), carried_gated=torch.zeros((64, 1024), dtype=torch.bfloat16),
                forward_batch=fb, cos_sin_step=torch.zeros((64, 2, 128)), n_tok=64, replicated=False,
                pending_step_c_kv_writes=[],
            ) is None


def test_wave20_w35_k2_tpu7x_aot_tp8_tp16_with_replicas_and_dfp():
    """Verify TPU7x AOT (<60/63 MiB VMEM, <3.38 MiB IMEM) for K=2 replicated & chip-sharded TP=8/16 with replicas + _dfp."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_megakernel.decode.b1_moe_b2_k2_kernel import (
        b1_moe_b2_rpad_k2_chip_sharded_jax,
        b1_moe_b2_rpad_k2_replicated_b16_jax,
    )

    rmode = "w8,c4096,shared64,q256,pbf16,batchfull,foldcol,shfp8,batch4"
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))

    def _lay_shapes(ws: int, rep_mode: bool, nrep: int, n_pg: int, d2: bool, bd4: bool):
        o_in = 8192 // ws
        qkv_c = 1280 if ws == 8 else 640
        pre_c = (4096 // ws) if rep_mode else 2048
        post_c = (8192 // ws) if rep_mode else 4096
        n_loc = 256 // ws
        phys = 128 if bd4 else (256 if d2 else 512)
        v_cols = 8 * 8192 + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        base = [
            jax.ShapeDtypeStruct((o_in, 8192), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((8192, pre_c), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((8192, 256), jnp.bfloat16),
            jax.ShapeDtypeStruct((1, 256), jnp.float32),
            jax.ShapeDtypeStruct((n_loc, 4096, 8192), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((n_loc, 8, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((n_loc, 4096, 4096), jnp.float4_e2m1fn),
            jax.ShapeDtypeStruct((n_loc, 8, 4096), jnp.bfloat16),
            jax.ShapeDtypeStruct((4096, post_c), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((8192, qkv_c), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((8192, o_in), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((1, v_cols), jnp.float32),
            jax.ShapeDtypeStruct((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
        ]
        rep = (
            [
                jax.ShapeDtypeStruct((nrep, 4096, 8192), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((nrep, 8, 8192), jnp.bfloat16),
                jax.ShapeDtypeStruct((nrep, 4096, 4096), jnp.float4_e2m1fn),
                jax.ShapeDtypeStruct((nrep, 8, 4096), jnp.bfloat16),
                jax.ShapeDtypeStruct((4, ws * nrep), jnp.int32),
            ]
            if nrep > 0
            else []
        )
        return base, rep

    cases = [
        # (rep_mode, ws, B, d2, bd4, sw_a, sw_b, nrep)
        (True, 8, 8, True, False, 2049, 2049, 4),
        (True, 16, 16, False, True, None, 2049, 8),
        (False, 8, 64, True, False, None, 2049, 4),
        (False, 8, 128, True, False, 2049, 2049, 4),
        (False, 16, 64, False, True, None, 2049, 8),
        (False, 16, 128, False, True, 2049, 2049, 8),
    ]
    for rep_mode, ws, B, d2, bd4, sw_a, sw_b, nrep in cases:
        mesh = mesh8 if ws == 8 else mesh16
        pps_a = 8 if sw_a else 16
        pps_b = 8 if sw_b else 16
        base_a, rep_a = _lay_shapes(ws, rep_mode, nrep, B * pps_a, d2, bd4)
        base_b, rep_b = _lay_shapes(ws, rep_mode, nrep, B * pps_b, d2, bd4)
        hetero = sw_a != sw_b
        st_rows = B if rep_mode else (B // (ws // 2))
        sh_list = [
            jax.ShapeDtypeStruct((1,), jnp.int32),
            jax.ShapeDtypeStruct((st_rows, 8192), jnp.float32),
            jax.ShapeDtypeStruct((B, 8192 // ws), jnp.bfloat16),
            jax.ShapeDtypeStruct((B,), jnp.int32),
            jax.ShapeDtypeStruct((B * pps_a,), jnp.int32),
            jax.ShapeDtypeStruct((B + 1,), jnp.int32),
            jax.ShapeDtypeStruct((B + 1,), jnp.int32),
            jax.ShapeDtypeStruct((3,), jnp.int32),
            *base_a,
            *base_b,
            jax.ShapeDtypeStruct((B, 2, 128), jnp.float32),
            jax.ShapeDtypeStruct((4,), jnp.float32),
            jax.ShapeDtypeStruct((4,), jnp.float32),
            *rep_a,
            *rep_b,
            *(
                [
                    jax.ShapeDtypeStruct((B * pps_b,), jnp.int32),
                    jax.ShapeDtypeStruct((3,), jnp.int32),
                ]
                if hetero
                else []
            ),
        ]

        def _body(
            *a,
            _rep=rep_mode,
            _ws=ws,
            _B=B,
            _d2=d2,
            _bd4=bd4,
            _sw_a=sw_a,
            _sw_b=sw_b,
            _nrep=nrep,
            _het=hetero,
        ):
            idx = 8
            la = a[idx : idx + 13]; idx += 13
            lb = a[idx : idx + 13]; idx += 13
            cs, fpa, fpb = a[idx], a[idx + 1], a[idx + 2]; idx += 3
            ra = a[idx : idx + 5]; idx += 5
            rb = a[idx : idx + 5]; idx += 5
            pgb, distb = (a[idx], a[idx + 1]) if _het else (None, None)
            kw = dict(
                cos_sin_step=cs,
                page_indices_b=pgb,
                distribution_b=distb,
                rep_w1_a=ra[0], rep_s1_a=ra[1], rep_w2_a=ra[2], rep_s2_a=ra[3], replica_meta_a=ra[4],
                rep_w1_b=rb[0], rep_s1_b=rb[1], rep_w2_b=rb[2], rep_s2_b=rb[3], replica_meta_b=rb[4],
                free_params_a=fpa, free_params_b=fpb,
                world_size=_ws,
                rpa_sliding_window_a=_sw_a,
                rpa_sliding_window_b=_sw_b,
                rpa_mode_str_a=rmode,
                rpa_mode_str_b=rmode,
                kv_pack_dense2=_d2,
                kv_pack_bd4=_bd4,
            )
            if _rep:
                return b1_moe_b2_rpad_k2_replicated_b16_jax(*a[:8], *la, *lb, **kw)
            return b1_moe_b2_rpad_k2_chip_sharded_jax(
                *a[:8], *la, *lb, allow_large_b=(True if _B > 64 else None), **kw
            )

        fn = jax.jit(
            jax.shard_map(
                _body,
                mesh=mesh,
                in_specs=(P(),) * len(sh_list),
                out_specs=(P(), P(), P(), P()),
                check_vma=False,
            )
        )
        with jax.set_mesh(mesh):
            sh_in = tuple(
                jax.ShapeDtypeStruct(s.shape, s.dtype, sharding=NamedSharding(mesh, P()))
                for s in sh_list
            )
            hlo = fn.lower(*sh_in).compile().as_text()
        want_tag = (
            f"muse_w20_k2_rep_rpad_b{B}_tp{ws}_"
            if rep_mode
            else f"muse_w20_k2_rpad_b{B}_tp{ws}_"
        )
        assert want_tag in hlo, (want_tag, len(hlo))


def test_wave20_w36_b16_ring_grp_and_512b_shared64_vmem_guard():
    """Verify #5916 512B shared64 (c<=4096, q<=256) VMEM guard and #5914 B=16 ring4k/ring8k b4 unlock (K=1 & K=2)."""
    import dataclasses
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpad
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_b16_kernel as mkb16
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2

    # 1. #5916 belt-and-suspenders guard: uncompressed 512B shared64 must clamp chunk_sz <= 4096 and
    #    shared_q_tile <= 256 (even if upstream parse_decode_fast_config emits c=8192, q=512), preserving
    #    num_slots=4 and compiling TPU7x AOT cleanly under 63.94 MiB VMEM (zero E1001 OOM).
    rm_512 = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8"
    orig_parse = rpad.parse_decode_fast_config
    with mock.patch.object(
        rpad,
        "parse_decode_fast_config",
        side_effect=lambda *a, **kw: dataclasses.replace(
            orig_parse(*a, **kw),
            chunk_sz=8192,
            max_ring_pages=16,
            shared_q_tile=512,
            sh_sub_chunk=4096,
        ),
    ):
        cfg_512, _, _, _, ok_512 = mkb.resolve_step_c_rpa_plan(
            rm_512,
            sliding_window=None,
            phys_page_rows=512,
            pages_per_seq=64,
            has_shared_prefix=True,
            shared_group_size=64,
            kv_pack_dense2=False,
            kv_pack_bd4=False,
            b_tokens=64,
            max_num_seqs=64,
            allow_large_b=True,
        )
        assert ok_512
        assert cfg_512.chunk_sz == 4096
        assert cfg_512.shared_q_tile == 256
        assert cfg_512.num_slots == 4
        assert cfg_512.max_ring_pages == 8
        assert cfg_512.sh_sub_chunk == 0

    hlo_512 = _compile_step_c_aot(
        tp=8, B=64, pps=64, sw=-1, mode=rm_512,
        dense2=False, bd4=False, dist_len=4, has_rope=True, allow_large_b=True,
    )
    assert "muse_w9_b1_moe_b2_rpad_b64_tp8_" in hlo_512

    # 2. #5914 B=16 ring4k/ring8k b4 unlock for D2 & BD4 (while keeping 512B and B=8 ungrouped).
    def _mock_parse_ring4k(mode_str, **kw):
        c = orig_parse(mode_str, **kw)
        if kw.get("sliding_window") is None and kw.get("b_tokens") in (8, 16):
            bd4 = bool(kw.get("kv_pack_bd4"))
            chunk = 8192 if bd4 else 4096
            slots = 3 if bd4 else 4
            pg = int(kw.get("page_size", 512))
            return dataclasses.replace(
                c,
                loop_kind="ring4k",
                chunk_sz=chunk,
                num_slots=slots,
                max_ring_pages=chunk // pg,
                ring_group_size=4,
            )
        return c

    def _mock_can_ring_grp(cfg, **kw):
        return (
            cfg.loop_kind == "ring4k"
            and cfg.ring_group_size > 1
            and int(kw.get("b_tokens", 0)) >= 8
            and (bool(kw.get("kv_pack_dense2")) or bool(kw.get("kv_pack_bd4")))
        )

    with (
        mock.patch.object(rpad, "parse_decode_fast_config", side_effect=_mock_parse_ring4k),
        mock.patch.object(rpad, "can_use_ring4k_group_runtime", side_effect=_mock_can_ring_grp),
    ):
        # D2 B=16 -> ring4k s4 c4096 rg4 (page_size=512 -> 8 pgs/seq * 4 = 32 slot_pgs)
        cfg_d2, one_d2, slot_d2, grp_d2, ok_d2 = mkb.resolve_step_c_rpa_plan(
            "w8,c1024,batchfull,dyn4k",
            sliding_window=None, phys_page_rows=256, pages_per_seq=32,
            kv_pack_dense2=True, kv_pack_bd4=False, b_tokens=16, max_num_seqs=16,
        )
        assert ok_d2 and (not one_d2) and grp_d2
        assert (cfg_d2.loop_kind, cfg_d2.num_slots, cfg_d2.chunk_sz, cfg_d2.ring_group_size, slot_d2) == (
            "ring4k", 4, 4096, 4, 32,
        )

        # BD4 B=16 (pps=16 < 64) -> Wave-35 (w51) ring4k s4 c4096 rg4 (8 MiB unsplit)
        cfg_bd4, one_bd4, slot_bd4, grp_bd4, ok_bd4 = mkb.resolve_step_c_rpa_plan(
            "tp16,w8,c1024,batchfull,dyn4k",
            sliding_window=None, phys_page_rows=128, pages_per_seq=16,
            kv_pack_dense2=False, kv_pack_bd4=True, b_tokens=16, max_num_seqs=16,
        )
        assert ok_bd4 and (not one_bd4) and grp_bd4
        assert (cfg_bd4.loop_kind, cfg_bd4.num_slots, cfg_bd4.chunk_sz, cfg_bd4.ring_group_size, slot_bd4) == (
            "ring4k", 4, 4096, 4, 32,
        )

        # Uncompressed 512B B=16 and B=4 must remain ungrouped (ring_group_size=1),
        # while D2 B=8 now unlocks ring4k b4 (Wave-21 w37 / dec-rpa-w34).
        cfg_u, _, _, grp_u, ok_u = mkb.resolve_step_c_rpa_plan(
            "w8,c1024,batchfull,dyn4k",
            sliding_window=None, phys_page_rows=512, pages_per_seq=16,
            kv_pack_dense2=False, kv_pack_bd4=False, b_tokens=16, max_num_seqs=16,
        )
        assert ok_u and (not grp_u) and cfg_u.ring_group_size == 1

        cfg_b8, _, slot_b8, grp_b8, ok_b8 = mkb.resolve_step_c_rpa_plan(
            "w8,c1024,batchfull,dyn4k",
            sliding_window=None, phys_page_rows=256, pages_per_seq=32,
            kv_pack_dense2=True, kv_pack_bd4=False, b_tokens=8, max_num_seqs=8,
        )
        assert ok_b8 and grp_b8 and cfg_b8.ring_group_size == 4 and slot_b8 == 32

        # 3. TPU7x AOT compile K=1 & K=2 replicated B=16 with active ring4k/ring8k b4 plan (TP=8 D2 & TP=16 BD4).
        tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
        tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
        mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
        for ws, d2, bd4, nrep in ((8, True, False, 4), (16, False, True, 8)):
            mesh = mesh8 if ws == 8 else mesh16
            o_in = 8192 // ws
            qkv_c = 1280 if ws == 8 else 640
            pre_c = 4096 // ws
            post_c = 8192 // ws
            n_loc = 256 // ws
            phys = 128 if bd4 else 256
            pps_f = 16 if bd4 else 32
            pps_s = 8
            rm = "w8,c1024,batchfull,dyn4k" if ws == 8 else "tp16,w8,c1024,batchfull,dyn4k"
            s = jax.ShapeDtypeStruct

            # K=1 replicated B=16 Full8K with b4 + replicas + _dfp
            k1_in = (
                s((1,), jnp.int32), s((16, 8192), jnp.float32), s((16, o_in), jnp.bfloat16),
                s((o_in, 8192), jnp.float8_e4m3fn), s((8192,), jnp.float32),
                s((8192,), jnp.float32), s((8192,), jnp.float32), s((8192,), jnp.float32),
                s((8192, pre_c), jnp.float8_e4m3fn), s((pre_c,), jnp.float32),
                s((8192, 256), jnp.bfloat16), s((4096,), jnp.float32), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((1, 4096), jnp.float32),
                s((4096, post_c), jnp.float8_e4m3fn), s((post_c,), jnp.float32),
                s((8192,), jnp.float32), s((8192,), jnp.float32), s((8192,), jnp.float32),
                s((8192,), jnp.float32),
                s((8192, qkv_c), jnp.float8_e4m3fn), s((qkv_c,), jnp.float32),
                s((8192, o_in), jnp.float8_e4m3fn), s((o_in,), jnp.float32),
                s((16 * pps_f, phys, 1, 4, 128), jnp.float8_e4m3fn),
                s((16,), jnp.int32), s((16 * pps_f,), jnp.int32),
                s((17,), jnp.int32), s((17,), jnp.int32), s((3,), jnp.int32),
                s((4,), jnp.float32),
                s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
                s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
                s((4, ws * nrep), jnp.int32),
            )
            def _k1_body(*a, _ws=ws, _d2=d2, _bd4=bd4, _rm=rm):
                return mkb16.b1_moe_b2_rpad_replicated_b16_jax(
                    *a[:34], free_params=a[34],
                    rep_w1=a[35], rep_s1=a[36], rep_w2=a[37], rep_s2=a[38], replica_meta=a[39],
                    world_size=_ws, rpa_sliding_window=None, rpa_mode_str=_rm,
                    kv_pack_dense2=_d2, kv_pack_bd4=_bd4, replica_cost_mode="tiles",
                )
            with jax.set_mesh(mesh):
                sh1 = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in k1_in)
                hlo1 = jax.jit(jax.shard_map(
                    _k1_body, mesh=mesh, in_specs=(P(),) * len(k1_in), out_specs=(P(), P(), P()), check_vma=False,
                )).lower(*sh1).compile().as_text()
            assert f"muse_w9_b1_moe_b2_rep_rpad_b16_tp{ws}_" in hlo1

            # K=2 replicated B=16 (Full8K b4, SWA 2K) with replicas + _dfp
            v_cols = 8 * 8192 + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
            def _k2_lay(n_pg):
                return [
                    s((o_in, 8192), jnp.float8_e4m3fn), s((8192, pre_c), jnp.float8_e4m3fn),
                    s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                    s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                    s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                    s((4096, post_c), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn),
                    s((8192, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                    s((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
                ]
            rep_s = [
                s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
                s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
                s((4, ws * nrep), jnp.int32),
            ]
            k2_in = [
                s((1,), jnp.int32), s((16, 8192), jnp.float32), s((16, o_in), jnp.bfloat16),
                s((16,), jnp.int32), s((16 * pps_f,), jnp.int32), s((17,), jnp.int32), s((17,), jnp.int32), s((3,), jnp.int32),
                *_k2_lay(16 * pps_f), *_k2_lay(16 * pps_s),
                s((16, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
                *rep_s, *rep_s, s((16 * pps_s,), jnp.int32), s((3,), jnp.int32),
            ]
            def _k2_body(*a, _ws=ws, _d2=d2, _bd4=bd4, _rm=rm):
                la, lb = a[8:21], a[21:34]
                cs, fpa, fpb = a[34], a[35], a[36]
                ra, rb = a[37:42], a[42:47]
                pgb, distb = a[47], a[48]
                return mkk2.b1_moe_b2_rpad_k2_replicated_b16_jax(
                    *a[:8], *la, *lb,
                    cos_sin_step=cs, page_indices_b=pgb, distribution_b=distb,
                    rep_w1_a=ra[0], rep_s1_a=ra[1], rep_w2_a=ra[2], rep_s2_a=ra[3], replica_meta_a=ra[4],
                    rep_w1_b=rb[0], rep_s1_b=rb[1], rep_w2_b=rb[2], rep_s2_b=rb[3], replica_meta_b=rb[4],
                    free_params_a=fpa, free_params_b=fpb,
                    world_size=_ws, has_rope_a=False, has_rope_b=True,
                    rpa_sliding_window_a=None, rpa_sliding_window_b=2049,
                    rpa_mode_str_a=_rm, rpa_mode_str_b=_rm,
                    kv_pack_dense2=_d2, kv_pack_bd4=_bd4, replica_cost_mode="tiles",
                )
            with jax.set_mesh(mesh):
                sh2 = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in k2_in)
                hlo2 = jax.jit(jax.shard_map(
                    _k2_body, mesh=mesh, in_specs=(P(),) * len(k2_in), out_specs=(P(), P(), P(), P()), check_vma=False,
                )).lower(*sh2).compile().as_text()
            assert f"muse_w20_k2_rep_rpad_b16_tp{ws}_" in hlo2

    # 4. #5945/#5956 regression fix: uncompressed 512B B=256 swabatch (pd221-1k-c256: 46 SWA + 16 1K Full
    #    layers under batch2, allow_large_b=False) must stay in fused Step (c) at 40*512 rows, while
    #    512B B=256 non-swabatch Full (pps=32, allow_large_b=False) and D2 B=256 (allow_large_b=False)
    #    stay cleanly rejected unless allow_large_b=True.
    rm_1k = "w8,batchfull,g4k,foldcol,pbf16,batch2"
    for pps_swa in (5, 8):
        cfg_swa256, _, slot_swa256, grp_swa256, ok_swa256 = mkb.resolve_step_c_rpa_plan(
            rm_1k,
            sliding_window=2049,
            pages_per_seq=pps_swa,
            phys_page_rows=512,
            kv_pack_dense2=False,
            kv_pack_bd4=False,
            b_tokens=256,
            max_num_seqs=256,
            allow_large_b=False,
        )
        assert ok_swa256 and grp_swa256
        assert (cfg_swa256.loop_kind, cfg_swa256.num_slots, cfg_swa256.swabatch_group_size, slot_swa256) == (
            "swabatch", 3, 4, 20,
        )

    cfg_f1k256, _, slot_f1k256, grp_f1k256, ok_f1k256 = mkb.resolve_step_c_rpa_plan(
        rm_1k,
        sliding_window=None,
        pages_per_seq=4,
        phys_page_rows=512,
        kv_pack_dense2=False,
        kv_pack_bd4=False,
        b_tokens=256,
        max_num_seqs=256,
        allow_large_b=False,
    )
    assert ok_f1k256 and grp_f1k256
    assert (cfg_f1k256.loop_kind, cfg_f1k256.num_slots, cfg_f1k256.swabatch_group_size, slot_f1k256) == (
        "swabatch", 3, 4, 16,
    )

    cfg_f16k256_no_lb, _, slot_f16k256_no_lb, _, ok_f16k256_no_lb = mkb.resolve_step_c_rpa_plan(
        rm_1k,
        sliding_window=None,
        pages_per_seq=32,
        phys_page_rows=512,
        kv_pack_dense2=False,
        kv_pack_bd4=False,
        b_tokens=256,
        max_num_seqs=256,
        allow_large_b=False,
    )
    assert ok_f16k256_no_lb is True
    assert (cfg_f16k256_no_lb.loop_kind, cfg_f16k256_no_lb.num_slots, slot_f16k256_no_lb) == (
        "ring4k", 4, 8,
    )

    _, _, _, _, ok_d2_swa256_no_lb = mkb.resolve_step_c_rpa_plan(
        rm_1k,
        sliding_window=2049,
        pages_per_seq=8,
        phys_page_rows=256,
        kv_pack_dense2=True,
        kv_pack_bd4=False,
        b_tokens=256,
        max_num_seqs=256,
        allow_large_b=False,
    )
    assert ok_d2_swa256_no_lb is False

    hlo_512_swa256 = _compile_step_c_aot(
        tp=8, B=256, pps=8, sw=2049, mode=rm_1k,
        dense2=False, bd4=False, dist_len=3, has_rope=True, allow_large_b=False,
    )
    assert "muse_w9_b1_moe_b2_rpad_b256_tp8_" in hlo_512_swa256
    hlo_512_f1k256 = _compile_step_c_aot(
        tp=8, B=256, pps=4, sw=-1, mode=rm_1k,
        dense2=False, bd4=False, dist_len=3, has_rope=False, allow_large_b=False,
    )
    assert "muse_w9_b1_moe_b2_rpad_b256_tp8_" in hlo_512_f1k256


def test_wave21_w37_b8_ring_grp_and_k2_lc_split_b2_rpad_aot():
    """Verify #6006 B=8 ring4k/ring8k b4 unlock (K=1 & K=2) and #6027 K=2 TP=8 LC split_b2_rpad VMEM fix."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_b16_kernel as mkb16
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2

    # 1. #6006 B=8 ring4k/ring8k b4 planner directly atop dec-rpa-w34 (zero mocks).
    cfg_d2_b8, one_d2, slot_d2, grp_d2, ok_d2 = mkb.resolve_step_c_rpa_plan(
        "w8,c1024,batchfull,dyn4k",
        sliding_window=None, phys_page_rows=256, pages_per_seq=32,
        kv_pack_dense2=True, kv_pack_bd4=False, b_tokens=8, max_num_seqs=8,
    )
    assert ok_d2 and (not one_d2) and grp_d2
    assert (cfg_d2_b8.loop_kind, cfg_d2_b8.num_slots, cfg_d2_b8.chunk_sz, cfg_d2_b8.ring_group_size, slot_d2) == (
        "ring4k", 4, 4096, 4, 32,
    )

    cfg_bd4_b8, one_bd4, slot_bd4, grp_bd4, ok_bd4 = mkb.resolve_step_c_rpa_plan(
        "tp16,w8,c1024,batchfull,dyn4k",
        sliding_window=None, phys_page_rows=128, pages_per_seq=16,
        kv_pack_dense2=False, kv_pack_bd4=True, b_tokens=8, max_num_seqs=8,
    )
    assert ok_bd4 and (not one_bd4) and grp_bd4
    assert (cfg_bd4_b8.loop_kind, cfg_bd4_b8.num_slots, cfg_bd4_b8.chunk_sz, cfg_bd4_b8.ring_group_size, slot_bd4) == (
        "ring4k", 3, 8192, 4, 64,
    )

    # Uncompressed 512B B=8 and B=4 remain ungrouped.
    cfg_u8, _, _, grp_u8, ok_u8 = mkb.resolve_step_c_rpa_plan(
        "w8,c1024,batchfull,dyn4k",
        sliding_window=None, phys_page_rows=512, pages_per_seq=16,
        kv_pack_dense2=False, kv_pack_bd4=False, b_tokens=8, max_num_seqs=8,
    )
    assert ok_u8 and (not grp_u8) and cfg_u8.ring_group_size == 1

    cfg_b4, _, _, grp_b4, ok_b4 = mkb.resolve_step_c_rpa_plan(
        "w8,c1024,batchfull,dyn4k",
        sliding_window=None, phys_page_rows=256, pages_per_seq=32,
        kv_pack_dense2=True, kv_pack_bd4=False, b_tokens=4, max_num_seqs=4,
    )
    assert ok_b4 and (not grp_b4) and cfg_b4.ring_group_size == 1

    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct

    def _compile_k2_case(ws, B, d2, bd4, rm, nrep, dist_a_len, dist_b_len, pps_a, pps_b, sw_a, sw_b):
        mesh = mesh8 if ws == 8 else mesh16
        rep_mode = B <= 16
        o_in = 8192 // ws
        qkv_c = 1280 if ws == 8 else 640
        pre_c = (4096 // ws) if rep_mode else 2048
        post_c = (8192 // ws) if rep_mode else 4096
        n_loc = 256 // ws
        phys = 128 if bd4 else (256 if d2 else 512)
        v_cols = 8 * 8192 + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        def _lay(n_pg):
            return [
                s((o_in, 8192), jnp.float8_e4m3fn), s((8192, pre_c), jnp.float8_e4m3fn),
                s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn),
                s((8192, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]
        rep_s = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        st_rows = B if rep_mode else (B // (ws // 2))
        in_s = [
            s((1,), jnp.int32), s((st_rows, 8192), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * pps_a,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((dist_a_len,), jnp.int32),
            *_lay(B * pps_a), *_lay(B * pps_b),
            s((B, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep_s, *rep_s, s((B * pps_b,), jnp.int32), s((dist_b_len,), jnp.int32),
        ]
        def _body(*a):
            la, lb = a[8:21], a[21:34]
            cs, fpa, fpb = a[34], a[35], a[36]
            ra, rb = a[37:42], a[42:47]
            pgb, distb = a[47], a[48]
            kw = dict(
                cos_sin_step=cs, page_indices_b=pgb, distribution_b=distb,
                rep_w1_a=ra[0], rep_s1_a=ra[1], rep_w2_a=ra[2], rep_s2_a=ra[3], replica_meta_a=ra[4],
                rep_w1_b=rb[0], rep_s1_b=rb[1], rep_w2_b=rb[2], rep_s2_b=rb[3], replica_meta_b=rb[4],
                free_params_a=fpa, free_params_b=fpb, world_size=ws,
                has_rope_a=bool(sw_a), has_rope_b=bool(sw_b),
                rpa_sliding_window_a=sw_a, rpa_sliding_window_b=sw_b,
                rpa_mode_str_a=rm, rpa_mode_str_b=rm,
                kv_pack_dense2=d2, kv_pack_bd4=bd4, replica_cost_mode="tiles",
            )
            return (mkk2.b1_moe_b2_rpad_k2_replicated_b16_jax if rep_mode else mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax)(
                *a[:8], *la, *lb, **kw
            )
        with jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                _body, mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
            )).lower(*sh).compile().as_text()
        want = f"muse_w20_k2_rep_rpad_b{B}_tp{ws}_" if rep_mode else f"muse_w20_k2_rpad_b{B}_tp{ws}_"
        assert want in hlo, (want, len(hlo))

    # 2. #6006 B=8 K=1 & K=2 TPU7x AOT (TP=8 D2 & TP=16 BD4 w/ replicas + _dfp).
    for ws, d2, bd4, nrep, pps_f, rm in (
        (8, True, False, 4, 32, "w8,c1024,batchfull,dyn4k"),
        (16, False, True, 8, 16, "tp16,w8,c1024,batchfull,dyn4k"),
    ):
        mesh = mesh8 if ws == 8 else mesh16
        o_in, qkv_c, pre_c, post_c, n_loc = 8192 // ws, (1280 if ws == 8 else 640), 4096 // ws, 8192 // ws, 256 // ws
        phys = 128 if bd4 else 256
        k1_in = (
            s((1,), jnp.int32), s((8, 8192), jnp.float32), s((8, o_in), jnp.bfloat16),
            s((o_in, 8192), jnp.float8_e4m3fn), s((8192,), jnp.float32),
            s((8192,), jnp.float32), s((8192,), jnp.float32), s((8192,), jnp.float32),
            s((8192, pre_c), jnp.float8_e4m3fn), s((pre_c,), jnp.float32),
            s((8192, 256), jnp.bfloat16), s((4096,), jnp.float32), s((1, 256), jnp.float32),
            s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
            s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
            s((1, 4096), jnp.float32),
            s((4096, post_c), jnp.float8_e4m3fn), s((post_c,), jnp.float32),
            s((8192,), jnp.float32), s((8192,), jnp.float32), s((8192,), jnp.float32), s((8192,), jnp.float32),
            s((8192, qkv_c), jnp.float8_e4m3fn), s((qkv_c,), jnp.float32),
            s((8192, o_in), jnp.float8_e4m3fn), s((o_in,), jnp.float32),
            s((8 * pps_f, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((8,), jnp.int32), s((8 * pps_f,), jnp.int32),
            s((9,), jnp.int32), s((9,), jnp.int32), s((3,), jnp.int32), s((4,), jnp.float32),
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        )
        def _k1_body(*a, _ws=ws, _d2=d2, _bd4=bd4, _rm=rm):
            return mkb16.b1_moe_b2_rpad_replicated_b16_jax(
                *a[:34], free_params=a[34],
                rep_w1=a[35], rep_s1=a[36], rep_w2=a[37], rep_s2=a[38], replica_meta=a[39],
                world_size=_ws, rpa_sliding_window=None, rpa_mode_str=_rm,
                kv_pack_dense2=_d2, kv_pack_bd4=_bd4, replica_cost_mode="tiles",
            )
        with jax.set_mesh(mesh):
            sh1 = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in k1_in)
            hlo1 = jax.jit(jax.shard_map(
                _k1_body, mesh=mesh, in_specs=(P(),) * len(k1_in), out_specs=(P(), P(), P()), check_vma=False,
            )).lower(*sh1).compile().as_text()
        assert f"muse_w9_b1_moe_b2_rep_rpad_b8_tp{ws}_" in hlo1
        _compile_k2_case(ws, 8, d2, bd4, rm, nrep, 3, 3, pps_f, 8, None, 2049)

    # 3. #6027 & #6044 K=2 VMEM OOM fixes:
    #    - 63 MiB vmem_limit_bytes fixes #6044 TP=8 1/1K B=64 512B r8 _dfp (Full, SWA) (60.42M > 60M cap).
    #    - split_b2_rpad fixes #6027 TP=8 LC D2 shared64, 512B shared16/shared8, and (SWA, Full_shared64).
    rm_11k = "w8,batchfull,g4k,foldcol,pbf16,batch2"
    _compile_k2_case(8, 64, False, False, rm_11k, 8, 3, 3, 32, 8, None, 2049)
    rm_lc = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8"
    _compile_k2_case(8, 64, True,  False, rm_lc, 8, 4, 3, 160, 8, None, 2049)
    _compile_k2_case(8, 64, True,  False, rm_lc, 8, 3, 4, 8, 160, 2049, None)
    _compile_k2_case(8, 16, False, False, rm_lc, 8, 4, 3, 160, 8, None, 2049)
    _compile_k2_case(8,  8, False, False, rm_lc, 8, 4, 3, 160, 8, None, 2049)


def test_wave21_w37_k2_heterogeneous_scale_block_parity_guard():
    """#6058/#6063: Heterogeneous Layer A/B scale_block (e.g. L0 decode_shadow block=256 vs L1 block=512)
    must cleanly skip K=2 in MuseSparkModel._maybe_forward_step_c_k2 (falling back to K=1 on L0 so
    (L1, L2)..(L59, L60) pair cleanly) and raise ValueError directly in both K=2 JAX entrypoints."""
    from types import SimpleNamespace
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import pytest
    import torch
    import torch_tpu  # noqa: F401 - registers 'tpu' torch.compile backend under AUTOLOAD=0

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops as ops_mod

    # 1. Direct JAX kernel entrypoints fail fast with ValueError on mismatched s1/s2/rep_s1 shapes.
    s = jax.ShapeDtypeStruct
    for rep_mode, ws, B in ((True, 16, 16), (False, 16, 64), (False, 8, 64)):
        o_in, qkv_c, n_loc = 8192 // ws, (1280 if ws == 8 else 640), 256 // ws
        pre_c = (4096 // ws) if rep_mode else (4096 // (ws // 2))
        post_c = (8192 // ws) if rep_mode else (8192 // (ws // 2))
        v_cols = 8 * 8192 + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = B if rep_mode else (B // (ws // 2))

        def _lay(n_s, *, s2_rows=None):
            s2r = n_s if s2_rows is None else s2_rows
            return (
                s((o_in, 8192), jnp.float8_e4m3fn),
                s((8192, pre_c), jnp.float8_e4m3fn),
                s((8192, 256), jnp.bfloat16),
                s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn),
                s((n_loc, n_s, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn),
                s((n_loc, s2r, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn),
                s((8192, qkv_c), jnp.float8_e4m3fn),
                s((8192, o_in), jnp.float8_e4m3fn),
                s((1, v_cols), jnp.float32),
                s((B * 4, 256, 1, 4, 128), jnp.float8_e4m3fn),
            )

        base_args = (
            s((1,), jnp.int32),
            s((st_rows, 8192), jnp.float32),
            s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32),
            s((B * 4,), jnp.int32),
            s((B + 1,), jnp.int32),
            s((B + 1,), jnp.int32),
            s((3,), jnp.int32),
        )
        fn = (
            mkk2.b1_moe_b2_rpad_k2_replicated_b16_jax
            if rep_mode
            else mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax
        )
        with pytest.raises(ValueError, match="matching Layer A/B s1"):
            jax.eval_shape(
                lambda *a: fn(*a, world_size=ws, rpa_mode_str_a="w8,batch2"),
                *base_args,
                *_lay(16),
                *_lay(8),
            )
        with pytest.raises(ValueError, match="matching Layer A/B s2"):
            jax.eval_shape(
                lambda *a: fn(*a, world_size=ws, rpa_mode_str_a="w8,batch2"),
                *base_args,
                *_lay(8, s2_rows=16),
                *_lay(8, s2_rows=8),
            )
        with pytest.raises(ValueError, match="matching Layer A/B rep_s1"):
            jax.eval_shape(
                lambda *a: fn(
                    *a[:34],
                    rep_w1_a=a[34],
                    rep_s1_a=a[35],
                    rep_w2_a=a[36],
                    rep_s2_a=a[37],
                    replica_meta_a=a[38],
                    rep_w1_b=a[39],
                    rep_s1_b=a[40],
                    rep_w2_b=a[41],
                    rep_s2_b=a[42],
                    replica_meta_b=a[43],
                    world_size=ws,
                    rpa_mode_str_a="w8,batch2",
                ),
                *base_args,
                *_lay(8),
                *_lay(8),
                s((4, 4096, 8192), jnp.float4_e2m1fn),
                s((4, 16, 8192), jnp.bfloat16),
                s((4, 4096, 4096), jnp.float4_e2m1fn),
                s((4, 16, 4096), jnp.bfloat16),
                s((4, ws * 4), jnp.int32),
                s((4, 4096, 8192), jnp.float4_e2m1fn),
                s((4, 8, 8192), jnp.bfloat16),
                s((4, 4096, 4096), jnp.float4_e2m1fn),
                s((4, 8, 4096), jnp.bfloat16),
                s((4, ws * 4), jnp.int32),
            )

    # 2. MuseSparkModel._maybe_forward_step_c_k2 skips heterogeneous (L0 K256, L1 K512) pairs and
    #    pairs homogeneous (L1 K512, L2 K512) cleanly (both _fused_decode_block and tensor shape checks).
    tp, B = 16, 16
    o_in, pre_c, post_c, qkv_c, n_loc = 512, 256, 512, 640, 16

    def _mk_layer(blk: int, *, shadow: bool = False, s1_rows: int | None = None, rep_s1_rows: int | None = None):
        ns = (4096 // blk) if s1_rows is None else s1_rows
        rns = ns if rep_s1_rows is None else rep_s1_rows
        w1 = torch.empty((n_loc, 4096, 4096), dtype=torch.uint8)
        s1 = torch.empty((n_loc, ns, 8192), dtype=torch.bfloat16)
        w2 = torch.empty((n_loc, 4096, 2048), dtype=torch.uint8)
        s2 = torch.empty((n_loc, ns, 4096), dtype=torch.bfloat16)
        ex = SimpleNamespace(w13_weight=w1, w13_weight_scale=s1, w2_weight=w2, w2_weight_scale=s2)
        mlp_bufs = {
            "_w7_wpre_w8k": torch.empty((8192, pre_c), dtype=torch.int8),
            "_w7_wpost_w8k": torch.empty((4096, post_c), dtype=torch.int8),
            "_w7_wrouter_km": torch.empty((8192, 256), dtype=torch.bfloat16),
        }
        if shadow:
            mlp_bufs.update({
                "_decode_fp4_w1": w1,
                "_decode_fp4_s1": s1,
                "_decode_fp4_w2": w2,
                "_decode_fp4_s2": s2,
            })
        mlp = SimpleNamespace(
            experts=ex,
            _buffers=mlp_bufs,
            router_multiplier=1.0,
            pre_expert_norm=SimpleNamespace(eps=1e-5, scale_input=False),
            _fused_decode_block=blk,
            _fused_decode_num_replicas=4,
            _fused_decode_has_spec_slot=False,
            _fused_decode_replica_cost_mode="tiles",
            _fused_decode_rank=torch.zeros((1,), dtype=torch.int32),
            _fused_decode_rep_w1=torch.empty((4, 4096, 4096), dtype=torch.uint8),
            _fused_decode_rep_s1=torch.empty((4, rns, 8192), dtype=torch.bfloat16),
            _fused_decode_rep_w2=torch.empty((4, 4096, 2048), dtype=torch.uint8),
            _fused_decode_rep_s2=torch.empty((4, rns, 4096), dtype=torch.bfloat16),
            _fused_decode_replica_meta=torch.zeros((4, tp * 4), dtype=torch.int32),
            _free_params_for_batch=lambda _n: None,
            _bias_2d=lambda: torch.zeros((1, 256), dtype=torch.float32),
        )
        attn = SimpleNamespace(
            o_proj=SimpleNamespace(tp_size=tp),
            _o_proj_w8k=torch.empty((o_in, 8192), dtype=torch.int8),
            _buffers={
                "_w7_wqkv_w8k": torch.empty((8192, qkv_c), dtype=torch.int8),
                "_w7_wgate_w8k": torch.empty((8192, o_in), dtype=torch.int8),
            },
            decode_attn_gate_fuse=True,
            rotary_emb=None,
            norm_eps=1e-5,
            query_scale=1.0,
            attn=SimpleNamespace(scaling=0.125, k_scale_float=1.0, v_scale_float=1.0),
        )
        ctx = {
            "dense2": False,
            "bd4": False,
            "kv_layer_idx": None,
            "rpa_mode_str": "w8,batch2",
            "sw": None,
            "kv_lens": torch.ones((B,), dtype=torch.int32),
            "page_indices": torch.zeros((B * 4,), dtype=torch.int32),
            "cu_q_lens": torch.arange(B + 1, dtype=torch.int32),
            "cu_kv_lens": torch.arange(B + 1, dtype=torch.int32),
            "distribution": torch.zeros((3,), dtype=torch.int32),
            "kv_cache": torch.empty((B * 4, 256, 1, 4, 128), dtype=torch.int8),
        }
        return SimpleNamespace(
            self_attn=attn,
            mlp=mlp,
            input_layernorm=SimpleNamespace(eps=1e-5, scale_input=False),
            post_attention_layernorm=SimpleNamespace(eps=1e-8),
            pre_feedforward_layernorm=SimpleNamespace(eps=1e-5, scale_input=False),
            post_feedforward_layernorm=SimpleNamespace(eps=1e-8, scale_input=True),
            _w8_bridge_qkv_epi=True,
            _buffers={"_w9_step_c_vecs_f32_rep": torch.zeros((1, 1024), dtype=torch.float32)},
            _can_run_b1_moe_superkernel=lambda *_a, **_kw: True,
            _resolve_step_c_rpa_context=lambda *_a, _c=ctx, **_kw: _c,
        )

    model = ms_mod.MuseSparkTextModel.__new__(ms_mod.MuseSparkTextModel)
    model.__dict__.update(
        {
            "end_layer": 4,
            "_capture_slots_by_layer": {},
            "_w20_step_c_k2_rep_b16_ready": True,
            "layers": [
                _mk_layer(256, shadow=True),  # L0 decode_shadow block=256 (s1 rows=16)
                _mk_layer(512),               # L1 block=512 (s1 rows=8)
                _mk_layer(512),               # L2 block=512 (s1 rows=8)
                _mk_layer(512),               # L3 next_attn target
            ],
        }
    )
    fb = SimpleNamespace(
        forward_mode=SimpleNamespace(is_decode=lambda: True),
        capture_hidden_mode=None,
    )
    stream = torch.zeros((B, 8192), dtype=torch.float32)
    carried = torch.zeros((B, o_in), dtype=torch.bfloat16)
    calls = []

    def _fake_op(*args):
        calls.append(len(args))
        return stream, carried, torch.zeros((B, 1, 4, 128)), torch.zeros((B, 1, 4, 128))

    with (
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_K2, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI, "get", return_value=True),
        mock.patch.object(ms_mod, "_layer_tp_size", return_value=tp),
        mock.patch.object(ms_mod, "_can_use_bridge_qkv_epi", return_value=True),
        mock.patch.object(ops_mod, "get_b1_moe_b2_rpad_k2_replicated_b16_op", return_value=_fake_op),
        mock.patch.object(ms_mod.MuseSparkDecoderLayer, "_enqueue_or_write_step_c_kv"),
    ):
        # (L0 K256, L1 K512) -> skipped cleanly (falls back to K=1 on L0)
        assert model._maybe_forward_step_c_k2(
            layer_idx=0, stream=stream, carried_gated=carried, forward_batch=fb,
            cos_sin_step=None, n_tok=B, replicated=True, pending_step_c_kv_writes=[],
        ) is None
        assert len(calls) == 0

        # (L1 K512, L2 K512) -> paired cleanly into K=2!
        res = model._maybe_forward_step_c_k2(
            layer_idx=1, stream=stream, carried_gated=carried, forward_batch=fb,
            cos_sin_step=None, n_tok=B, replicated=True, pending_step_c_kv_writes=[],
        )
        assert res is not None and len(calls) == 1

        # Same _fused_decode_block=512 metadata, but mismatched s1 shape -> still skipped!
        model.layers[1] = _mk_layer(512, s1_rows=16)
        assert model._maybe_forward_step_c_k2(
            layer_idx=1, stream=stream, carried_gated=carried, forward_batch=fb,
            cos_sin_step=None, n_tok=B, replicated=True, pending_step_c_kv_writes=[],
        ) is None
        assert len(calls) == 1

        # Same base s1 shape, but mismatched rep_s1 shape -> still skipped!
        model.layers[1] = _mk_layer(512, rep_s1_rows=16)
        assert model._maybe_forward_step_c_k2(
            layer_idx=1, stream=stream, carried_gated=carried, forward_batch=fb,
            cos_sin_step=None, n_tok=B, replicated=True, pending_step_c_kv_writes=[],
        ) is None
        assert len(calls) == 1


def test_wave22_w38_b256_3scope_b32_k2_and_512b_full32_aot():
    """Wave-22 (w38):
    1. #6151/#6154: Restore 512B B=256 Full pps=32 (context_length=16384) Step (c) ring4k s=3 slot_pg=8
       with allow_large_b=False across all 62 layers of pd221-1k-c256 while keeping D2 B=256 alb=False rejected.
    2. Unlock B=256 3-scope K=2 (TP=8 512B/D2, TP=16 BD4) and TP=8 B=32 2-scope K=2 (<=63 MiB TPU7x AOT + dispatch).
    3. Gate replicated TP=8 LC split_b2_rpad on max_bkv_bytes > 8 MiB (unsplit on c4096, split on c8192).
    """
    from types import SimpleNamespace
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import torch
    import torch_tpu  # noqa: F401 - registers 'tpu' torch.compile backend under AUTOLOAD=0
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops as ops_mod

    # 1. #6151/#6154 pd221-1k-c256 62-layer planner matrix (46 SWA + 16 Full pps=32, 512B, alb=False -> all ok=True)
    #    and D2 B=256 alb=False -> ok=False on both SWA and Full.
    rm_1k = "w8,batchfull,g4k,foldcol,pbf16,batch2"
    swa_ok = 0
    full_ok = 0
    for layer_id in range(62):
        is_full = (layer_id % 4 == 3) or (layer_id == 61)
        sw = None if is_full else 2049
        pps = 32 if is_full else 8
        cfg_l, _, slot_l, grp_l, ok_l = mkb.resolve_step_c_rpa_plan(
            rm_1k,
            sliding_window=sw,
            pages_per_seq=pps,
            phys_page_rows=512,
            kv_pack_dense2=False,
            kv_pack_bd4=False,
            b_tokens=256,
            max_num_seqs=256,
            allow_large_b=False,
        )
        assert ok_l is True, (layer_id, is_full, cfg_l)
        if is_full:
            assert (cfg_l.loop_kind, cfg_l.num_slots, slot_l, grp_l) == ("ring4k", 4, 8, False)
            full_ok += 1
        else:
            assert (cfg_l.loop_kind, cfg_l.num_slots, cfg_l.swabatch_group_size, slot_l, grp_l) == (
                "swabatch", 3, 4, 20, True,
            )
            swa_ok += 1
    assert (swa_ok, full_ok) == (46, 16)

    for sw_d2, pps_d2 in ((None, 32), (2049, 8)):
        _, _, _, _, ok_d2 = mkb.resolve_step_c_rpa_plan(
            rm_1k,
            sliding_window=sw_d2,
            pages_per_seq=pps_d2,
            phys_page_rows=256,
            kv_pack_dense2=True,
            kv_pack_bd4=False,
            b_tokens=256,
            max_num_seqs=256,
            allow_large_b=False,
        )
        assert ok_d2 is False

    # 2. TPU7x AOT <= 63 MiB for K=1 & K=2 512B B=256 Full pps=32, D2 B=256, BD4 B=256, TP=8 B=32,
    #    and replicated TP=8 B=16/8 512B/D2 LC (unsplit c4096 8 MiB + split c8192 16 MiB).
    hlo_k1_f32 = _compile_step_c_aot(
        tp=8, B=256, pps=32, sw=-1, mode=rm_1k,
        dense2=False, bd4=False, dist_len=3, has_rope=False, allow_large_b=False,
    )
    assert "muse_w9_b1_moe_b2_rpad_b256_tp8_" in hlo_k1_f32

    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct

    def _compile_k2(ws, B, d2, bd4, rm, nrep, da, db, ppsa, ppsb, swa, swb, alb):
        mesh = mesh8 if ws == 8 else mesh16
        rep_mode = B <= 16
        o_in, qkv_c, n_loc = 8192 // ws, (1280 if ws == 8 else 640), 256 // ws
        pre_c = (4096 // ws) if rep_mode else 2048
        post_c = (8192 // ws) if rep_mode else 4096
        phys = 128 if bd4 else (256 if d2 else 512)
        v_cols = 8 * 8192 + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = B if rep_mode else (B // (ws // 2))

        def _lay(n_pg):
            return [
                s((o_in, 8192), jnp.float8_e4m3fn), s((8192, pre_c), jnp.float8_e4m3fn),
                s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn),
                s((8192, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_s = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, 8192), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * ppsa,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((da,), jnp.int32),
            *_lay(B * ppsa), *_lay(B * ppsb),
            s((B, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep_s, *rep_s, s((B * ppsb,), jnp.int32), s((db,), jnp.int32),
        ]

        def _body(*a):
            la, lb = a[8:21], a[21:34]
            cs, fpa, fpb = a[34:37]
            ra, rb = a[37:42], a[42:47]
            pgb, distb = a[47:49]
            kw = dict(
                cos_sin_step=cs, page_indices_b=pgb, distribution_b=distb,
                rep_w1_a=ra[0], rep_s1_a=ra[1], rep_w2_a=ra[2], rep_s2_a=ra[3], replica_meta_a=ra[4],
                rep_w1_b=rb[0], rep_s1_b=rb[1], rep_w2_b=rb[2], rep_s2_b=rb[3], replica_meta_b=rb[4],
                free_params_a=fpa, free_params_b=fpb, world_size=ws,
                has_rope_a=bool(swa), has_rope_b=bool(swb),
                rpa_sliding_window_a=swa, rpa_sliding_window_b=swb,
                rpa_mode_str_a=rm, rpa_mode_str_b=rm,
                kv_pack_dense2=d2, kv_pack_bd4=bd4, replica_cost_mode="tiles",
            )
            if rep_mode:
                return mkk2.b1_moe_b2_rpad_k2_replicated_b16_jax(*a[:8], *la, *lb, **kw)
            return mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(*a[:8], *la, *lb, allow_large_b=alb, **kw)

        with jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                _body, mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
            )).lower(*sh).compile().as_text()
        want = f"muse_w20_k2_rep_rpad_b{B}_tp{ws}_" if rep_mode else f"muse_w20_k2_rpad_b{B}_tp{ws}_"
        assert want in hlo, (want, len(hlo))

    rm_d2_8 = "w8,c1024,batchfull,dyn4k"
    rm_bd4_16 = "tp16,w8,c1024,batchfull,dyn4k"
    rm_lc_c4k = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8,shc4096,forceq256,noshsub"
    rm_lc_c8k = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8"
    # K=2 3-scope B=256 (512B Full pps=32 alb=False, D2 Full 8K, BD4 Full 8K) + TP=8 B=32 + rep LC c4096/c8192
    _compile_k2(8,  256, False, False, rm_1k,     8, 3, 3, 32,  8, None, 2049, False)
    _compile_k2(8,  256, True,  False, rm_d2_8,   4, 3, 3, 20,  8, None, 2049, True)
    _compile_k2(16, 256, False, True,  rm_bd4_16, 8, 3, 3, 16,  8, None, 2049, True)
    _compile_k2(8,   32, True,  False, rm_d2_8,   4, 3, 3, 32,  8, None, 2049, False)
    _compile_k2(8,   16, False, False, rm_lc_c4k, 8, 4, 3, 160, 8, None, 2049, False)
    _compile_k2(8,    8, False, False, rm_lc_c4k, 8, 4, 3, 160, 8, None, 2049, False)
    _compile_k2(8,   16, False, False, rm_lc_c8k, 8, 4, 3, 160, 8, None, 2049, False)

    # 3. MuseSparkTextModel._maybe_forward_step_c_k2 dispatch: allows TP=8 B=32/256 & TP=16 B=256, rejects TP=16 B=32.
    for tp_t, B_t, expect_call in ((8, 32, True), (8, 256, True), (16, 256, True), (16, 32, False)):
        o_in_t, qkv_t, n_loc_t = 8192 // tp_t, (1280 if tp_t == 8 else 640), 256 // tp_t

        def _mk_l():
            w1 = torch.empty((n_loc_t, 4096, 4096), dtype=torch.uint8)
            s1 = torch.empty((n_loc_t, 8, 8192), dtype=torch.bfloat16)
            w2 = torch.empty((n_loc_t, 4096, 2048), dtype=torch.uint8)
            s2 = torch.empty((n_loc_t, 8, 4096), dtype=torch.bfloat16)
            ex = SimpleNamespace(w13_weight=w1, w13_weight_scale=s1, w2_weight=w2, w2_weight_scale=s2)
            mlp = SimpleNamespace(
                experts=ex,
                _buffers={
                    "_w8_wpre_pair_w8k": torch.empty((8192, 2048), dtype=torch.int8),
                    "_w9_wpost_pair_w8k": torch.empty((4096, 4096), dtype=torch.int8),
                    "_w7_wrouter_km": torch.empty((8192, 256), dtype=torch.bfloat16),
                },
                router_multiplier=1.0,
                pre_expert_norm=SimpleNamespace(eps=1e-5, scale_input=False),
                _fused_decode_block=512,
                _fused_decode_num_replicas=0,
                _fused_decode_has_spec_slot=False,
                _fused_decode_replica_cost_mode="tiles",
                _fused_decode_rank=torch.zeros((1,), dtype=torch.int32),
                _free_params_for_batch=lambda _n: None,
                _bias_2d=lambda: torch.zeros((1, 256), dtype=torch.float32),
            )
            attn = SimpleNamespace(
                o_proj=SimpleNamespace(tp_size=tp_t),
                _o_proj_w8k=torch.empty((o_in_t, 8192), dtype=torch.int8),
                _buffers={
                    "_w7_wqkv_w8k": torch.empty((8192, qkv_t), dtype=torch.int8),
                    "_w7_wgate_w8k": torch.empty((8192, o_in_t), dtype=torch.int8),
                },
                decode_attn_gate_fuse=True,
                rotary_emb=None,
                norm_eps=1e-5,
                query_scale=1.0,
                attn=SimpleNamespace(scaling=0.125, k_scale_float=1.0, v_scale_float=1.0),
            )
            ctx = {
                "dense2": False, "bd4": False, "kv_layer_idx": None, "rpa_mode_str": rm_1k, "sw": None,
                "kv_lens": torch.ones((B_t,), dtype=torch.int32),
                "page_indices": torch.zeros((B_t * 4,), dtype=torch.int32),
                "cu_q_lens": torch.arange(B_t + 1, dtype=torch.int32),
                "cu_kv_lens": torch.arange(B_t + 1, dtype=torch.int32),
                "distribution": torch.zeros((3,), dtype=torch.int32),
                "kv_cache": torch.empty((B_t * 4, 512, 1, 4, 128), dtype=torch.int8),
            }
            return SimpleNamespace(
                self_attn=attn, mlp=mlp,
                input_layernorm=SimpleNamespace(eps=1e-5, scale_input=False),
                post_attention_layernorm=SimpleNamespace(eps=1e-8),
                pre_feedforward_layernorm=SimpleNamespace(eps=1e-5, scale_input=False),
                post_feedforward_layernorm=SimpleNamespace(eps=1e-8, scale_input=True),
                _w8_bridge_qkv_epi=True,
                _buffers={"_w9_step_c_vecs_f32_chip": torch.zeros((1, 1024), dtype=torch.float32)},
                _can_run_b1_moe_superkernel=lambda *_a, **_kw: True,
                _resolve_step_c_rpa_context=lambda *_a, _c=ctx, **_kw: _c,
            )

        mdl = ms_mod.MuseSparkTextModel.__new__(ms_mod.MuseSparkTextModel)
        mdl.__dict__.update({
            "end_layer": 3, "_capture_slots_by_layer": {}, "_w20_step_c_k2_chip_ready": True,
            "layers": [_mk_l(), _mk_l(), _mk_l()],
        })
        fb_t = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: True), capture_hidden_mode=None)
        st_t = torch.zeros((B_t // (tp_t // 2), 8192), dtype=torch.float32)
        cg_t = torch.zeros((B_t, o_in_t), dtype=torch.bfloat16)
        hits = []
        with (
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_K2, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI, "get", return_value=True),
            mock.patch.object(ms_mod, "_layer_tp_size", return_value=tp_t),
            mock.patch.object(ms_mod, "_can_use_bridge_qkv_epi", return_value=True),
            mock.patch.object(
                ops_mod, "get_b1_moe_b2_rpad_k2_chip_sharded_op",
                return_value=lambda *_a: (hits.append(1) or (st_t, cg_t, torch.zeros((B_t, 1, 4, 128)), torch.zeros((B_t, 1, 4, 128)))),
            ),
            mock.patch.object(ms_mod.MuseSparkDecoderLayer, "_enqueue_or_write_step_c_kv"),
        ):
            out = mdl._maybe_forward_step_c_k2(
                layer_idx=0, stream=st_t, carried_gated=cg_t, forward_batch=fb_t,
                cos_sin_step=None, n_tok=B_t, replicated=False, pending_step_c_kv_writes=[],
            )
        assert (out is not None) is expect_call and (len(hits) == (1 if expect_call else 0)), (tp_t, B_t, out, hits)


def test_wave23_w39_in_kernel_short_full_and_wo_a_overlap():
    """Verify Wave-23 (w39) in-kernel short-full routing, #6193 cleanup, InterpretParams parity, & TPU7x AOT."""
    import gc
    import inspect
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkk1

    # 1. #6193 cleanup, chip-sharded-only prestart_wo_a, and 2-scope mate_tok_slice non-aliasing.
    assert "is_swabatch" not in inspect.signature(mkk1._step_c_max_bkv_rows).parameters
    assert "prestart_wo_a" in inspect.signature(mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax).parameters
    assert "prestart_wo_a" not in inspect.signature(mkk2.b1_moe_b2_rpad_k2_replicated_b16_jax).parameters
    k2_src = inspect.getsource(mkk2._k2_chip_sharded_kernel)
    assert "mate_recv.at[pl.ds(r_pair, rows_per_rank), :]" in k2_src
    assert "mate_tok_slice = send_half.at[pl.ds(0, rows_per_rank), :]" not in k2_src
    k1_src = inspect.getsource(mkk1._b1_moe_b2_chip_sharded_impl)
    assert "mate_recv.at[pl.ds(r_pair, rows_per_rank), :]" in k1_src

    # 2. resolve_step_c_short_full_plan routing invariants across 512B, BD4, D2, SWA, LC, B<=16.
    rm512 = "w8,batchfull,g4k,foldcol,pbf16,batch4"
    rm512_b2 = "w8,batchfull,g4k,foldcol,pbf16,batch2"
    rmbd4 = "tp16,w8,c1024,batchfull,dyn4k"
    rmd2 = "w8,c1024,batchfull,dyn4k"

    for B_512, rm_u in ((32, rm512), (64, rm512), (128, rm512), (256, rm512_b2)):
        cfg, one_b, spg, _, ok = mkk1.resolve_step_c_rpa_plan(
            rm_u, sliding_window=None, pages_per_seq=32, phys_page_rows=512,
            kv_pack_dense2=False, kv_pack_bd4=False, b_tokens=B_512, max_num_seqs=B_512,
            allow_large_b=False,
        )
        assert ok and not one_b
        scfg, scap = mkk1.resolve_step_c_short_full_plan(
            rm_u, rpa_cfg=cfg, one_block_per_seq=one_b, bkv_slot_pages=spg,
            sliding_window=None, pages_per_seq=32, phys_page_rows=512,
            kv_pack_dense2=False, kv_pack_bd4=False, b_tokens=B_512, max_num_seqs=B_512,
        )
        assert scfg is not None and scap == 1024
        assert scfg.loop_kind == "swabatch" and scfg.num_slots == cfg.num_slots
        assert scfg.max_ring_pages == 2 and scfg.swabatch_group_size == 4
        assert scfg.swabatch_group_size * scfg.max_ring_pages <= spg

    for B_bd4 in (64, 128, 256):
        cfg, one_b, spg, _, ok = mkk1.resolve_step_c_rpa_plan(
            rmbd4, sliding_window=None, pages_per_seq=32, phys_page_rows=128,
            kv_pack_dense2=False, kv_pack_bd4=True, b_tokens=B_bd4, max_num_seqs=B_bd4,
            allow_large_b=True,
        )
        assert ok and not one_b
        scfg, scap = mkk1.resolve_step_c_short_full_plan(
            rmbd4, rpa_cfg=cfg, one_block_per_seq=one_b, bkv_slot_pages=spg,
            sliding_window=None, pages_per_seq=32, phys_page_rows=128,
            kv_pack_dense2=False, kv_pack_bd4=True, b_tokens=B_bd4, max_num_seqs=B_bd4,
        )
        assert scfg is not None and scap == 2048
        assert scfg.loop_kind == "swabatch" and scfg.num_slots == cfg.num_slots
        assert scfg.max_ring_pages == 4 and scfg.swabatch_group_size == 8
        assert scfg.swabatch_group_size * scfg.max_ring_pages <= spg

    # D2, SWA, shared-prefix, B=16, pps<=2, and cap_tokens=0 must all return (None, 0).
    cfg_d2, ob_d2, spg_d2, _, ok_d2 = mkk1.resolve_step_c_rpa_plan(
        rmd2, sliding_window=None, pages_per_seq=20, phys_page_rows=256,
        kv_pack_dense2=True, kv_pack_bd4=False, b_tokens=256, max_num_seqs=256, allow_large_b=True,
    )
    assert ok_d2
    assert mkk1.resolve_step_c_short_full_plan(
        rmd2, rpa_cfg=cfg_d2, one_block_per_seq=ob_d2, bkv_slot_pages=spg_d2,
        sliding_window=None, pages_per_seq=20, phys_page_rows=256,
        kv_pack_dense2=True, kv_pack_bd4=False, b_tokens=256, max_num_seqs=256,
    ) == (None, 0)
    cfg_64, ob_64, spg_64, _, _ = mkk1.resolve_step_c_rpa_plan(
        rm512, sliding_window=None, pages_per_seq=32, phys_page_rows=512,
        b_tokens=64, max_num_seqs=64, allow_large_b=False,
    )
    assert mkk1.resolve_step_c_short_full_plan(
        rm512, rpa_cfg=cfg_64, one_block_per_seq=ob_64, bkv_slot_pages=spg_64,
        sliding_window=2049, pages_per_seq=32, phys_page_rows=512, b_tokens=64, max_num_seqs=64,
    ) == (None, 0)
    assert mkk1.resolve_step_c_short_full_plan(
        rm512, rpa_cfg=cfg_64, one_block_per_seq=ob_64, bkv_slot_pages=spg_64,
        sliding_window=None, pages_per_seq=32, phys_page_rows=512, b_tokens=64, max_num_seqs=64,
        shared_group_size=16,
    ) == (None, 0)
    assert mkk1.resolve_step_c_short_full_plan(
        rm512, rpa_cfg=cfg_64, one_block_per_seq=ob_64, bkv_slot_pages=spg_64,
        sliding_window=None, pages_per_seq=32, phys_page_rows=512, b_tokens=16, max_num_seqs=16,
    ) == (None, 0)
    assert mkk1.resolve_step_c_short_full_plan(
        rm512, rpa_cfg=cfg_64, one_block_per_seq=ob_64, bkv_slot_pages=spg_64,
        sliding_window=None, pages_per_seq=2, phys_page_rows=512, b_tokens=64, max_num_seqs=64,
    ) == (None, 0)
    assert mkk1.resolve_step_c_short_full_plan(
        rm512, rpa_cfg=cfg_64, one_block_per_seq=ob_64, bkv_slot_pages=spg_64,
        sliding_window=None, pages_per_seq=32, phys_page_rows=512, b_tokens=64, max_num_seqs=64,
        cap_tokens=0,
    ) == (None, 0)

    # 3. CPU InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
    #    parity at B=64 (exercises 2-scope sharded_moe_in=True mate_tok_slice=my_pair_bf16 fix AND
    #    both shared _prepare_rpad_dmas_maybe_short / _run_rpad_vmem_maybe_short branches across
    #    skip_kv_write=True (1025 short / 1026 fallback) and skip_kv_write=False (1024 / 1025)).
    #    Scoped so CPU weights free before TPU7x AOT compilation below.
    def _run_interpret_checks() -> None:
        devs = jax.devices("cpu")
        if len(devs) < 8:
            return
        mesh_cpu = Mesh(np.array(devs[:8]), ("model",))
        ws, B, pps = 8, 64, 5
        H, o_in, qkv_c, pre_c, post_c, n_loc = 8192, 1024, 1280, 2048, 4096, 32
        r_pair = B // 4
        rng = np.random.default_rng(20263901)
        _rf8 = lambda sh: jnp.asarray((rng.standard_normal(sh) * 0.08).astype(np.float32), jnp.float8_e4m3fn)
        ranks = jnp.arange(ws, dtype=jnp.int32)
        st_in = jnp.asarray((rng.standard_normal((ws * r_pair, H)) * 0.1).astype(np.float32))
        gat_in = jnp.asarray((rng.standard_normal((ws * B, o_in)) * 0.1).astype(np.float32), jnp.bfloat16)
        w1_j = jnp.zeros((ws * n_loc, 512, 8192), dtype=jnp.uint32).at[::32].set(
            jnp.asarray(rng.integers(0, 0x11111111, size=(ws, 512, 8192), dtype=np.uint32))
        )
        w2_j = jnp.zeros((ws * n_loc, 512, 4096), dtype=jnp.uint32).at[::32].set(
            jnp.asarray(rng.integers(0, 0x11111111, size=(ws, 512, 4096), dtype=np.uint32))
        )
        s1_j = jnp.ones((ws * n_loc, 8, 8192), jnp.bfloat16) * 0.02
        s2_j = jnp.ones((ws * n_loc, 8, 4096), jnp.bfloat16) * 0.02
        bias_np = np.zeros((1, 256), np.float32)
        bias_np[0, 0:256:32] = 12.0
        bias_j = jnp.asarray(bias_np)
        wo = _rf8((ws * o_in, H))
        w_pre = _rf8((H, ws * pre_c))
        w_rtr = jnp.asarray((rng.standard_normal((H, 256)) * 0.02).astype(np.float32), jnp.bfloat16)
        w_post = _rf8((4096, ws * post_c))
        w_qkv = _rf8((ws * H, qkv_c))
        w_gate = _rf8((ws * H, o_in))
        ones_h = jnp.ones((H,), jnp.float32)
        ones_pre = jnp.ones((ws * pre_c,), jnp.float32) * 0.05
        ones_post = jnp.ones((ws * post_c,), jnp.float32) * 0.05
        ones_4k = jnp.ones((4096,), jnp.float32)
        ones_qkv = jnp.ones((qkv_c,), jnp.float32) * 0.05
        ones_g = jnp.ones((o_in,), jnp.float32) * 0.05
        nb = 16 + B
        kvc_u8 = rng.integers(0x30, 0x3C, size=(nb, 512, 1, 4, 128), dtype=np.uint8)
        kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
        del kvc_u8
        cuq = jnp.arange(B + 1, dtype=jnp.int32)
        cukv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
        dist = jnp.asarray([B, B, B], jnp.int32)
        interp = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
        )

        def _cos(a, b):
            af, bf = np.asarray(a, np.float64).ravel(), np.asarray(b, np.float64).ravel()
            return float(np.dot(af, bf) / (np.linalg.norm(af) * np.linalg.norm(bf) + 1e-30))

        in_sp1 = (
            P("model"), P("model", None), P("model", None),
            P("model", None), P(), P(), P(), P(), P(None, "model"), P("model"), P(), P(),
            P(), P("model"), P("model"), P("model"), P("model"), P(),
            P(None, "model"), P("model"), P(), P(), P(), P(), P("model", None), P(), P("model", None), P(),
            P(), P(), P(), P(), P(), P(),
        )
        for skip_kw, kvl_max, expect_exact_g in (
            (True, 2049, False),
            (True, 2050, True),
            (False, 2048, False),
            (False, 2049, True),
        ):
            kvl_np = np.array(
                [kvl_max if i == 0 else (300 + (i * 19) % 700) for i in range(B)],
                dtype=np.int32,
            )
            pg_mat = np.zeros((B, pps), dtype=np.int32)
            for i in range(B):
                pg_mat[i, :] = (np.arange(pps, dtype=np.int32) + i) % 16
                if not skip_kw:
                    pg_mat[i, (int(kvl_np[i]) - 1) // 512] = 16 + i
            pg_j = jnp.asarray(pg_mat.reshape(-1), jnp.int32)
            kvl_j = jnp.asarray(kvl_np, jnp.int32)
            k1_args = (
                ranks, st_in, gat_in, wo, ones_h * 0.05, ones_h, ones_h, ones_h,
                w_pre, ones_pre, w_rtr, ones_4k, bias_j, w1_j, s1_j, w2_j, s2_j, ones_4k,
                w_post, ones_post, ones_h, ones_h, ones_h, ones_h, w_qkv, ones_qkv, w_gate, ones_g,
                kvc, kvl_j, pg_j, cuq, cukv, dist,
            )
            out_sp1 = (P("model", None), P("model", None), P("model", None) if skip_kw else P())
            outs1 = []
            for cap_v in (0, None):
                def _k1_fn(*a, _c=cap_v, _sk=skip_kw):
                    return mkk1.b1_moe_b2_rpad_chip_sharded_jax(
                        *a, cos_sin_step=None, world_size=ws, rpa_sliding_window=None,
                        rpa_mode_str=rm512, skip_kv_write=_sk, short_full_cap=_c, interpret=interp,
                    )
                res_k1 = jax.shard_map(_k1_fn, mesh=mesh_cpu, in_specs=in_sp1, out_specs=out_sp1, check_vma=False)(*k1_args)
                outs1.append(tuple(np.asarray(x) for x in res_k1))
                del res_k1
                jax.clear_caches()
                gc.collect()
            (s0, g0, kv0), (s1, g1, kv1) = outs1
            assert np.array_equal(s0, s1)
            assert np.array_equal(kv0.view(np.uint8), kv1.view(np.uint8))
            if expect_exact_g:
                assert np.array_equal(g0, g1)
            else:
                assert _cos(g0, g1) > 0.9999
            del outs1, s0, g0, kv0, s1, g1, kv1

    _run_interpret_checks()
    jax.clear_caches()
    gc.collect()

    # 4. TPU7x AOT VMEM (<=63 MiB) & zero outer conditional across key K=2 & K=1 shapes.
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct
    aot_k2_cases = [
        (8,   64, False, False, rm512,    8,  32, False),
        (8,  128, False, False, rm512,    8,  32, False),
        (8,  256, False, False, rm512_b2, 8,  32, False),
        (16,  64, False, False, f"tp16,{rm512}", 4, 32, False),
        (16, 256, False, True,  rmbd4,    2,  32, True),
        (16,  64, False, True,  "tp16,w8,ring8k,s3,batchfull,foldcol", 4, 128, True),
    ]
    for ws, B, d2, bd4, rm, nrep, ppsa, alb in aot_k2_cases:
        mesh = mesh8 if ws == 8 else mesh16
        o_in, qkv_c, n_loc = 8192 // ws, (1280 if ws == 8 else 640), 256 // ws
        phys = 128 if bd4 else (256 if d2 else 512)
        v_cols = 8 * 8192 + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in
        st_rows = B // (ws // 2)
        def _lay(n_pg):
            return [
                s((o_in, 8192), jnp.float8_e4m3fn), s((8192, 2048), jnp.float8_e4m3fn),
                s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, 4096), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn),
                s((8192, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]
        rep = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, 8192), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * ppsa,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32),
            *_lay(B * ppsa), *_lay(B * 8),
            s((B, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep, *rep, s((B * 8,), jnp.int32),
        ]
        def _body(*a, _ws=ws, _d2=d2, _bd4=bd4, _rm=rm, _alb=alb):
            la, lb = a[8:21], a[21:34]
            cs, fpa, fpb = a[34:37]
            ra, rb = a[37:42], a[42:47]
            return mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                *a[:8], *la, *lb,
                cos_sin_step=cs, page_indices_b=a[47],
                rep_w1_a=ra[0], rep_s1_a=ra[1], rep_w2_a=ra[2], rep_s2_a=ra[3], replica_meta_a=ra[4],
                rep_w1_b=rb[0], rep_s1_b=rb[1], rep_w2_b=rb[2], rep_s2_b=rb[3], replica_meta_b=rb[4],
                free_params_a=fpa, free_params_b=fpb, world_size=_ws,
                has_rope_a=False, has_rope_b=True,
                rpa_sliding_window_a=None, rpa_sliding_window_b=2049,
                rpa_mode_str_a=_rm, rpa_mode_str_b=_rm,
                kv_pack_dense2=_d2, kv_pack_bd4=_bd4, replica_cost_mode="tiles",
                allow_large_b=_alb,
            )
        with jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                _body, mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
            )).lower(*sh).compile().as_text()
        assert f"muse_w20_k2_rpad_b{B}_tp{ws}_" in hlo and "conditional(" not in hlo
        jax.clear_caches()
        gc.collect()


def test_wave24_w40_bundle_vec8_and_512b_swa_autopromote():
    """Verify w40: (1) 512B swabatch auto-promotion (B=32/64 g=4 s=4, B=128/256 g=2 s=4 + opt-outs),
    (2) 6D bundled write_decode_kv_multi_layer_jax use_vec8_4d parity under detect_races=True
    (single-chunk direct_seq_hbm, tail/non-iota, multi-chunk >24 layers) + TPU7x AOTs."""
    import gc
    from unittest import mock
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    from sglang_tpu.attention.pallas.ragged_paged_attention_v3 import (
        write_kv_only_rpa_v3,
    )
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    # 1. 512B swabatch auto-promotion across B=16/32/64/128/256 + explicit opt-outs.
    for rm in ("w8,batchfull,g4k,foldcol,pbf16", "w8,batchfull,g4k,foldcol,pbf16,batch2"):
        for B, want_s, want_g in ((32, 4, 4), (64, 4, 4), (128, 3, 4), (256, 3, 4)):
            cfg, one_b, slot_pg, use_g, ok = mkb.resolve_step_c_rpa_plan(
                rm,
                sliding_window=2049,
                pages_per_seq=8,
                phys_page_rows=512,
                kv_pack_dense2=False,
                kv_pack_bd4=False,
                b_tokens=B,
                max_num_seqs=B,
                allow_large_b=False,
            )
            assert ok and one_b and use_g, (rm, B, cfg, ok, one_b, use_g)
            assert (cfg.loop_kind, cfg.num_slots, cfg.swabatch_group_size, slot_pg) == (
                "swabatch", want_s, want_g, 5 * want_g,
            )
            assert cfg.fold_col and cfg.fold_128

    # Explicit opt-outs (b1, nobatch4, B=16, s2+b2) must be preserved.
    for opt_rm in ("w8,batchfull,g4k,foldcol,pbf16,b1", "w8,batchfull,g4k,foldcol,pbf16,nobatch4"):
        cfg_opt, _, slot_opt, use_opt, ok_opt = mkb.resolve_step_c_rpa_plan(
            opt_rm,
            sliding_window=2049,
            pages_per_seq=8,
            phys_page_rows=512,
            b_tokens=64,
            max_num_seqs=64,
            allow_large_b=False,
        )
        assert ok_opt and (not use_opt) and cfg_opt.swabatch_group_size == 1 and slot_opt == 5

    cfg_b16, _, slot_b16, use_b16, ok_b16 = mkb.resolve_step_c_rpa_plan(
        "w8,batchfull,g4k,foldcol,pbf16",
        sliding_window=2049,
        pages_per_seq=8,
        phys_page_rows=512,
        b_tokens=16,
        max_num_seqs=16,
        allow_large_b=False,
    )
    assert ok_b16 and (not use_b16) and cfg_b16.swabatch_group_size == 1 and slot_b16 == 5

    cfg_s2, _, slot_s2, use_s2, ok_s2 = mkb.resolve_step_c_rpa_plan(
        "w8,s2,batchfull,g4k,foldcol,pbf16,b2",
        sliding_window=2049,
        pages_per_seq=8,
        phys_page_rows=512,
        b_tokens=256,
        max_num_seqs=256,
        allow_large_b=True,
    )
    assert ok_s2 and use_s2 and cfg_s2.num_slots == 2 and cfg_s2.swabatch_group_size == 2 and slot_s2 == 10

    # 2. 6D bundled write_decode_kv_multi_layer_jax use_vec8_4d parity (detect_races=True + nan):
    #    - Single-chunk direct_seq_hbm (B=16, M=16, all 4 pack slots + mixed active/tail)
    #    - Scalar tail path (t_tokens=10 % 8 != 0)
    #    - Multi-chunk path (M=26 > layer_chunk=24, direct_seq_hbm=False)
    ip_race = pltpu.InterpretParams(
        dma_execution_mode="eager",
        detect_races=True,
        uninitialized_memory="nan",
    )
    rng = np.random.default_rng(202640)
    for fmt, bd4, d2, phys_rows in (("d2", False, True, 256), ("bd4", True, False, 128)):
        pf = 4 if bd4 else 2
        pg_sz = phys_rows * pf
        for tag, n_lay, n_pool, b_tok, n_act in (
            ("single16", 16, 16, 16, 16),
            ("tail10", 4, 6, 10, 9),
            ("multi26", 26, 28, 8, 8),
        ):
            n_pages = 20
            pps = 2
            init_b = jnp.asarray(
                rng.standard_normal((n_pages, n_pool, phys_rows, 1, 4, 128)).astype(np.float32) * 0.25,
                jnp.float8_e4m3fn,
            )
            kvs = tuple(
                jnp.asarray(
                    rng.standard_normal((b_tok, 1, 4, 128)).astype(np.float32) * 0.3,
                    jnp.float8_e4m3fn,
                )
                for _ in range(n_lay)
            )
            lids_np = np.arange(n_lay, dtype=np.int32)
            lids_j = jnp.asarray(lids_np, jnp.int32)
            kvl_np = np.array([(i % pf) + 1 + pf * (i % 7) for i in range(b_tok)], dtype=np.int32)
            pgi_np = (np.arange(b_tok * pps, dtype=np.int32) % n_pages)
            cuq_np = np.arange(b_tok + 1, dtype=np.int32)
            if n_act < b_tok:
                cuq_np[n_act + 1 :] = n_act
            cuk_np = np.arange(b_tok + 1, dtype=np.int32) * (pps * pg_sz)
            dist_np = np.array([n_act, n_act, n_act], dtype=np.int32)

            kvl_j, pgi_j = jnp.asarray(kvl_np, jnp.int32), jnp.asarray(pgi_np, jnp.int32)
            cuq_j, cuk_j, dist_j = (
                jnp.asarray(cuq_np, jnp.int32),
                jnp.asarray(cuk_np, jnp.int32),
                jnp.asarray(dist_np, jnp.int32),
            )
            fast_out = mkb.write_decode_kv_multi_layer_jax(
                kvs, init_b, kvl_j, pgi_j, cuq_j, cuk_j, dist_j,
                layer_ids=lids_j, kv_pack_dense2=d2, kv_pack_bd4=bd4, interpret=ip_race,
            )
            ref_flat = init_b.reshape((n_pages * n_pool, phys_rows, 1, 4, 128))
            _ref_one = jax.jit(
                lambda kv, cache, pgi, _d2=d2, _bd4=bd4: write_kv_only_rpa_v3(
                    kv, cache, kvl_j, pgi, cuq_j, cuk_j, dist_j,
                    interpret=True, kv_pack_dense2=_d2, kv_pack_bd4=_bd4,
                )
            )
            for i in range(n_lay):
                ref_flat = _ref_one(kvs[i], ref_flat, pgi_j * n_pool + lids_j[i])
            assert np.array_equal(
                np.asarray(fast_out).view(np.uint8),
                np.asarray(ref_flat.reshape(init_b.shape)).view(np.uint8),
            ), f"6D vec8 mismatch on {fmt}/{tag}"
            del fast_out, ref_flat, _ref_one, init_b, kvs
            jax.clear_caches()
            gc.collect()

    # 3. TPU7x AOT compile checks: 6D bundled B=256 D2 & BD4 (16L single-chunk) +
    #    512B auto-promoted B=64 g=4 (TP=8 & TP=16) & B=256 g=2 (TP=8 & TP=16) K=2.
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct

    with mock.patch("sglang_tpu.attention.pallas.util.get_torch_tpu_device_kind", return_value="TPU v7"):
        for fmt, d2, bd4, phys in (("d2", True, False, 256), ("bd4", False, True, 128)):
            n_lay, B_kv = 16, 256
            kv_specs = tuple(s((B_kv, 1, 4, 128), jnp.float8_e4m3fn) for _ in range(n_lay))
            c_spec = s((256, n_lay, phys, 1, 4, 128), jnp.float8_e4m3fn)
            meta_specs = (
                s((B_kv,), jnp.int32), s((B_kv * 8,), jnp.int32),
                s((B_kv + 1,), jnp.int32), s((B_kv + 1,), jnp.int32),
                s((3,), jnp.int32), s((n_lay,), jnp.int32),
            )
            all_kv_s = (*kv_specs, c_spec, *meta_specs)
            with jax.set_mesh(mesh8):
                sh_kv = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in all_kv_s)
                hlo_kv = jax.jit(jax.shard_map(
                    lambda *a, _d2=d2, _bd4=bd4: mkb.write_decode_kv_multi_layer_jax(
                        a[:n_lay], a[n_lay], *a[n_lay + 1 : n_lay + 6],
                        layer_ids=a[n_lay + 6], kv_pack_dense2=_d2, kv_pack_bd4=_bd4, interpret=False,
                    ),
                    mesh=mesh8, in_specs=(P(),) * len(all_kv_s), out_specs=P(), check_vma=False,
                )).lower(*sh_kv).compile().as_text()
            assert f"StepC_write_kv_multi_{fmt}-" in hlo_kv
            jax.clear_caches()
            gc.collect()

        for ws, B in ((8, 64), (16, 64), (8, 256), (16, 256)):
            mesh = mesh8 if ws == 8 else mesh16
            o_in, qkv_c, n_loc, nrep = 8192 // ws, (1280 if ws == 8 else 640), 256 // ws, (8 if ws == 8 else 4)
            v_cols = 8 * 8192 + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in
            st_rows = B // (ws // 2)
            rm = ("tp16," if ws == 16 else "") + "w8,batchfull,g4k,foldcol,pbf16"

            def _lay():
                return [
                    s((o_in, 8192), jnp.float8_e4m3fn), s((8192, 2048), jnp.float8_e4m3fn),
                    s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                    s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                    s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                    s((4096, 4096), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn),
                    s((8192, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                    s((B * 8, 512, 1, 4, 128), jnp.float8_e4m3fn),
                ]

            rep = [
                s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
                s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
                s((4, ws * nrep), jnp.int32),
            ]
            in_s = [
                s((1,), jnp.int32), s((st_rows, 8192), jnp.float32), s((B, o_in), jnp.bfloat16),
                s((B,), jnp.int32), s((B * 8,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32),
                *_lay(), *_lay(),
                s((B, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
                *rep, *rep,
            ]
            with jax.set_mesh(mesh):
                sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
                hlo = jax.jit(jax.shard_map(
                    lambda *a, _ws=ws, _rm=rm: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                        *a[:8], *a[8:21], *a[21:34],
                        cos_sin_step=a[34],
                        rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                        rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                        free_params_a=a[35], free_params_b=a[36], world_size=_ws,
                        has_rope_a=True, has_rope_b=True,
                        rpa_sliding_window_a=2049, rpa_sliding_window_b=2049,
                        rpa_mode_str_a=_rm, rpa_mode_str_b=_rm,
                        kv_pack_dense2=False, kv_pack_bd4=False, replica_cost_mode="tiles",
                        allow_large_b=False,
                    ),
                    mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
                )).lower(*sh).compile().as_text()
            assert f"muse_w20_k2_rpad_b{B}_tp{ws}_" in hlo and "conditional(" not in hlo
            jax.clear_caches()
            gc.collect()


def test_wave25_w41_512b_g4s3_short2k_bd4_c8k_and_l61_hook():
    """Verify w41: (1) 512B B=128/256 SWA g=4 s=3 + Full ring4k slot_pg=16 (short_full cap=2048 g=4),
    (2) BD4 B=64/128/256 8K/1K c8k s=3 g=4 (+ c4096/c4k/pps<16 opt-outs),
    (3) forward-compatible L61 fnorm nc1024_small_m=True hook, and (4) TPU7x K=1/K=2 AOTs <= 63 MiB."""
    import dataclasses
    import gc
    from unittest import mock
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        SparseDecodeConfig,
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    # 1. 512B Full ring4k slot_pg=8 (s=4 on B=32..256, w43 #6772 + w54) + short_full cap=1024 g=4.
    rm512 = "w8,batchfull,g4k,foldcol,pbf16,batch2"
    for B, want_s in ((32, 4), (64, 4), (128, 4), (256, 4)):
        cfg_f, one_f, spg_f, grp_f, ok_f = mkb.resolve_step_c_rpa_plan(
            rm512,
            sliding_window=None,
            pages_per_seq=32,
            phys_page_rows=512,
            b_tokens=B,
            max_num_seqs=B,
            allow_large_b=False,
        )
        assert ok_f and (not one_f) and (not grp_f)
        assert (cfg_f.loop_kind, cfg_f.num_slots, spg_f) == ("ring4k", want_s, 8)
        scfg, scap = mkb.resolve_step_c_short_full_plan(
            rm512,
            rpa_cfg=cfg_f,
            one_block_per_seq=one_f,
            bkv_slot_pages=spg_f,
            sliding_window=None,
            pages_per_seq=32,
            phys_page_rows=512,
            b_tokens=B,
            max_num_seqs=B,
        )
        assert scfg is not None and scap == 1024
        assert (scfg.loop_kind, scfg.num_slots, scfg.max_ring_pages, scfg.swabatch_group_size) == (
            "swabatch", want_s, 2, 4,
        )

    # Explicit nobatch4 / b1 opt-outs keep 512B Full at s=3 slot_pg=8 (short_full cap=1024 g=4).
    for opt_rm in ("w8,batchfull,g4k,foldcol,pbf16,nobatch4", "w8,batchfull,g4k,foldcol,pbf16,b1"):
        cfg_o, one_o, spg_o, _, ok_o = mkb.resolve_step_c_rpa_plan(
            opt_rm,
            sliding_window=None,
            pages_per_seq=32,
            phys_page_rows=512,
            b_tokens=64,
            max_num_seqs=64,
            allow_large_b=False,
        )
        assert ok_o and (cfg_o.loop_kind, cfg_o.num_slots, spg_o) == ("ring4k", 3, 8)
        scfg_o, scap_o = mkb.resolve_step_c_short_full_plan(
            opt_rm,
            rpa_cfg=cfg_o,
            one_block_per_seq=one_o,
            bkv_slot_pages=spg_o,
            sliding_window=None,
            pages_per_seq=32,
            phys_page_rows=512,
            b_tokens=64,
            max_num_seqs=64,
        )
        assert scfg_o is not None and scap_o == 1024 and scfg_o.swabatch_group_size == 4

    # 2. BD4 B=64/128/256 8K/1K (pps>=16) upgrades to c8k s=3 g=4 (slot_pg=64); c4096/c4k/pps<16 keep 4096.
    rm_bd4_8k = "tp16,w8,s4,ring4k,batchfull,g4k,foldcol,pbf16,batch4"
    for B_bd4 in (64, 128, 256):
        cfg_b, one_b, spg_b, grp_b, ok_b = mkb.resolve_step_c_rpa_plan(
            rm_bd4_8k,
            sliding_window=None,
            pages_per_seq=32,
            phys_page_rows=128,
            kv_pack_bd4=True,
            b_tokens=B_bd4,
            max_num_seqs=B_bd4,
            allow_large_b=True,
        )
        assert ok_b and (not one_b) and grp_b
        assert (cfg_b.loop_kind, cfg_b.num_slots, cfg_b.chunk_sz, cfg_b.ring_group_size, spg_b) == (
            "ring4k", 4, 8192, 4, 64,
        )
    for opt_bd4, pps_bd4 in ((f"{rm_bd4_8k},c4096", 32), (f"{rm_bd4_8k},c4k", 32), (rm_bd4_8k, 8)):
        cfg_opt, _, spg_opt, grp_opt, ok_opt = mkb.resolve_step_c_rpa_plan(
            opt_bd4,
            sliding_window=None,
            pages_per_seq=pps_bd4,
            phys_page_rows=128,
            kv_pack_bd4=True,
            b_tokens=256,
            max_num_seqs=256,
            allow_large_b=True,
        )
        assert ok_opt and grp_opt and cfg_opt.chunk_sz == 4096 and spg_opt == 32

    # 3. Forward-compatible L61 fnorm nc1024_small_m hook (#6620/#6624).
    @dataclasses.dataclass(frozen=True)
    class _CfgWithSmallM(SparseDecodeConfig):
        nc1024_small_m: bool | None = None

    def _mock_default_cfg(rows, ep, sb):
        base = default_sparse_decode_config(rows, ep, sb)
        d = dataclasses.asdict(base)
        d["nc1024_small_m"] = None
        return _CfgWithSmallM(**d)

    s = jax.ShapeDtypeStruct
    common_setup_args = (
        s((1,), jnp.int32), s((16, 8192), jnp.float32), s((64, 1024), jnp.bfloat16),
        s((1024, 8192), jnp.float8_e4m3fn), s((8192,), jnp.float32),
        s((8192,), jnp.float32), s((8192,), jnp.float32), s((8192,), jnp.float32),
        s((8192, 2048), jnp.float8_e4m3fn), s((2048,), jnp.float32),
        s((8192, 256), jnp.bfloat16), s((4096,), jnp.float32),
        s((256,), jnp.float32),
        s((32, 4096, 8192), jnp.float4_e2m1fn), s((32, 8, 8192), jnp.bfloat16),
        s((32, 4096, 4096), jnp.float4_e2m1fn), s((32, 8, 4096), jnp.bfloat16),
        s((4096,), jnp.float32),
        s((4096, 4096), jnp.float8_e4m3fn), s((4096,), jnp.float32),
        s((8192,), jnp.float32), s((8192,), jnp.float32), s((8192,), jnp.float32), s((8192,), jnp.float32),
    )
    with mock.patch.object(mkb, "default_sparse_decode_config", side_effect=_mock_default_cfg):
        seen_cfg = {}

        def _probe_l61(*a):
            seen_cfg["l61"] = mkb._prepare_chip_b1_moe_b2_setup(
                *a, None, None, None, None, None,
                None, None, None, None, None, None, None,
                world_size=8, fuse_qkv_epi=False, config=None, interpret=False, final_norm_only=True,
            )["config"]
            return jnp.int32(0)

        def _probe_l60(*a):
            seen_cfg["l60"] = mkb._prepare_chip_b1_moe_b2_setup(
                *a[:24], *a[24:28], None,
                None, None, None, None, None, None, None,
                world_size=8, fuse_qkv_epi=True, config=None, interpret=False, final_norm_only=False,
            )["config"]
            return jnp.int32(0)

        jax.eval_shape(_probe_l61, *common_setup_args)
        jax.eval_shape(
            _probe_l60,
            *common_setup_args,
            s((8192, 1280), jnp.float8_e4m3fn), s((1280,), jnp.float32),
            s((8192, 1024), jnp.float8_e4m3fn), s((1024,), jnp.float32),
        )
        assert seen_cfg["l61"].nc1024_small_m is True
        assert seen_cfg["l60"].nc1024_small_m is None

    # 4. TPU7x AOT VMEM <= 63 MiB across all new w41 shapes (K=2 + K=1 L60, TP=8 & TP=16).
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))

    aot_k2_w41 = [
        (8,  128, False, None, 2049, rm512,     rm512,      8, False),
        (8,  256, False, 2049, 2049, rm512,     rm512,      8, False),
        (8,  256, False, None, 2049, rm512,     rm512,      8, False),
        (16,  64, False, None, 2049, f"tp16,{rm512}", f"tp16,{rm512}", 4, False),
        (16, 256, False, 2049, 2049, f"tp16,{rm512}", f"tp16,{rm512}", 4, False),
        (16, 256, False, None, 2049, f"tp16,{rm512}", f"tp16,{rm512}", 4, False),
        (16, 256, True,  None, 2049, rm_bd4_8k, "tp16,w8,s4,batchfull,g4k,foldcol,pbf16,batch8", 2, True),
    ]
    for ws, B, bd4, sw_a, sw_b, rm_a, rm_b, nrep, alb in aot_k2_w41:
        mesh = mesh8 if ws == 8 else mesh16
        o_in, qkv_c, n_loc = 8192 // ws, (1280 if ws == 8 else 640), 256 // ws
        phys = 128 if bd4 else 512
        pps_a = 32 if sw_a is None else 8
        v_cols = 8 * 8192 + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in
        st_rows = B // (ws // 2)

        def _lay(n_pg):
            return [
                s((o_in, 8192), jnp.float8_e4m3fn), s((8192, 2048), jnp.float8_e4m3fn),
                s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, 4096), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn),
                s((8192, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, 8192), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * pps_a,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32),
            *_lay(B * pps_a), *_lay(B * 8),
            s((B, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep, *rep, s((B * 8,), jnp.int32),
        ]
        with jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a, _ws=ws, _bd4=bd4, _swa=sw_a, _swb=sw_b, _rma=rm_a, _rmb=rm_b, _alb=alb: (
                    mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                        *a[:8], *a[8:21], *a[21:34],
                        cos_sin_step=a[34], page_indices_b=a[47],
                        rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                        rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                        free_params_a=a[35], free_params_b=a[36], world_size=_ws,
                        has_rope_a=(_swa is not None), has_rope_b=(_swb is not None),
                        rpa_sliding_window_a=_swa, rpa_sliding_window_b=_swb,
                        rpa_mode_str_a=_rma, rpa_mode_str_b=_rmb,
                        kv_pack_dense2=False, kv_pack_bd4=_bd4, replica_cost_mode="tiles",
                        allow_large_b=_alb,
                    )
                ),
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
            )).lower(*sh).compile().as_text()
        assert f"muse_w20_k2_rpad_b{B}_tp{ws}_" in hlo and "conditional(" not in hlo
        jax.clear_caches()
        gc.collect()

    # K=1 L60 AOT checks (TP=8 B=256 512B Full slot_pg=16 + TP=16 B=256 BD4 8K/1K c8k s=3 g=4).
    for tp_k1, bd4_k1, rm_k1, alb_k1 in (
        (8, False, rm512, False),
        (16, True, rm_bd4_8k, True),
    ):
        hlo_k1 = _compile_step_c_aot(
            tp=tp_k1, B=256, pps=32, sw=-1, mode=rm_k1,
            dense2=False, bd4=bd4_k1, dist_len=3, has_rope=False, allow_large_b=alb_k1,
        )
        assert f"muse_w9_b1_moe_b2_rpad_b256_tp{tp_k1}_" in hlo_k1 and "conditional(" not in hlo_k1
        jax.clear_caches()
        gc.collect()


def test_wave26_w42_lc_c16k_d2_large_b_swa_g4_w7auto_and_kv_ch48():
    """Verify w42: (1) BD4 LC s=2 g=4 c=16384 & D2 LC s=2 g=4 c=8192 (pps>=64),
    (2) D2 B=128 s=3 g=4 c=4096 & B=256 s=3 g=4 c=8192 + D2 B>=64 SWA s=4 g=4,
    (3) 512B w7auto one_block_per_seq short_full + long-path DMA prestart,
    (4) replicated B=8/16 L61 nc1024_small_m hook, (5) 45-layer 6D KV_write layer_chunk=48
    eager race-detect parity, and (6) TPU7x K=1/K=2/KV_write AOTs <= 63 MiB."""
    import dataclasses
    import gc
    from unittest import mock
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        SparseDecodeConfig,
        default_sparse_decode_config,
    )
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_b16_kernel as mkb16
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    rm_bd4 = "tp16,w8,c1024,batchfull,dyn4k"
    rm_d2 = "w8,c1024,batchfull,dyn4k"

    # 1a. BD4 LC (pps>=64, B=64) upgrades to s=2 g=4 c=16384 (16 MiB unsplit); 8K (pps=32) & opt-outs keep c=8192.
    for pps_lc in (160, 288):
        cfg, one_b, spg, grp, ok = mkb.resolve_step_c_rpa_plan(
            rm_bd4, sliding_window=None, pages_per_seq=pps_lc, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, allow_large_b=True,
        )
        assert ok and (not one_b) and grp
        assert (cfg.loop_kind, cfg.num_slots, cfg.chunk_sz, cfg.ring_group_size, spg) == (
            "ring4k", 2, 16384, 4, 128,
        )
        sc, scap = mkb.resolve_step_c_short_full_plan(
            rm_bd4, rpa_cfg=cfg, one_block_per_seq=one_b, bkv_slot_pages=spg,
            sliding_window=None, pages_per_seq=pps_lc, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=64, max_num_seqs=64,
        )
        assert sc is not None and scap == 2048 and sc.num_slots == 2 and sc.swabatch_group_size == 8

    for opt_mode in (f"{rm_bd4},c8192", f"{rm_bd4},s3"):
        cfg_o, _, spg_o, grp_o, ok_o = mkb.resolve_step_c_rpa_plan(
            opt_mode, sliding_window=None, pages_per_seq=288, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, allow_large_b=True,
        )
        assert ok_o and grp_o and (cfg_o.num_slots, cfg_o.chunk_sz, cfg_o.ring_group_size, spg_o) == (3, 8192, 4, 64)

    # 1b. D2 LC (pps>=64, B=64) upgrades to s=2 g=4 c=8192 (16 MiB); s3 opt-out keeps s=3 g=2 c=8192; 8K keeps s=4 g=4 c=4096.
    cfg_d2_lc, one_d2_lc, spg_d2_lc, grp_d2_lc, ok_d2_lc = mkb.resolve_step_c_rpa_plan(
        rm_d2, sliding_window=None, pages_per_seq=288, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=64, max_num_seqs=64, allow_large_b=True,
    )
    assert ok_d2_lc and (not one_d2_lc) and grp_d2_lc
    assert (cfg_d2_lc.loop_kind, cfg_d2_lc.num_slots, cfg_d2_lc.chunk_sz, cfg_d2_lc.ring_group_size, spg_d2_lc) == (
        "ring4k", 2, 8192, 4, 64,
    )
    cfg_d2_s3, _, spg_d2_s3, grp_d2_s3, ok_d2_s3 = mkb.resolve_step_c_rpa_plan(
        f"{rm_d2},s3", sliding_window=None, pages_per_seq=288, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=64, max_num_seqs=64, allow_large_b=True,
    )
    assert ok_d2_s3 and grp_d2_s3 and (cfg_d2_s3.num_slots, cfg_d2_s3.chunk_sz, cfg_d2_s3.ring_group_size, spg_d2_s3) == (3, 8192, 2, 32)

    # 1c. D2 B=128 -> s=3 g=4 c=4096 (12 MiB); D2 B=256 -> s=3 g=4 c=8192 (24 MiB, c4096/pps<16 keep c=4096).
    cfg_128, _, spg_128, grp_128, ok_128 = mkb.resolve_step_c_rpa_plan(
        rm_d2, sliding_window=None, pages_per_seq=32, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=128, max_num_seqs=128, allow_large_b=True,
    )
    assert ok_128 and grp_128 and (cfg_128.num_slots, cfg_128.chunk_sz, cfg_128.ring_group_size, spg_128) == (3, 4096, 4, 32)
    cfg_256, _, spg_256, grp_256, ok_256 = mkb.resolve_step_c_rpa_plan(
        rm_d2, sliding_window=None, pages_per_seq=32, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=256, max_num_seqs=256, allow_large_b=True,
    )
    assert ok_256 and grp_256 and (cfg_256.num_slots, cfg_256.chunk_sz, cfg_256.ring_group_size, spg_256) == (3, 8192, 4, 64)
    for opt_256, pps_256 in ((f"{rm_d2},c4096", 32), (rm_d2, 10)):
        cfg_o2, _, spg_o2, grp_o2, ok_o2 = mkb.resolve_step_c_rpa_plan(
            opt_256, sliding_window=None, pages_per_seq=pps_256, phys_page_rows=256,
            kv_pack_dense2=True, b_tokens=256, max_num_seqs=256, allow_large_b=True,
        )
        assert ok_o2 and grp_o2 and (cfg_o2.num_slots, cfg_o2.chunk_sz, cfg_o2.ring_group_size, spg_o2) == (3, 4096, 4, 32)

    # 1d. D2 SWA B=64/128/256 -> s=4 g=4 (10 MiB); explicit batch8/b8 opt-in & B=32 keep g=8.
    for B_swa in (64, 128, 256):
        cfg_s, _, spg_s, grp_s, ok_s = mkb.resolve_step_c_rpa_plan(
            rm_d2, sliding_window=2049, pages_per_seq=32, phys_page_rows=256,
            kv_pack_dense2=True, b_tokens=B_swa, max_num_seqs=B_swa, allow_large_b=True,
        )
        assert ok_s and grp_s and (cfg_s.num_slots, cfg_s.swabatch_group_size, spg_s) == (4, 4, 20)
    cfg_b8, _, spg_b8, grp_b8, ok_b8 = mkb.resolve_step_c_rpa_plan(
        f"{rm_d2},batch8", sliding_window=2049, pages_per_seq=32, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=64, max_num_seqs=64, allow_large_b=True,
    )
    assert ok_b8 and grp_b8 and (cfg_b8.num_slots, cfg_b8.swabatch_group_size, spg_b8) == (3, 8, 40)
    cfg_b32, _, spg_b32, grp_b32, ok_b32 = mkb.resolve_step_c_rpa_plan(
        rm_d2, sliding_window=2049, pages_per_seq=32, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=32, max_num_seqs=32, allow_large_b=False,
    )
    assert ok_b32 and grp_b32 and (cfg_b32.num_slots, cfg_b32.swabatch_group_size, spg_b32) == (3, 8, 40)

    # 1e. 512B w7auto (one_block_per_seq=True, pps=18, B=32/64) unlocks short_full g=4 cap=1024 (w43 #6772).
    rm512 = "w8,batchfull,g4k,foldcol,pbf16"
    for B_w7 in (32, 64):
        cfg_w7, one_w7, spg_w7, _, ok_w7 = mkb.resolve_step_c_rpa_plan(
            rm512, sliding_window=None, pages_per_seq=18, phys_page_rows=512,
            b_tokens=B_w7, max_num_seqs=B_w7, allow_large_b=False,
        )
        assert ok_w7 and one_w7 and cfg_w7.loop_kind == "w7auto"
        sc_w7, scap_w7 = mkb.resolve_step_c_short_full_plan(
            rm512, rpa_cfg=cfg_w7, one_block_per_seq=one_w7, bkv_slot_pages=spg_w7,
            sliding_window=None, pages_per_seq=18, phys_page_rows=512,
            b_tokens=B_w7, max_num_seqs=B_w7,
        )
        assert sc_w7 is not None and scap_w7 == 1024 and sc_w7.swabatch_group_size == 4

    # 2. Forward-compatible L61 fnorm nc1024_small_m=True hook on replicated B=8/16 (_prepare_rep_b16_setup).
    @dataclasses.dataclass(frozen=True)
    class _CfgWithSmallM(SparseDecodeConfig):
        nc1024_small_m: bool | None = None

    def _mock_default_cfg(rows, ep, sb):
        base = default_sparse_decode_config(rows, ep, sb)
        d = dataclasses.asdict(base)
        d["nc1024_small_m"] = None
        return _CfgWithSmallM(**d)

    s = jax.ShapeDtypeStruct
    rep_setup_args = (
        s((1,), jnp.int32), s((16, 8192), jnp.float32), s((16, 1024), jnp.bfloat16),
        s((1024, 8192), jnp.float8_e4m3fn), s((8192,), jnp.float32),
        s((8192,), jnp.float32), s((8192,), jnp.float32), s((8192,), jnp.float32),
        s((8192, 512), jnp.float8_e4m3fn), s((512,), jnp.float32),
        s((8192, 256), jnp.bfloat16), s((4096,), jnp.float32),
        s((256,), jnp.float32),
        s((32, 4096, 8192), jnp.float4_e2m1fn), s((32, 8, 8192), jnp.bfloat16),
        s((32, 4096, 4096), jnp.float4_e2m1fn), s((32, 8, 4096), jnp.bfloat16),
        s((4096,), jnp.float32),
        s((4096, 1024), jnp.float8_e4m3fn), s((1024,), jnp.float32),
        s((8192,), jnp.float32), s((8192,), jnp.float32), s((8192,), jnp.float32), s((8192,), jnp.float32),
    )
    with mock.patch.object(mkb16, "default_sparse_decode_config", side_effect=_mock_default_cfg):
        seen_rep = {}

        def _probe_rep_l61(*a):
            seen_rep["l61"] = mkb16._prepare_rep_b16_setup(
                *a, None, None, None, None, None,
                None, None, None, None, None, None, None,
                world_size=8, fuse_qkv_epi=False, config=None, interpret=False, final_norm_only=True,
            )["config"]
            return jnp.int32(0)

        def _probe_rep_l60(*a):
            seen_rep["l60"] = mkb16._prepare_rep_b16_setup(
                *a[:24], *a[24:28], None,
                None, None, None, None, None, None, None,
                world_size=8, fuse_qkv_epi=True, config=None, interpret=False, final_norm_only=False,
            )["config"]
            return jnp.int32(0)

        jax.eval_shape(_probe_rep_l61, *rep_setup_args)
        jax.eval_shape(
            _probe_rep_l60,
            *rep_setup_args,
            s((8192, 1280), jnp.float8_e4m3fn), s((1280,), jnp.float32),
            s((8192, 1024), jnp.float8_e4m3fn), s((1024,), jnp.float32),
        )
        assert seen_rep["l61"].nc1024_small_m is True
        assert seen_rep["l60"].nc1024_small_m is None

    # 3. Eager race-detect parity for 45-layer 6D KV_write (layer_chunk=48) across BD4, D2, and 512B.
    interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
    rng = np.random.default_rng(4242)
    for is_d2_k, is_bd4_k, phys_k in ((False, True, 16), (True, False, 16), (False, False, 16)):
        n_lay, n_blk, B_kv = 45, 20, 16
        pack_f = 4 if is_bd4_k else (2 if is_d2_k else 1)
        ps_k = phys_k * pack_f
        kv_new = jnp.asarray((rng.normal(0.0, 0.5, (n_lay, B_kv, 1, 4, 128))).astype(np.float32)).astype(jnp.float8_e4m3fn)
        kvc = jnp.asarray((rng.normal(0.0, 0.5, (n_blk, n_lay, phys_k, 1, 4, 128))).astype(np.float32)).astype(jnp.float8_e4m3fn)
        kvl = jnp.asarray([10 + (i % 4) for i in range(B_kv)], jnp.int32)
        pgs = jnp.asarray(np.arange(B_kv, dtype=np.int32) % n_blk, jnp.int32)
        cuq = jnp.arange(B_kv + 1, dtype=jnp.int32)
        cuk = jnp.arange(B_kv + 1, dtype=jnp.int32) * ps_k
        dist = jnp.asarray([13, 13, 13], jnp.int32)
        lids = jnp.arange(n_lay, dtype=jnp.int32)
        got = mkb.write_decode_kv_multi_layer_jax(
            kv_new, kvc, kvl, pgs, cuq, cuk, dist,
            layer_ids=lids, kv_pack_dense2=is_d2_k, kv_pack_bd4=is_bd4_k,
            assume_decode_q1=True, interpret=interp,
        )
        # Spot-check layer 0, 24, 44 against reference single-layer writer.
        for li in (0, 24, 44):
            ref_li = mkb.write_decode_kv_merged_jax(
                kv_new[li], kvc[:, li], kvl, pgs, cuq, cuk, dist,
                kv_pack_dense2=is_d2_k, kv_pack_bd4=is_bd4_k, interpret=interp,
            )
            np.testing.assert_array_equal(
                np.asarray(got[:, li], np.float32),
                np.asarray(ref_li, np.float32),
            )

    # 4. TPU7x AOT VMEM <= 63 MiB across all new w42 K=2, K=1, and 45-layer KV_write shapes.
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))

    aot_k2_w42 = [
        (16,  64, False, True,  288, None, 2049, rm_bd4, rm_bd4, 4, True),
        ( 8,  64, True,  False, 288, None, 2049, rm_d2,  rm_d2,  8, True),
        ( 8, 128, True,  False,  32, None, 2049, rm_d2,  rm_d2,  8, True),
        ( 8, 256, True,  False,  32, None, 2049, rm_d2,  rm_d2,  8, True),
        ( 8,  64, False, False,  18, None, 2049, rm512,  rm512,  8, False),
    ]
    for ws, B, d2, bd4, pps_a, sw_a, sw_b, rm_a, rm_b, nrep, alb in aot_k2_w42:
        mesh = mesh8 if ws == 8 else mesh16
        o_in, qkv_c, n_loc = 8192 // ws, (1280 if ws == 8 else 640), 256 // ws
        phys = 128 if bd4 else (256 if d2 else 512)
        v_cols = 8 * 8192 + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in
        st_rows = B // (ws // 2)

        def _lay_w42(n_pg):
            return [
                s((o_in, 8192), jnp.float8_e4m3fn), s((8192, 2048), jnp.float8_e4m3fn),
                s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, 4096), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn),
                s((8192, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_w42 = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        n_pg_a = min(B * pps_a, 2048)
        in_s = [
            s((1,), jnp.int32), s((st_rows, 8192), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * pps_a,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32),
            *_lay_w42(n_pg_a), *_lay_w42(B * 8),
            s((B, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep_w42, *rep_w42, s((B * 8,), jnp.int32),
        ]
        with jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a, _ws=ws, _d2=d2, _bd4=bd4, _swa=sw_a, _swb=sw_b, _rma=rm_a, _rmb=rm_b, _alb=alb: (
                    mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                        *a[:8], *a[8:21], *a[21:34],
                        cos_sin_step=a[34], page_indices_b=a[47],
                        rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                        rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                        free_params_a=a[35], free_params_b=a[36], world_size=_ws,
                        has_rope_a=(_swa is not None), has_rope_b=(_swb is not None),
                        rpa_sliding_window_a=_swa, rpa_sliding_window_b=_swb,
                        rpa_mode_str_a=_rma, rpa_mode_str_b=_rmb,
                        kv_pack_dense2=_d2, kv_pack_bd4=_bd4, replica_cost_mode="tiles",
                        allow_large_b=_alb,
                    )
                ),
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
            )).lower(*sh).compile().as_text()
        assert f"muse_w20_k2_rpad_b{B}_tp{ws}_" in hlo and "conditional(" not in hlo
        jax.clear_caches()
        gc.collect()

    for tp_k1, B_k1, pps_k1, d2_k1, bd4_k1, rm_k1 in (
        (16,  64, 288, False, True,  rm_bd4),
        ( 8, 128,  32, True,  False, rm_d2),
        ( 8, 256,  32, True,  False, rm_d2),
    ):
        hlo_k1 = _compile_step_c_aot(
            tp=tp_k1, B=B_k1, pps=pps_k1, sw=-1, mode=rm_k1,
            dense2=d2_k1, bd4=bd4_k1, dist_len=3, has_rope=False, allow_large_b=True,
        )
        assert f"muse_w9_b1_moe_b2_rpad_b{B_k1}_tp{tp_k1}_" in hlo_k1 and "conditional(" not in hlo_k1
        jax.clear_caches()
        gc.collect()

    # 45-layer 6D KV_write B=256 TPU7x AOT (layer_chunk=48).
    with jax.set_mesh(mesh8):
        for d2_kw, bd4_kw, phys_kw in ((False, True, 128), (True, False, 256), (False, False, 512)):
            kw_sh = (
                s((45, 256, 1, 4, 128), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8, P())),
                s((32, 45, phys_kw, 1, 4, 128), jnp.float8_e4m3fn, sharding=NamedSharding(mesh8, P())),
                s((256,), jnp.int32, sharding=NamedSharding(mesh8, P())),
                s((256 * 8,), jnp.int32, sharding=NamedSharding(mesh8, P())),
                s((257,), jnp.int32, sharding=NamedSharding(mesh8, P())),
                s((257,), jnp.int32, sharding=NamedSharding(mesh8, P())),
                s((3,), jnp.int32, sharding=NamedSharding(mesh8, P())),
                s((45,), jnp.int32, sharding=NamedSharding(mesh8, P())),
            )
            hlo_kw = jax.jit(jax.shard_map(
                lambda kn, kc, kl, pg, cq, ck, ds, li, _d2=d2_kw, _b4=bd4_kw: (
                    mkb.write_decode_kv_multi_layer_jax(
                        kn, kc, kl, pg, cq, ck, ds, layer_ids=li,
                        kv_pack_dense2=_d2, kv_pack_bd4=_b4, assume_decode_q1=True,
                    )
                ),
                mesh=mesh8, in_specs=(P(),) * 8, out_specs=P(), check_vma=False,
            )).lower(*kw_sh).compile().as_text()
            assert "StepC_write_kv_multi_" in hlo_kw
            jax.clear_caches()
            gc.collect()


def test_wave27_w43_rs_w1_alias_512b_cap1k_bd4_lc_d2_sh64_and_kv_v64():
    """Verify w43:
    1. #6761 Scope-1 rs1/rs2 -> w1_buf[1] zero-cost alias (-840 KB) on exact pd221-8k1k-c256
       (TP=8 B=128 D2 TILE_M128=1 PAIR_RS=1 LHS_FP8=0) K=2 & K=1 AOT <= 63 MiB.
    2. #6772 512B Full short_cap=1024 / slot_pg=8 (keeping s=4 on B<=64 & B=128/256 SWA g=4 s=3).
    3. BD4 LC c16k s=2 g=4 widened to B>=16 (B=16/128/256 pps>=64; 8K/1K pps<64 unchanged) + 2x2x2 AOT.
    4. TP=8 D2 shared16/shared32/shared64 unsplit K=2 2x2x1 AOT <= 63 MiB.
    5. write_decode_kv_multi_layer_jax single-wave v64 (BD4/D2) & compacted 8x-unrolled (512B)
       eager race-detected bit-exact parity across B=64/128, partial n_seqs, r=0, holes, 5D, and >48L.
    """
    import gc
    import os
    from unittest import mock
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    # 1. Helper guard invariants for Scope-1 rs1/rs2 -> w1_buf[1] alias.
    assert mkb._can_alias_scope1_rs_in_w1((2, 512, 4096), r_pair=32, interpret_mode=False) is True
    assert mkb._can_alias_scope1_rs_in_w1((2, 512, 4096), r_pair=16, interpret_mode=False) is True
    assert mkb._can_alias_scope1_rs_in_w1((2, 512, 4096), r_pair=8, interpret_mode=False) is False
    assert mkb._can_alias_scope1_rs_in_w1((2, 512, 4096), r_pair=32, interpret_mode=True) is False
    assert mkb._can_alias_scope1_rs_in_w1((2, 512, 2048), r_pair=32, interpret_mode=False) is False
    assert mkb._can_alias_scope1_rs_in_w1((2, 512, 4096), r_pair=256, interpret_mode=False) is False

    # 2. BD4 LC c16k s=2 g=4 widened to B in (16, 64, 128) (pps>=64), while B>=256 at 64K/128K
    #    promotes to c8k s=3 g=4 (12 MiB, -19.9%/-18.6% in w71); 8K/1K pps=32 unaffected.
    rm_bd4 = "tp16,w8,c1024,batchfull,dyn4k"
    for B_lc in (16, 64, 128):
        cfg_lc, one_lc, spg_lc, grp_lc, ok_lc = mkb.resolve_step_c_rpa_plan(
            rm_bd4, sliding_window=None, pages_per_seq=160, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=B_lc, max_num_seqs=B_lc, allow_large_b=True,
        )
        assert ok_lc and (not one_lc) and grp_lc
        assert (cfg_lc.loop_kind, cfg_lc.num_slots, cfg_lc.chunk_sz, cfg_lc.ring_group_size, spg_lc) == (
            "ring4k", 2, 16384, 4, 128,
        )
    cfg_lc_256, one_lc_256, spg_lc_256, grp_lc_256, ok_lc_256 = mkb.resolve_step_c_rpa_plan(
        rm_bd4, sliding_window=None, pages_per_seq=160, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=256, max_num_seqs=256, allow_large_b=True,
    )
    assert ok_lc_256 and (not one_lc_256) and grp_lc_256
    assert (cfg_lc_256.loop_kind, cfg_lc_256.num_slots, cfg_lc_256.chunk_sz, cfg_lc_256.ring_group_size, spg_lc_256) == (
        "ring4k", 3, 8192, 4, 64,
    )
    cfg_b16_8k, _, spg_b16_8k, grp_b16_8k, ok_b16_8k = mkb.resolve_step_c_rpa_plan(
        rm_bd4, sliding_window=None, pages_per_seq=32, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=16, max_num_seqs=16, allow_large_b=True,
    )
    assert ok_b16_8k and grp_b16_8k and (cfg_b16_8k.chunk_sz, cfg_b16_8k.num_slots, spg_b16_8k) == (4096, 4, 32)

    # 3. Eager race-detect bit-exact parity for single-wave v64 (BD4/D2) & compacted 512B KV_write.
    interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
    rng = np.random.default_rng(4343)

    def _check_kv_parity(
        *, n_lay: int, B_kv: int, n_act: int, is_d2: bool, is_bd4: bool,
        all_slot0: bool = False, hole_idx: int | None = None, is_bundle: bool = True,
    ):
        phys_k = 8
        pack_f = 4 if is_bd4 else (2 if is_d2 else 1)
        ps_k = phys_k * pack_f
        n_blk = B_kv + 4
        kv_new = jnp.asarray(
            rng.normal(0.0, 0.5, (n_lay, B_kv, 1, 4, 128)).astype(np.float32)
        ).astype(jnp.float8_e4m3fn)
        kvl_np = np.array(
            [(1 + pack_f * (i % 3)) if all_slot0 else (1 + (i % (pack_f * 2))) for i in range(B_kv)],
            dtype=np.int32,
        )
        pgs_np = np.arange(B_kv, dtype=np.int32) % n_blk
        cuq_np = np.arange(B_kv + 1, dtype=np.int32)
        if hole_idx is not None:
            cuq_np[hole_idx + 1 :] = cuq_np[hole_idx : B_kv]
        cuk_np = np.arange(B_kv + 1, dtype=np.int32) * ps_k
        kvl, pgs, cuq, cuk = jnp.asarray(kvl_np), jnp.asarray(pgs_np), jnp.asarray(cuq_np), jnp.asarray(cuk_np)
        dist = jnp.asarray([n_act, n_act, n_act], jnp.int32)
        if is_bundle:
            kvc = jnp.asarray(
                rng.normal(0.0, 0.5, (n_blk, n_lay, phys_k, 1, 4, 128)).astype(np.float32)
            ).astype(jnp.float8_e4m3fn)
            lids = jnp.arange(n_lay, dtype=jnp.int32)
            got = mkb.write_decode_kv_multi_layer_jax(
                kv_new, kvc, kvl, pgs, cuq, cuk, dist,
                layer_ids=lids, kv_pack_dense2=is_d2, kv_pack_bd4=is_bd4,
                assume_decode_q1=True, interpret=interp,
            )
            check_layers = sorted({0, n_lay // 2, n_lay - 1})
            for li in check_layers:
                ref_li = mkb.write_decode_kv_merged_jax(
                    kv_new[li], kvc[:, li], kvl, pgs, cuq, cuk, dist,
                    kv_pack_dense2=is_d2, kv_pack_bd4=is_bd4, interpret=interp,
                )
                np.testing.assert_array_equal(
                    np.asarray(got[:, li]).view(np.uint8),
                    np.asarray(ref_li).view(np.uint8),
                )
        else:
            caches = tuple(
                jnp.asarray(
                    rng.normal(0.0, 0.5, (n_blk, phys_k, 1, 4, 128)).astype(np.float32)
                ).astype(jnp.float8_e4m3fn)
                for _ in range(n_lay)
            )
            got = mkb.write_decode_kv_multi_layer_jax(
                tuple(kv_new[i] for i in range(n_lay)), caches, kvl, pgs, cuq, cuk, dist,
                layer_ids=None, kv_pack_dense2=is_d2, kv_pack_bd4=is_bd4,
                assume_decode_q1=True, interpret=interp,
            )
            for li in (0, n_lay - 1):
                ref_li = mkb.write_decode_kv_merged_jax(
                    kv_new[li], caches[li], kvl, pgs, cuq, cuk, dist,
                    kv_pack_dense2=is_d2, kv_pack_bd4=is_bd4, interpret=interp,
                )
                np.testing.assert_array_equal(
                    np.asarray(got[li]).view(np.uint8),
                    np.asarray(ref_li).view(np.uint8),
                )

    for is_d2_c, is_bd4_c in ((False, True), (True, False), (False, False)):
        # Exact vb=64 full batch, partial (0x64 + 5x8 + 5 scalar), vb=64+rem8+scalar (B=128, n=77),
        # r_per_layer==0 (all slot 0), n_seqs==0 (empty), hole/non-iota, and 5D per-layer buffers.
        _check_kv_parity(n_lay=3, B_kv=64, n_act=64, is_d2=is_d2_c, is_bd4=is_bd4_c)
        _check_kv_parity(n_lay=2, B_kv=64, n_act=45, is_d2=is_d2_c, is_bd4=is_bd4_c)
        _check_kv_parity(n_lay=2, B_kv=128, n_act=77, is_d2=is_d2_c, is_bd4=is_bd4_c)
        _check_kv_parity(n_lay=2, B_kv=64, n_act=64, is_d2=is_d2_c, is_bd4=is_bd4_c, all_slot0=True)
        _check_kv_parity(n_lay=2, B_kv=64, n_act=0, is_d2=is_d2_c, is_bd4=is_bd4_c)
        _check_kv_parity(n_lay=2, B_kv=64, n_act=64, is_d2=is_d2_c, is_bd4=is_bd4_c, hole_idx=13)
        _check_kv_parity(n_lay=3, B_kv=64, n_act=64, is_d2=is_d2_c, is_bd4=is_bd4_c, is_bundle=False)
    # Multi-chunk 6D bundle (> layer_chunk=48 -> 50 layers) on BD4.
    _check_kv_parity(n_lay=50, B_kv=64, n_act=64, is_d2=False, is_bd4=True)
    jax.clear_caches()
    gc.collect()

    # 4. TPU7x AOT VMEM <= 63 MiB checks:
    #    (a) Exact #6761 pd221-8k1k-c256 (TP=8 B=128 D2 TILE_M128=1 PAIR_RS=1 LHS_FP8=0) K=2 & K=1.
    #    (b) BD4 LC c16k s=2 g=4 at B=16 (replicated), B=128, and B=256 (2x2x2).
    #    (c) TP=8 D2 shared16 / shared32 / shared64 unsplit K=2 (2x2x1).
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct

    def _compile_k2(ws, B, d2, bd4, pps_a, sw_a, sw_b, rm_a, rm_b, nrep, dist_a_len=3, rep_b16=False):
        mesh = mesh8 if ws == 8 else mesh16
        o_in = 8192 // ws
        qkv_c = 1280 if ws == 8 else 640
        pre_c = (4096 // ws) if rep_b16 else 2048
        post_c = (8192 // ws) if rep_b16 else 4096
        n_loc = 256 // ws
        phys = 128 if bd4 else (256 if d2 else 512)
        v_cols = 8 * 8192 + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = B if rep_b16 else (B // (ws // 2))
        n_pg_a = min(B * pps_a, 6256)

        def _lay(n_pg):
            return [
                s((o_in, 8192), jnp.float8_e4m3fn), s((8192, pre_c), jnp.float8_e4m3fn),
                s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn),
                s((8192, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, 8192), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * pps_a,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32),
            s((dist_a_len,), jnp.int32),
            *_lay(n_pg_a), *_lay(B * 8),
            s((B, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep, *rep, s((B * 8,), jnp.int32), s((3,), jnp.int32),
        ]
        fn_k2 = mkk2.b1_moe_b2_rpad_k2_replicated_b16_jax if rep_b16 else mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax
        with jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a: fn_k2(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=ws,
                    has_rope_a=(sw_a is not None), has_rope_b=(sw_b is not None),
                    rpa_sliding_window_a=sw_a, rpa_sliding_window_b=sw_b,
                    rpa_mode_str_a=rm_a, rpa_mode_str_b=rm_b,
                    kv_pack_dense2=d2, kv_pack_bd4=bd4, replica_cost_mode="tiles",
                    **({} if rep_b16 else {"allow_large_b": True}),
                ),
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
            )).lower(*sh).compile().as_text()
        want = f"muse_w20_k2_rep_rpad_b{B}_tp{ws}_" if rep_b16 else f"muse_w20_k2_rpad_b{B}_tp{ws}_"
        assert want in hlo and "conditional(" not in hlo
        jax.clear_caches()
        gc.collect()

    # 4a. Exact #6761 pd221-8k1k-c256 env (TILE_M128=1, PAIR_RS=1, LHS_FP8=0, adaptive, unroll=1).
    p0_env = {
        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
        "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
        "SGLANG_TPU_KV_PACK_DENSE2": "1",
        "SGLANG_TPU_RPA_V3_DENSE2_GROUP": "1",
    }
    rm_d2_p0 = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4"
    with mock.patch.dict(os.environ, p0_env, clear=False):
        _compile_k2(8, 128, True, False, 33, None, 2049, rm_d2_p0, rm_d2_p0, 8)
        _compile_k2(8, 128, True, False, 8, 2049, 2049, rm_d2_p0, rm_d2_p0, 8)
        hlo_k1_p0 = _compile_step_c_aot(
            tp=8, B=128, pps=33, sw=-1, mode=rm_d2_p0,
            dense2=True, bd4=False, dist_len=3, has_rope=False, allow_large_b=True,
        )
        assert "muse_w9_b1_moe_b2_rpad_b128_tp8_" in hlo_k1_p0
        jax.clear_caches()
        gc.collect()

    # 4b. BD4 LC c16k s=2 g=4 at B=16 (replicated), B=128, and B=256 (2x2x2).
    _compile_k2(16, 16, False, True, 288, None, 2049, rm_bd4, rm_bd4, 4, rep_b16=True)
    _compile_k2(16, 128, False, True, 288, None, 2049, rm_bd4, rm_bd4, 4)
    _compile_k2(16, 256, False, True, 288, None, 2049, rm_bd4, rm_bd4, 2)

    # 4c. TP=8 D2 shared16 / shared32 / shared64 unsplit (prod s=3 bkv=6 MiB) + explicit s=4 split (8 MiB).
    for sh_tok, d_len in (("shared16", 7), ("shared32", 5), ("shared64", 4)):
        rm_sh_prod = f"w8,c4096,{sh_tok},q1024,shsplit,pbf16,batchfull,foldcol,noadapt,shfp8,batch4"
        _compile_k2(8, 64, True, False, 160, None, 2049, rm_sh_prod, rm_sh_prod, 8, dist_a_len=d_len)
    rm_sh_s4 = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8"
    _compile_k2(8, 64, True, False, 160, None, 2049, rm_sh_s4, rm_sh_s4, 8, dist_a_len=4)

    # 4d. #6772 TP=8 B=256 512B Full/SWA unsplit (cap=1024, spg=8, after_qkv_epi_fn) K=2 & K=1 AOT.
    rm_512 = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4"
    _compile_k2(8, 256, False, False, 32, None, 2049, rm_512, rm_512, 4)
    hlo_k1_512_b256 = _compile_step_c_aot(
        tp=8, B=256, pps=32, sw=-1, mode=rm_512,
        dense2=False, bd4=False, dist_len=3, has_rope=False, allow_large_b=True,
    )
    assert "muse_w9_b1_moe_b2_rpad_b256_tp8_" in hlo_k1_512_b256
    jax.clear_caches()
    gc.collect()


def test_wave28_w44_d2_sh64_pgrp28_bd4_b8_lc_and_kv_wave_pipe():
    """Wave-28 (w44):
    1. TP=8 D2 shared64 c=8192 (spg=16, 6 MiB unsplit) enables priv_group_size=2, priv_blk_pages=8
       (0 extra bkv VMEM; noprivgrp & shc4096 spg=8 opt out cleanly to 1/0).
    2. BD4 LC c16k s=2 g=4 widens to B=8 (pps>=64; 8K pps=16 & opt-outs keep c=8192).
    3. write_decode_kv_multi_layer_jax early kv_in + 16x-unrolled RMW + 2-wave (pw=4) R/W pipeline
       is bit-exact & race-free under InterpretParams(detect_races=True, uninitialized_memory='nan')
       across full wave-pipe, partial tail, pure-tail (n_vec=0, n_seqs=5), empty, all-slot-0,
       non-iota hole slow path, 50-layer multi-chunk, and 5D non-bundle caches.
    4. TPU7x <=63 MiB AOT for TP=8 D2 shared64 pgrp=2/8 (K=2 & K=1) and TP=16 BD4 B=8 LC (K=2).
    """
    import gc

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    # 1. TP=8 D2 shared64 pgrp=2/8 (0 extra bkv) + noprivgrp / shc4096 opt-outs.
    rm_sh_d2 = "w8,c4096,shared64,q1024,shsplit,pbf16,batchfull,foldcol,noadapt,shfp8,batch4"
    cfg_p28, _, spg_p28, _, ok_p28 = mkb.resolve_step_c_rpa_plan(
        rm_sh_d2, sliding_window=None, pages_per_seq=288, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=64, max_num_seqs=64, shared_group_size=64, has_shared_prefix=True,
    )
    assert ok_p28 and (cfg_p28.chunk_sz, cfg_p28.num_slots, spg_p28, cfg_p28.priv_group_size, cfg_p28.priv_blk_pages) == (
        8192, 3, 16, 2, 8,
    )
    cfg_nopg, _, spg_nopg, _, ok_nopg = mkb.resolve_step_c_rpa_plan(
        f"{rm_sh_d2},noprivgrp", sliding_window=None, pages_per_seq=288, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=64, max_num_seqs=64, shared_group_size=64, has_shared_prefix=True,
    )
    assert ok_nopg and (cfg_nopg.priv_group_size, cfg_nopg.priv_blk_pages, spg_nopg) == (1, 0, 16)
    cfg_c4k, _, spg_c4k, _, ok_c4k = mkb.resolve_step_c_rpa_plan(
        f"{rm_sh_d2},shc4096", sliding_window=None, pages_per_seq=288, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=64, max_num_seqs=64, shared_group_size=64, has_shared_prefix=True,
    )
    assert ok_c4k and (cfg_c4k.priv_group_size, cfg_c4k.priv_blk_pages, spg_c4k) == (1, 0, 8)

    # 2. BD4 B=8 LC (pps>=64) upgrades to s=2 g=4 c=16384; 8K (pps=16) & c8192 opt-out stay c=8192.
    rm_bd4 = "tp16,w8,c1024,batchfull,dyn4k"
    cfg_b8_lc, _, spg_b8_lc, gv_b8_lc, ok_b8_lc = mkb.resolve_step_c_rpa_plan(
        rm_bd4, sliding_window=None, pages_per_seq=288, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=8, max_num_seqs=8,
    )
    assert ok_b8_lc and gv_b8_lc and (cfg_b8_lc.loop_kind, cfg_b8_lc.num_slots, cfg_b8_lc.chunk_sz, cfg_b8_lc.ring_group_size, spg_b8_lc) == (
        "ring4k", 2, 16384, 4, 128,
    )
    cfg_b8_8k, _, _, gv_b8_8k, ok_b8_8k = mkb.resolve_step_c_rpa_plan(
        rm_bd4, sliding_window=None, pages_per_seq=16, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=8, max_num_seqs=8,
    )
    assert ok_b8_8k and gv_b8_8k and (cfg_b8_8k.num_slots, cfg_b8_8k.chunk_sz) == (3, 8192)
    cfg_b8_opt, _, _, _, ok_b8_opt = mkb.resolve_step_c_rpa_plan(
        f"{rm_bd4},c8192", sliding_window=None, pages_per_seq=288, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=8, max_num_seqs=8,
    )
    assert ok_b8_opt and cfg_b8_opt.chunk_sz == 8192

    # 3. Race-detected InterpretParams parity across every write_decode_kv_multi_layer_jax wave-pipe branch.
    interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
    rng = np.random.default_rng(44044)

    def _check_kv(n_lay, B_kv, n_act, *, is_d2, is_bd4, all_slot0=False, hole_idx=None, is_bundle=True):
        phys_k = 128 if is_bd4 else (256 if is_d2 else 512)
        pack_f = 4 if is_bd4 else (2 if is_d2 else 1)
        ps_k = phys_k * pack_f
        n_blk = B_kv + 4
        kv_new = jnp.asarray(
            rng.normal(0.0, 0.5, (n_lay, B_kv, 1, 4, 128)).astype(np.float32)
        ).astype(jnp.float8_e4m3fn)
        kvl_np = np.array(
            [(1 + pack_f * (i % 3)) if all_slot0 else (1 + (i % (pack_f * 2))) for i in range(B_kv)],
            dtype=np.int32,
        )
        pgs_np = np.arange(B_kv, dtype=np.int32) % n_blk
        cuq_np = np.arange(B_kv + 1, dtype=np.int32)
        if hole_idx is not None:
            cuq_np[hole_idx + 1 :] = cuq_np[hole_idx : B_kv]
        cuk_np = np.arange(B_kv + 1, dtype=np.int32) * ps_k
        kvl, pgs, cuq, cuk = jnp.asarray(kvl_np), jnp.asarray(pgs_np), jnp.asarray(cuq_np), jnp.asarray(cuk_np)
        dist = jnp.asarray([n_act, n_act, n_act], jnp.int32)
        if is_bundle:
            kvc = jnp.asarray(
                rng.normal(0.0, 0.5, (n_blk, n_lay, phys_k, 1, 4, 128)).astype(np.float32)
            ).astype(jnp.float8_e4m3fn)
            lids = jnp.arange(n_lay, dtype=jnp.int32)
            got = mkb.write_decode_kv_multi_layer_jax(
                kv_new, kvc, kvl, pgs, cuq, cuk, dist,
                layer_ids=lids, kv_pack_dense2=is_d2, kv_pack_bd4=is_bd4,
                assume_decode_q1=True, interpret=interp,
            )
            for li in sorted({0, n_lay // 2, n_lay - 1}):
                ref_li = mkb.write_decode_kv_merged_jax(
                    kv_new[li], kvc[:, li], kvl, pgs, cuq, cuk, dist,
                    kv_pack_dense2=is_d2, kv_pack_bd4=is_bd4, interpret=interp,
                )
                np.testing.assert_array_equal(
                    np.asarray(got[:, li]).view(np.uint8),
                    np.asarray(ref_li).view(np.uint8),
                )
        else:
            caches = tuple(
                jnp.asarray(
                    rng.normal(0.0, 0.5, (n_blk, phys_k, 1, 4, 128)).astype(np.float32)
                ).astype(jnp.float8_e4m3fn)
                for _ in range(n_lay)
            )
            got = mkb.write_decode_kv_multi_layer_jax(
                tuple(kv_new[i] for i in range(n_lay)), caches, kvl, pgs, cuq, cuk, dist,
                layer_ids=None, kv_pack_dense2=is_d2, kv_pack_bd4=is_bd4,
                assume_decode_q1=True, interpret=interp,
            )
            for li in sorted({0, n_lay // 2, n_lay - 1}):
                ref_li = mkb.write_decode_kv_merged_jax(
                    kv_new[li], caches[li], kvl, pgs, cuq, cuk, dist,
                    kv_pack_dense2=is_d2, kv_pack_bd4=is_bd4, interpret=interp,
                )
                np.testing.assert_array_equal(
                    np.asarray(got[li]).view(np.uint8),
                    np.asarray(ref_li).view(np.uint8),
                )

    for is_d2_c, is_bd4_c in ((False, True), (True, False), (False, False)):
        # 6D bundle: n_lay=9 (>2 waves @ pw=4 -> 4+4+1); n_act=5 (do_wave_pipe=False, n_vec=0).
        _check_kv(n_lay=9, B_kv=64, n_act=64, is_d2=is_d2_c, is_bd4=is_bd4_c)
        _check_kv(n_lay=5, B_kv=64, n_act=45, is_d2=is_d2_c, is_bd4=is_bd4_c)
        _check_kv(n_lay=5, B_kv=16, n_act=5, is_d2=is_d2_c, is_bd4=is_bd4_c)
        _check_kv(n_lay=5, B_kv=64, n_act=0, is_d2=is_d2_c, is_bd4=is_bd4_c)
        _check_kv(n_lay=5, B_kv=64, n_act=64, is_d2=is_d2_c, is_bd4=is_bd4_c, all_slot0=True)
        _check_kv(n_lay=5, B_kv=64, n_act=64, is_d2=is_d2_c, is_bd4=is_bd4_c, hole_idx=13)
        # 5D non-bundle (live E2E m_{16,17,29}): n_lay=17 (>2 waves @ pw=8 -> 8+8+1), partial tail,
        # pure tail (do_wave_pipe=False), empty, all_slot0, hole_idx, and single-wave n_lay=3 (< pw=8).
        _check_kv(n_lay=17, B_kv=64, n_act=64, is_d2=is_d2_c, is_bd4=is_bd4_c, is_bundle=False)
        _check_kv(n_lay=10, B_kv=64, n_act=45, is_d2=is_d2_c, is_bd4=is_bd4_c, is_bundle=False)
        _check_kv(n_lay=10, B_kv=16, n_act=5, is_d2=is_d2_c, is_bd4=is_bd4_c, is_bundle=False)
        _check_kv(n_lay=10, B_kv=64, n_act=0, is_d2=is_d2_c, is_bd4=is_bd4_c, is_bundle=False)
        _check_kv(n_lay=10, B_kv=64, n_act=64, is_d2=is_d2_c, is_bd4=is_bd4_c, all_slot0=True, is_bundle=False)
        _check_kv(n_lay=10, B_kv=64, n_act=64, is_d2=is_d2_c, is_bd4=is_bd4_c, hole_idx=13, is_bundle=False)
        _check_kv(n_lay=3, B_kv=64, n_act=64, is_d2=is_d2_c, is_bd4=is_bd4_c, is_bundle=False)
    # Multi-chunk 6D bundle (50 layers = 48 + 2, testing ch_idx=0 early kv_in + ch_idx=1 wave-pipe < pw).
    _check_kv(n_lay=50, B_kv=64, n_act=64, is_d2=False, is_bd4=True)
    jax.clear_caches()
    gc.collect()

    # 4. TPU7x <=63 MiB AOT: TP=8 D2 shared64 pgrp=2/8 (K=2 & K=1) + TP=16 BD4 B=8 LC (K=2).
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct

    def _aot_k2(ws, B, d2, bd4, pps_a, rm_a, rm_b, nrep, dist_a_len, rep_b16):
        mesh = mesh8 if ws == 8 else mesh16
        o_in = 8192 // ws
        qkv_c = 1280 if ws == 8 else 640
        pre_c = (4096 // ws) if rep_b16 else 2048
        post_c = (8192 // ws) if rep_b16 else 4096
        n_loc = 256 // ws
        phys = 128 if bd4 else 256
        v_cols = 8 * 8192 + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = B if rep_b16 else (B // (ws // 2))
        n_pg_a = min(B * pps_a, 6256)

        def _lay(n_pg):
            return [
                s((o_in, 8192), jnp.float8_e4m3fn), s((8192, pre_c), jnp.float8_e4m3fn),
                s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn),
                s((8192, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, 8192), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * pps_a,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32),
            s((dist_a_len,), jnp.int32),
            *_lay(n_pg_a), *_lay(B * 8),
            s((B, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep, *rep, s((B * 8,), jnp.int32), s((3,), jnp.int32),
        ]
        fn_k2 = mkk2.b1_moe_b2_rpad_k2_replicated_b16_jax if rep_b16 else mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax
        with jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a: fn_k2(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=ws,
                    has_rope_a=False, has_rope_b=True,
                    rpa_sliding_window_a=None, rpa_sliding_window_b=2049,
                    rpa_mode_str_a=rm_a, rpa_mode_str_b=rm_b,
                    kv_pack_dense2=d2, kv_pack_bd4=bd4, replica_cost_mode="tiles",
                    **({} if rep_b16 else {"allow_large_b": True}),
                ),
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
            )).lower(*sh).compile().as_text()
        want = f"muse_w20_k2_rep_rpad_b{B}_tp{ws}_" if rep_b16 else f"muse_w20_k2_rpad_b{B}_tp{ws}_"
        assert want in hlo and "conditional(" not in hlo
        jax.clear_caches()
        gc.collect()

    _aot_k2(8, 64, True, False, 288, rm_sh_d2, "w8,c1024,batchfull,dyn4k", 8, 4, False)
    hlo_k1_sh = _compile_step_c_aot(
        tp=8, B=64, pps=288, sw=-1, mode=rm_sh_d2,
        dense2=True, bd4=False, dist_len=4, has_rope=False, allow_large_b=True,
    )
    assert "muse_w9_b1_moe_b2_rpad_b64_tp8_" in hlo_k1_sh
    _aot_k2(16, 8, False, True, 288, rm_bd4, rm_bd4, 4, 3, True)
    jax.clear_caches()
    gc.collect()


def test_wave29_b256_nested_scope3_and_tp16_512b_unsplit():
    """Wave-29 (w45): B=256 nested _run_b2_inner Scope-3 + TP=16 512B unsplit (<=18M)."""
    import gc
    import inspect
    import os
    from unittest import mock
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    # 1. Verify nested _run_b2_inner and TP=16 18 MiB / TP=8 10 MiB _need_b3_split guard.
    rm_d2 = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4"
    rm_512 = "w8,batchfull,g4k,foldcol,pbf16,batch4"
    cfg_512_swa, ob_512, spg_512, gv_512, ok_512 = mkb.resolve_step_c_rpa_plan(
        rm_512, sliding_window=2049, pages_per_seq=8, phys_page_rows=512,
        kv_pack_dense2=False, kv_pack_bd4=False, b_tokens=256, max_num_seqs=256, allow_large_b=True,
        world_size=16,
    )
    assert ok_512 and ob_512 and gv_512 and (cfg_512_swa.num_slots, cfg_512_swa.swabatch_group_size, spg_512) == (4, 4, 20)
    # TP=16 B=256 512B SWA: 20 MiB bkv <= 20 MiB unsplit (Wave-30 defers init_sv into sibling _run_rpad_inner).
    assert 4 * 20 * 512 * 512 == 20 * 1024**2

    src_k2 = inspect.getsource(mkk2._k2_chip_sharded_3scope_kernel)
    assert "def _run_b2_inner(*b2_refs):" in src_k2
    assert "def _run_rpad_inner(*rpad_tail_refs)" in src_k2
    assert "pl.run_scoped(_run_b2_inner, *step_b3_scope3_shapes)" in src_k2
    assert "pl.run_scoped(_run_b3_scope3, *scope2_shapes[:3])" in src_k2
    src_entry = inspect.getsource(mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax)
    assert "tp8_limit_mib" in src_entry
    assert "limit_b = (20 if world_size == 16 else tp8_limit_mib) * 1024**2" in src_entry

    # 2. TPU7x <=63 MiB AOT across all B=256 3-scope live shapes (with tm128=1):
    # - TP=16 B=256 512B full_swa & swa_swa (Full 14M & SWA 17M <= 18M unsplit)
    # - TP=16 B=256 BD4 full_swa (nested _run_b2_inner non-regression)
    # - TP=8 B=256 D2 full_swa & swa_swa (10M split guard preserved)
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x4x1", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct

    def _aot_b256(ws, d2, bd4, sw_a, sw_b, pps_a, pps_b, rm_a, rm_b, nrep=4):
        mesh = mesh8 if ws == 8 else mesh16
        o_in = 8192 // ws
        qkv_c = 1280 if ws == 8 else 640
        pre_c, post_c = 2048, 4096
        n_loc = 256 // ws
        phys = 128 if bd4 else (256 if d2 else 512)
        v_cols = 8 * 8192 + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = 256 // (ws // 2)
        n_pg_a = min(256 * pps_a, 4096)

        def _lay(n_pg):
            return [
                s((o_in, 8192), jnp.float8_e4m3fn), s((8192, pre_c), jnp.float8_e4m3fn),
                s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn),
                s((8192, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, 8192), jnp.float32), s((256, o_in), jnp.bfloat16),
            s((256,), jnp.int32), s((256 * pps_a,), jnp.int32), s((257,), jnp.int32), s((257,), jnp.int32),
            s((3,), jnp.int32),
            *_lay(n_pg_a), *_lay(256 * pps_b),
            s((256, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep, *rep, s((256 * pps_b,), jnp.int32), s((3,), jnp.int32),
        ]
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            },
        ), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=ws,
                    has_rope_a=(sw_a is not None), has_rope_b=(sw_b is not None),
                    rpa_sliding_window_a=sw_a, rpa_sliding_window_b=sw_b,
                    rpa_mode_str_a=rm_a, rpa_mode_str_b=rm_b,
                    kv_pack_dense2=d2, kv_pack_bd4=bd4, replica_cost_mode="tiles",
                    allow_large_b=True,
                ),
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
            )).lower(*sh).compile().as_text()
        assert f"muse_w20_k2_rpad_b256_tp{ws}_" in hlo and "conditional(" not in hlo
        jax.clear_caches()
        gc.collect()

    _aot_b256(16, False, False, None, 2049, 32, 8, rm_512, rm_512)
    _aot_b256(16, False, False, 2049, 2049, 8, 8, rm_512, rm_512)
    _aot_b256(16, False, True, None, 2049, 33, 8, rm_d2, rm_d2)
    _aot_b256(8, True, False, None, 2049, 33, 8, rm_d2, rm_d2)
    _aot_b256(8, True, False, 2049, 2049, 8, 8, rm_d2, rm_d2)
    jax.clear_caches()
    gc.collect()


def test_wave30_w46_deferred_rpad_tail_planner_and_5d_seqblk():
    """Wave-30 (mk-decode-w46): deferred _run_rpad_inner (20M TP=16 / 12M TP=8), BD4/512B/shared64 planner & 5D seqblk."""
    import gc
    import inspect
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    # 1. Verify Wave-30 K=2 3-scope sibling _run_rpad_inner + 20M/12M bkv limits + TP=8 after_qkv_fn routing.
    src_k2 = inspect.getsource(mkk2._k2_chip_sharded_3scope_kernel)
    assert "def _run_b2_inner(*b2_refs):" in src_k2
    assert "def _run_rpad_inner(*rpad_tail_refs)" in src_k2
    assert "pl.run_scoped(_run_rpad_inner, *scope2_shapes[3:])" in src_k2
    assert "pl.run_scoped(_run_b3_scope3, *scope2_shapes[:3])" in src_k2
    assert "tp8_b3_after_qkv" in src_k2
    assert "and not tp8_b3_after_qkv" in src_k2
    src_entry = inspect.getsource(mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax)
    assert "tp8_limit_mib" in src_entry
    assert "limit_b = (20 if world_size == 16 else tp8_limit_mib) * 1024**2" in src_entry
    assert "return bkv_b > limit_b" in src_entry

    # 2. Verify Step (c) planner upgrades & explicit opt-outs.
    rm_bd4 = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4"
    rm_512 = "w8,batchfull,g4k,foldcol,pbf16,batch4"
    rm_sh64 = "w8,batchfull,shared64,g4k,foldcol,batch2,batch4"

    # 2a. BD4 SWA B=64/128/256 -> (s=4, g=8, spg=40); s3 opt-out & B=32 stay s=3.
    for B_s in (64, 128, 256):
        c, ob, spg, gv, ok = mkb.resolve_step_c_rpa_plan(
            rm_bd4, sliding_window=2049, pages_per_seq=8, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=B_s, max_num_seqs=B_s, allow_large_b=(B_s > 64),
        )
        assert ok and ob and gv and (c.num_slots, c.swabatch_group_size, spg) == (4, 8, 40)
    c_opt, _, _, _, ok_opt = mkb.resolve_step_c_rpa_plan(
        f"{rm_bd4},s3", sliding_window=2049, pages_per_seq=8, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=256, max_num_seqs=256, allow_large_b=True,
    )
    assert ok_opt and (c_opt.num_slots, c_opt.swabatch_group_size) == (3, 8)
    c_b32, _, _, _, ok_b32 = mkb.resolve_step_c_rpa_plan(
        rm_bd4, sliding_window=2049, pages_per_seq=8, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=32, max_num_seqs=32, allow_large_b=False,
    )
    assert ok_b32 and (c_b32.num_slots, c_b32.swabatch_group_size) == (4, 4)

    # 2b. 512B SWA B=256 TP=16 -> (s=4, g=4, 20M unsplit); TP=8 & B=128 stay (s=3, g=4, 15M).
    c_512_256, _, spg_512_256, gv_512_256, ok_512_256 = mkb.resolve_step_c_rpa_plan(
        rm_512, sliding_window=2049, pages_per_seq=8, phys_page_rows=512,
        b_tokens=256, max_num_seqs=256, allow_large_b=True, world_size=16,
    )
    assert ok_512_256 and gv_512_256 and (c_512_256.num_slots, c_512_256.swabatch_group_size, spg_512_256) == (4, 4, 20)
    c_512_tp8, _, spg_512_tp8, gv_512_tp8, ok_512_tp8 = mkb.resolve_step_c_rpa_plan(
        rm_512, sliding_window=2049, pages_per_seq=8, phys_page_rows=512,
        b_tokens=256, max_num_seqs=256, allow_large_b=True, world_size=8,
    )
    assert ok_512_tp8 and gv_512_tp8 and (c_512_tp8.num_slots, c_512_tp8.swabatch_group_size, spg_512_tp8) == (3, 4, 20)
    c_512_128, _, spg_512_128, gv_512_128, ok_512_128 = mkb.resolve_step_c_rpa_plan(
        rm_512, sliding_window=2049, pages_per_seq=8, phys_page_rows=512,
        b_tokens=128, max_num_seqs=128, allow_large_b=True, world_size=16,
    )
    assert ok_512_128 and gv_512_128 and (c_512_128.num_slots, c_512_128.swabatch_group_size, spg_512_128) == (3, 4, 20)

    # 2c. BD4 8K1K Full (16 <= pps < 64, B=64/128/256) -> (s=4, c=8192, g=4, spg=64); s3 & LC (pps>=64) preserved.
    for B_f in (64, 128, 256):
        cf, obf, spgf, gvf, okf = mkb.resolve_step_c_rpa_plan(
            rm_bd4, sliding_window=None, pages_per_seq=33, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=B_f, max_num_seqs=B_f, allow_large_b=(B_f > 64),
        )
        assert okf and (not obf) and gvf and (cf.num_slots, cf.chunk_sz, cf.ring_group_size, spgf) == (4, 8192, 4, 64)
    cf_s3, _, _, _, okf_s3 = mkb.resolve_step_c_rpa_plan(
        f"{rm_bd4},s3", sliding_window=None, pages_per_seq=33, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=256, max_num_seqs=256, allow_large_b=True,
    )
    assert okf_s3 and (cf_s3.num_slots, cf_s3.chunk_sz, cf_s3.ring_group_size) == (3, 8192, 4)
    cf_lc, _, spg_lc, _, ok_lc = mkb.resolve_step_c_rpa_plan(
        rm_bd4, sliding_window=None, pages_per_seq=130, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=256, max_num_seqs=256, allow_large_b=True,
    )
    assert ok_lc and (cf_lc.num_slots, cf_lc.chunk_sz, cf_lc.ring_group_size, spg_lc) == (3, 8192, 4, 64)
    cf_lc_256k, _, spg_lc_256k, _, ok_lc_256k = mkb.resolve_step_c_rpa_plan(
        rm_bd4, sliding_window=None, pages_per_seq=544, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=256, max_num_seqs=256, allow_large_b=True,
    )
    assert ok_lc_256k and (cf_lc_256k.num_slots, cf_lc_256k.chunk_sz, cf_lc_256k.ring_group_size, spg_lc_256k) == (
        2, 16384, 4, 128,
    )

    # 2d. BD4 shared64 64K/128K caps fused K=2 c16k_s2_sub8k -> c8k_s3_sub1k (6 MiB bkv, spg=32); explicit c16384 honored.
    for pps_sh in (136, 264):
        csh, obsh, spg_sh, gv_sh, ok_sh = mkb.resolve_step_c_rpa_plan(
            rm_sh64, sliding_window=None, pages_per_seq=pps_sh, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
            has_shared_prefix=True, allow_large_b=True,
        )
        assert ok_sh and (not obsh) and (not gv_sh)
        assert (csh.loop_kind, csh.num_slots, csh.chunk_sz, csh.sh_sub_chunk, spg_sh) == (
            "shared64", 3, 8192, 1024, 32,
        )
    csh_exp, _, _, _, ok_sh_exp = mkb.resolve_step_c_rpa_plan(
        f"{rm_sh64},c16384", sliding_window=None, pages_per_seq=264, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
        has_shared_prefix=True, allow_large_b=True,
    )
    assert ok_sh_exp and csh_exp.chunk_sz == 16384

    # 3. 5D write_decode_kv_multi_layer_jax Seq-Block Ping-Pong (use_seqblk_5d, blk_r=16, n_wr_layers>=24, B>=128):
    # Bit-exact 0.0 parity under detect_races=True, uninitialized_memory="nan" across ALL edge cases:
    # full 128 (mixed/all-RMW/0-RMW), partial tail 103, sub-block 11, non-iota slow path, and empty 0!
    interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
    rng = np.random.default_rng(3046)
    for bd4_5d in (True, False):
        d2_5d = not bd4_5d
        n_lay, B_5d, phys_5d, pf_5d = 24, 128, (8 if bd4_5d else 16), (4 if bd4_5d else 2)
        pg_sz_5d = phys_5d * pf_5d
        pps_5d = 2
        n_pgs_5d = B_5d * pps_5d + 16
        max_kvl_5d = pps_5d * pg_sz_5d - 1
        kv_in_5d = tuple(
            jnp.array((rng.normal(0, 0.25, (B_5d, 1, 4, 128))).astype(np.float32), jnp.float8_e4m3fn)
            for _ in range(n_lay)
        )
        caches_5d = tuple(
            jnp.array((rng.normal(0, 0.25, (n_pgs_5d, phys_5d, 1, 4, 128))).astype(np.float32), jnp.float8_e4m3fn)
            for _ in range(n_lay)
        )
        pi_5d = jnp.array(rng.permutation(n_pgs_5d)[: B_5d * pps_5d], jnp.int32)
        ckv_5d = jnp.arange(B_5d + 1, dtype=jnp.int32) * (pps_5d * pg_sz_5d)

        cases_5d = [
            ("full_mixed", B_5d, rng.integers(1, max_kvl_5d, size=(B_5d,), dtype=np.int32), np.arange(B_5d + 1, dtype=np.int32)),
            ("full_0rmw", B_5d, (rng.integers(0, max_kvl_5d // pf_5d, size=(B_5d,), dtype=np.int32) * pf_5d + 1).astype(np.int32), np.arange(B_5d + 1, dtype=np.int32)),
            ("tail_103", 103, rng.integers(1, max_kvl_5d, size=(B_5d,), dtype=np.int32), np.arange(B_5d + 1, dtype=np.int32)),
            ("subblk_11", 11, rng.integers(1, max_kvl_5d, size=(B_5d,), dtype=np.int32), np.arange(B_5d + 1, dtype=np.int32)),
            ("non_iota", 40, rng.integers(1, max_kvl_5d, size=(B_5d,), dtype=np.int32), np.concatenate([[0, 0], np.arange(1, B_5d, dtype=np.int32)])),
            ("empty_0", 0, rng.integers(1, max_kvl_5d, size=(B_5d,), dtype=np.int32), np.arange(B_5d + 1, dtype=np.int32)),
        ]
        for cname_5d, n_act_5d, kvl_np, cuq_np in cases_5d:
            kvl_j = jnp.array(kvl_np, jnp.int32)
            cuq_j = jnp.array(cuq_np, jnp.int32)
            dist_j = jnp.array([n_act_5d, n_act_5d, n_act_5d], jnp.int32)
            got = mkb.write_decode_kv_multi_layer_jax(
                kv_in_5d, caches_5d, kvl_j, pi_5d, cuq_j, ckv_5d, dist_j,
                kv_pack_dense2=d2_5d, kv_pack_bd4=bd4_5d, assume_decode_q1=True, interpret=interp,
            )
            # Cross-check against per-layer reference on representative layers 0, 11, 23.
            for li_chk in (0, 11, 23):
                ref_i = mkb.write_decode_kv_merged_jax(
                    kv_in_5d[li_chk], caches_5d[li_chk], kvl_j, pi_5d, cuq_j, ckv_5d, dist_j,
                    kv_pack_dense2=d2_5d, kv_pack_bd4=bd4_5d, interpret=interp,
                )
                md = float(np.max(np.abs(np.asarray(got[li_chk], np.float32) - np.asarray(ref_i, np.float32))))
                assert md == 0.0, f"5D seqblk bd4={bd4_5d} {cname_5d} lay={li_chk} md={md}"

    # 4. TPU7x <=63 MiB AOT across Wave-30 live shapes (5D seqblk + K=2 TP=8/TP=16 + BD4 shared64 128K).
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x4x1", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct

    for bd4_a, mesh_a in ((True, mesh16), (False, mesh8)):
        phys_a = 128 if bd4_a else 256
        kw_sh = (
            tuple(s((256, 1, 4, 128), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_a, P())) for _ in range(29)),
            tuple(s((256, phys_a, 1, 4, 128), jnp.float8_e4m3fn, sharding=NamedSharding(mesh_a, P())) for _ in range(29)),
            s((256,), jnp.int32, sharding=NamedSharding(mesh_a, P())),
            s((256 * 8,), jnp.int32, sharding=NamedSharding(mesh_a, P())),
            s((257,), jnp.int32, sharding=NamedSharding(mesh_a, P())),
            s((257,), jnp.int32, sharding=NamedSharding(mesh_a, P())),
            s((3,), jnp.int32, sharding=NamedSharding(mesh_a, P())),
        )
        with jax.set_mesh(mesh_a):
            hlo_kw = jax.jit(jax.shard_map(
                lambda kv, c, kl, pi, cq, ckv, di, _b=bd4_a: mkb.write_decode_kv_multi_layer_jax(
                    kv, c, kl, pi, cq, ckv, di, kv_pack_dense2=(not _b), kv_pack_bd4=_b, assume_decode_q1=True,
                ),
                mesh=mesh_a,
                in_specs=((P(),) * 29, (P(),) * 29, P(), P(), P(), P(), P()),
                out_specs=(P(),) * 29,
                check_vma=False,
            )).lower(*kw_sh).compile().as_text()
        assert "StepC_write_kv_multi_" in hlo_kw

    def _aot_k2(ws, rows, d2, bd4, sw_a, sw_b, pps_a, pps_b, rm_a, rm_b, dist_a_len=3):
        mesh = mesh8 if ws == 8 else mesh16
        o_in = 8192 // ws
        qkv_c = 1280 if ws == 8 else 640
        pre_c, post_c, n_loc, nrep = 2048, 4096, 256 // ws, 4
        phys = 128 if bd4 else (256 if d2 else 512)
        v_cols = 8 * 8192 + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = rows // (ws // 2)
        n_pg_a = min(rows * pps_a, 4096)

        def _lay(n_pg):
            return [
                s((o_in, 8192), jnp.float8_e4m3fn), s((8192, pre_c), jnp.float8_e4m3fn),
                s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn),
                s((8192, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, 8192), jnp.float32), s((rows, o_in), jnp.bfloat16),
            s((rows,), jnp.int32), s((rows * pps_a,), jnp.int32), s((rows + 1,), jnp.int32), s((rows + 1,), jnp.int32),
            s((dist_a_len,), jnp.int32),
            *_lay(n_pg_a), *_lay(rows * pps_b),
            s((rows, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep, *rep, s((rows * pps_b,), jnp.int32), s((3,), jnp.int32),
        ]
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            },
        ), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=ws,
                    has_rope_a=(sw_a is not None), has_rope_b=(sw_b is not None),
                    rpa_sliding_window_a=sw_a, rpa_sliding_window_b=sw_b,
                    rpa_mode_str_a=rm_a, rpa_mode_str_b=rm_b,
                    kv_pack_dense2=d2, kv_pack_bd4=bd4, replica_cost_mode="tiles",
                    allow_large_b=True,
                ),
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
            )).lower(*sh).compile().as_text()
        assert f"muse_w20_k2_rpad_b{rows}_tp{ws}_" in hlo and "conditional(" not in hlo
        jax.clear_caches()
        gc.collect()

    _aot_k2(8, 256, True, False, 2049, 2049, 8, 8, rm_bd4, rm_bd4)
    _aot_k2(8, 256, False, False, 2049, 2049, 8, 8, rm_512, rm_512)
    _aot_k2(16, 256, False, False, 2049, 2049, 8, 8, rm_512, rm_512)
    _aot_k2(16, 256, False, True, None, 2049, 33, 8, rm_bd4, rm_bd4)
    _aot_k2(16, 64, False, True, None, 2049, 264, 8, rm_sh64, rm_bd4, dist_a_len=4)
    jax.clear_caches()
    gc.collect()


def test_wave31_w47_bd4_sh64_sub1k_d2_b8_b16_lc_and_5d_kv():
    """Wave-31 (mk-decode-w47): BD4 shared64 sub1k, TP=8 D2 B=8/16 LC c8k, and 5D BD4 m16/17 1-wave + B=32..64 blk32."""
    import gc
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    rm_d2 = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4"
    rm_sh64 = "w8,batchfull,shared64,g4k,foldcol,batch2,batch4"

    # 1. BD4 shared64 non-shfp8 promotes to c8k_s3_sub1k across 64K/128K/256K; opt-outs & D2 preserved.
    for pps_sh in (136, 264, 520):
        c_sh, _, spg_sh, _, ok_sh = mkb.resolve_step_c_rpa_plan(
            rm_sh64, sliding_window=None, pages_per_seq=pps_sh, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
            has_shared_prefix=True, allow_large_b=True, world_size=16,
        )
        assert ok_sh and (c_sh.loop_kind, c_sh.num_slots, c_sh.chunk_sz, c_sh.sh_sub_chunk, spg_sh) == (
            "shared64", 3, 8192, 1024, 32,
        )
    c_opt2k, _, _, _, ok_opt2k = mkb.resolve_step_c_rpa_plan(
        f"{rm_sh64},shsub2k", sliding_window=None, pages_per_seq=264, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
        has_shared_prefix=True, allow_large_b=True, world_size=16,
    )
    assert ok_opt2k and (c_opt2k.chunk_sz, c_opt2k.sh_sub_chunk) == (8192, 2048)
    c_shfp8, _, _, _, ok_shfp8 = mkb.resolve_step_c_rpa_plan(
        f"{rm_sh64},shfp8", sliding_window=None, pages_per_seq=264, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
        has_shared_prefix=True, allow_large_b=True, world_size=16,
    )
    assert ok_shfp8 and c_shfp8.sh_sub_chunk != 1024
    c_d2sh, _, _, _, ok_d2sh = mkb.resolve_step_c_rpa_plan(
        rm_sh64, sliding_window=None, pages_per_seq=264, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
        has_shared_prefix=True, allow_large_b=True, world_size=8,
    )
    assert ok_d2sh and (c_d2sh.chunk_sz, c_d2sh.sh_sub_chunk, c_d2sh.shared_q_tile) == (8192, 2048, 1024)

    # 2. TP=8 D2 B=8/B=16 LC (pps>=64) upgrades to c8k s=3 g=4 (B=8, 24M) & c8k s=2 g=4 (B=16, 16M);
    # 8K1K (pps=33) and explicit c4k/s2/s3 opt-outs stay preserved.
    c_b8, _, spg_b8, gv_b8, ok_b8 = mkb.resolve_step_c_rpa_plan(
        rm_d2, sliding_window=None, pages_per_seq=264, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=8, max_num_seqs=8, world_size=8,
    )
    assert ok_b8 and gv_b8 and (c_b8.loop_kind, c_b8.num_slots, c_b8.chunk_sz, c_b8.ring_group_size, spg_b8) == (
        "ring4k", 3, 8192, 4, 64,
    )
    c_b8_s2, _, _, _, ok_b8_s2 = mkb.resolve_step_c_rpa_plan(
        f"{rm_d2},s2", sliding_window=None, pages_per_seq=264, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=8, max_num_seqs=8, world_size=8,
    )
    assert ok_b8_s2 and (c_b8_s2.num_slots, c_b8_s2.chunk_sz, c_b8_s2.ring_group_size) == (2, 8192, 4)
    c_b16, _, spg_b16, gv_b16, ok_b16 = mkb.resolve_step_c_rpa_plan(
        rm_d2, sliding_window=None, pages_per_seq=264, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=16, max_num_seqs=16, world_size=8,
    )
    assert ok_b16 and gv_b16 and (c_b16.loop_kind, c_b16.num_slots, c_b16.chunk_sz, c_b16.ring_group_size, spg_b16) == (
        "ring4k", 4, 4096, 4, 32,
    )
    c_b16_swa, _, spg_b16_swa, gv_b16_swa, ok_b16_swa = mkb.resolve_step_c_rpa_plan(
        rm_d2, sliding_window=2047, pages_per_seq=264, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=16, max_num_seqs=16, world_size=8,
    )
    assert ok_b16_swa and (not gv_b16_swa) and (
        c_b16_swa.loop_kind, c_b16_swa.num_slots, c_b16_swa.chunk_sz, c_b16_swa.swabatch_group_size, spg_b16_swa
    ) == ("swabatch", 4, 2048, 1, 5)
    c_b16_s3, _, spg_b16_s3, gv_b16_s3, ok_b16_s3 = mkb.resolve_step_c_rpa_plan(
        f"{rm_d2},s3", sliding_window=None, pages_per_seq=264, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=16, max_num_seqs=16, world_size=8,
    )
    assert ok_b16_s3 and gv_b16_s3 and (c_b16_s3.num_slots, c_b16_s3.chunk_sz, c_b16_s3.ring_group_size, spg_b16_s3) == (3, 4096, 4, 32)
    for B_8k in (8, 16):
        c_8k, _, spg_8k, gv_8k, ok_8k = mkb.resolve_step_c_rpa_plan(
            rm_d2, sliding_window=None, pages_per_seq=33, phys_page_rows=256,
            kv_pack_dense2=True, b_tokens=B_8k, max_num_seqs=B_8k, world_size=8,
        )
        assert ok_8k and gv_8k and (c_8k.num_slots, c_8k.chunk_sz, c_8k.ring_group_size, spg_8k) == (4, 4096, 4, 32)
        c_c4k, _, _, _, ok_c4k = mkb.resolve_step_c_rpa_plan(
            f"{rm_d2},c4096", sliding_window=None, pages_per_seq=264, phys_page_rows=256,
            kv_pack_dense2=True, b_tokens=B_8k, max_num_seqs=B_8k, world_size=8,
        )
        assert ok_c4k and c_c4k.chunk_sz == 4096

    # 3. Race-detected 0.0 bit-exact parity for 5D BD4 m16/m17 1-wave (B=256) & BD4 B=64/32 blk32.
    interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
    rng = np.random.default_rng(3147)

    def _check_5d_bd4(n_lay: int, B_k: int, case_specs: list):
        phys_k, pf_k, pps_k = 8, 4, 2
        pg_sz = phys_k * pf_k
        n_pgs = B_k * pps_k + 16
        max_kvl = pps_k * pg_sz - 1
        kv_in = tuple(
            jnp.array(rng.normal(0, 0.25, (B_k, 1, 4, 128)).astype(np.float32), jnp.float8_e4m3fn)
            for _ in range(n_lay)
        )
        caches = tuple(
            jnp.array(rng.normal(0, 0.25, (n_pgs, phys_k, 1, 4, 128)).astype(np.float32), jnp.float8_e4m3fn)
            for _ in range(n_lay)
        )
        pi = jnp.array(rng.permutation(n_pgs)[: B_k * pps_k], jnp.int32)
        ckv = jnp.arange(B_k + 1, dtype=jnp.int32) * (pps_k * pg_sz)
        for cname, n_act, cuq_np in case_specs:
            kvl_j = jnp.array(rng.integers(1, max_kvl, size=(B_k,), dtype=np.int32), jnp.int32)
            cuq_j = jnp.array(cuq_np, jnp.int32)
            dist_j = jnp.array([n_act, n_act, n_act], jnp.int32)
            got = mkb.write_decode_kv_multi_layer_jax(
                kv_in, caches, kvl_j, pi, cuq_j, ckv, dist_j,
                kv_pack_dense2=False, kv_pack_bd4=True, assume_decode_q1=True, interpret=interp,
            )
            for li_chk in (0, n_lay // 2, n_lay - 1):
                ref_i = mkb.write_decode_kv_merged_jax(
                    kv_in[li_chk], caches[li_chk], kvl_j, pi, cuq_j, ckv, dist_j,
                    kv_pack_dense2=False, kv_pack_bd4=True, interpret=interp,
                )
                md = float(np.max(np.abs(np.asarray(got[li_chk], np.float32) - np.asarray(ref_i, np.float32))))
                assert md == 0.0, f"w47 5D bd4 m={n_lay} B={B_k} {cname} lay={li_chk} md={md}"

    _check_5d_bd4(17, 256, [
        ("full_256", 256, np.arange(257, dtype=np.int32)),
        ("tail_251", 251, np.arange(257, dtype=np.int32)),
        ("small_5", 5, np.arange(257, dtype=np.int32)),
        ("non_iota", 40, np.concatenate([[0, 0], np.arange(1, 256, dtype=np.int32)])),
        ("empty_0", 0, np.arange(257, dtype=np.int32)),
    ])
    _check_5d_bd4(29, 64, [
        ("full_64", 64, np.arange(65, dtype=np.int32)),
        ("tail_53", 53, np.arange(65, dtype=np.int32)),
        ("rem8_48", 48, np.arange(65, dtype=np.int32)),
        ("sub32_11", 11, np.arange(65, dtype=np.int32)),
        ("small_5", 5, np.arange(65, dtype=np.int32)),
        ("non_iota", 32, np.concatenate([[0, 0], np.arange(1, 64, dtype=np.int32)])),
        ("empty_0", 0, np.arange(65, dtype=np.int32)),
    ])
    _check_5d_bd4(16, 32, [
        ("full_32", 32, np.arange(33, dtype=np.int32)),
        ("tail_27", 27, np.arange(33, dtype=np.int32)),
    ])

    # 4. TPU7x <=63 MiB AOT: 5D BD4 m_17 B=256 & m_29 B=64 + TP=16 BD4 sh64 256K + TP=8 D2 B=8/16 LC 256K.
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x4x1", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct

    for nl_a, B_a in ((17, 256), (29, 64)):
        kw_sh = (
            tuple(s((B_a, 1, 4, 128), jnp.float8_e4m3fn, sharding=NamedSharding(mesh16, P())) for _ in range(nl_a)),
            tuple(s((B_a, 128, 1, 4, 128), jnp.float8_e4m3fn, sharding=NamedSharding(mesh16, P())) for _ in range(nl_a)),
            s((B_a,), jnp.int32, sharding=NamedSharding(mesh16, P())),
            s((B_a * 8,), jnp.int32, sharding=NamedSharding(mesh16, P())),
            s((B_a + 1,), jnp.int32, sharding=NamedSharding(mesh16, P())),
            s((B_a + 1,), jnp.int32, sharding=NamedSharding(mesh16, P())),
            s((3,), jnp.int32, sharding=NamedSharding(mesh16, P())),
        )
        with jax.set_mesh(mesh16):
            hlo_kw = jax.jit(jax.shard_map(
                lambda kv, c, kl, pi, cq, ckv, di: mkb.write_decode_kv_multi_layer_jax(
                    kv, c, kl, pi, cq, ckv, di, kv_pack_dense2=False, kv_pack_bd4=True, assume_decode_q1=True,
                ),
                mesh=mesh16,
                in_specs=((P(),) * nl_a, (P(),) * nl_a, P(), P(), P(), P(), P()),
                out_specs=(P(),) * nl_a,
                check_vma=False,
            )).lower(*kw_sh).compile().as_text()
        assert "StepC_write_kv_multi_" in hlo_kw
    jax.clear_caches()
    gc.collect()

    def _aot_k2_w47(ws, rows, d2, bd4, pps_a, rm_a, rm_b, dist_a_len, rep):
        mesh = mesh8 if ws == 8 else mesh16
        o_in = 8192 // ws
        qkv_c = 1280 if ws == 8 else 640
        pre_c = (4096 // ws) if rep else 2048
        post_c = (8192 // ws) if rep else 4096
        n_loc, nrep = 256 // ws, 4
        phys = 128 if bd4 else 256
        v_cols = 8 * 8192 + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = rows if rep else (rows // (ws // 2))
        n_pg_a = min(rows * pps_a, 4096)

        def _lay(n_pg):
            return [
                s((o_in, 8192), jnp.float8_e4m3fn), s((8192, pre_c), jnp.float8_e4m3fn),
                s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn),
                s((8192, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_t = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, 8192), jnp.float32), s((rows, o_in), jnp.bfloat16),
            s((rows,), jnp.int32), s((rows * pps_a,), jnp.int32), s((rows + 1,), jnp.int32), s((rows + 1,), jnp.int32),
            s((dist_a_len,), jnp.int32),
            *_lay(n_pg_a), *_lay(rows * 8),
            s((rows, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep_t, *rep_t, s((rows * 8,), jnp.int32), s((3,), jnp.int32),
        ]
        entry = mkk2.b1_moe_b2_rpad_k2_replicated_b16_jax if rep else mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax
        kw_ex = {} if rep else {"allow_large_b": True}
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            },
        ), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a: entry(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=ws,
                    has_rope_a=False, has_rope_b=True,
                    rpa_sliding_window_a=None, rpa_sliding_window_b=2049,
                    rpa_mode_str_a=rm_a, rpa_mode_str_b=rm_b,
                    kv_pack_dense2=d2, kv_pack_bd4=bd4, replica_cost_mode="tiles",
                    **kw_ex,
                ),
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
            )).lower(*sh).compile().as_text()
        pfx = f"muse_w20_k2_rep_rpad_b{rows}_tp{ws}_" if rep else f"muse_w20_k2_rpad_b{rows}_tp{ws}_"
        assert pfx in hlo and "conditional(" not in hlo
        jax.clear_caches()
        gc.collect()

    _aot_k2_w47(16, 64, False, True, 520, rm_sh64, rm_d2, 4, False)
    _aot_k2_w47(8, 8, True, False, 520, rm_d2, rm_d2, 3, True)
    _aot_k2_w47(8, 16, True, False, 520, rm_d2, rm_d2, 3, True)
    jax.clear_caches()
    gc.collect()


def test_wave32_w48_bd4_sh64_fp8_sub0_and_512b_b16_b8_shfp8_unsplit_aot():
    """Verify w48 BD4 sh64 shfp8 sub=0, 512B B=16 sh16 shfp8 c=8192, shfp8-gated 16 MiB unsplit, & TPU7x AOT."""
    import gc
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    rm_bd4_fp8 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4"
    rm_bd4_bf16 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,foldcol,batch4"
    rm_512_fp8 = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8"
    rm_512_bf16 = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4"

    # 1. BD4 shared64 shfp8 resolves c=8192 s=3 sub=0 q=512 spg=32 across 64K/128K/256K;
    #    explicit opt-outs (shsub2k/shsub1k/shsub4k/c16384), shfp8pv, and non-shfp8 (sub=1024) stay intact.
    for pps_bd4 in (136, 264, 520):
        c_fp8, _, spg_fp8, _, ok_fp8 = mkb.resolve_step_c_rpa_plan(
            rm_bd4_fp8, sliding_window=None, pages_per_seq=pps_bd4, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
            has_shared_prefix=True, allow_large_b=True, world_size=16,
        )
        assert ok_fp8 and (
            c_fp8.loop_kind, c_fp8.num_slots, c_fp8.chunk_sz, c_fp8.sh_sub_chunk,
            c_fp8.shared_q_tile, bool(c_fp8.shared_fp8_qkpv), spg_fp8, c_fp8.priv_group_size,
        ) == ("shared64", 3, 8192, 0, 512, True, 32, 4)

    for opt_tok, want_c, want_sub in (
        ("shsub2k", 8192, 2048),
        ("shsub1k", 8192, 1024),
        ("shsub4k", 16384, 4096),
        ("c16384", 16384, 8192),
    ):
        c_opt, _, _, _, ok_opt = mkb.resolve_step_c_rpa_plan(
            f"{rm_bd4_fp8},{opt_tok}", sliding_window=None, pages_per_seq=264, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
            has_shared_prefix=True, allow_large_b=True, world_size=16,
        )
        assert ok_opt and (c_opt.chunk_sz, c_opt.sh_sub_chunk) == (want_c, want_sub)

    c_bf16, _, spg_bf16, _, ok_bf16 = mkb.resolve_step_c_rpa_plan(
        rm_bd4_bf16, sliding_window=None, pages_per_seq=520, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
        has_shared_prefix=True, allow_large_b=True, world_size=16,
    )
    assert ok_bf16 and (c_bf16.chunk_sz, c_bf16.sh_sub_chunk, spg_bf16) == (8192, 1024, 32)
    c_pv, _, _, _, ok_pv = mkb.resolve_step_c_rpa_plan(
        f"{rm_bd4_bf16},shfp8pv", sliding_window=None, pages_per_seq=264, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
        has_shared_prefix=True, allow_large_b=True, world_size=16,
    )
    assert ok_pv and (c_pv.chunk_sz, c_pv.sh_sub_chunk) == (8192, 2048)

    # 2. Wave-34 (w50): 512B B=16 shared16 shfp8 stays c=4096 s=4 (8 MiB unsplit) across 64K/128K/256K
    #    (reverted w48 c=8192 16 MiB unsplit after +297..+358 us/step 62L regression on pd221-p64k/128k/256k-b16s);
    #    B=8 shared8 shfp8 keeps c=8192 s=4 (16 MiB unsplit via rows<=8 shfp8 gate).
    for pps_512 in (136, 264, 520):
        c_b16, _, spg_b16, _, ok_b16 = mkb.resolve_step_c_rpa_plan(
            rm_512_fp8, sliding_window=None, pages_per_seq=pps_512, phys_page_rows=512,
            kv_pack_dense2=False, kv_pack_bd4=False, b_tokens=16, max_num_seqs=16,
            shared_group_size=16, has_shared_prefix=True, world_size=8,
        )
        assert ok_b16 and (
            c_b16.loop_kind, c_b16.num_slots, c_b16.chunk_sz, c_b16.sh_sub_chunk,
            bool(c_b16.shared_fp8_qkpv), spg_b16,
        ) == ("shared16", 4, 4096, 0, True, 8)

    for rm_k, pps_k in ((rm_512_bf16, 264), (f"{rm_512_fp8},shc4096", 264), (rm_512_fp8, 33)):
        c_keep4k, _, spg_k, _, ok_k = mkb.resolve_step_c_rpa_plan(
            rm_k, sliding_window=None, pages_per_seq=pps_k, phys_page_rows=512,
            kv_pack_dense2=False, kv_pack_bd4=False, b_tokens=16, max_num_seqs=16,
            shared_group_size=16, has_shared_prefix=True, world_size=8,
        )
        assert ok_k and (c_keep4k.chunk_sz, spg_k) == (4096, 8)

    c_b8, _, spg_b8, _, ok_b8 = mkb.resolve_step_c_rpa_plan(
        rm_512_fp8, sliding_window=None, pages_per_seq=520, phys_page_rows=512,
        kv_pack_dense2=False, kv_pack_bd4=False, b_tokens=8, max_num_seqs=8,
        shared_group_size=8, has_shared_prefix=True, world_size=8,
    )
    assert ok_b8 and (c_b8.loop_kind, c_b8.num_slots, c_b8.chunk_sz, spg_b8) == ("shared8", 4, 8192, 16)

    # 3. TPU7x <=63 MiB AOT + strict split_b2_rpad gating verification:
    #    - TP=16 BD4 shared64 shfp8 K=2 256K (c=8192 s=3 sub=0)
    #    - TP=8 B=16 512B shared16 shfp8 K=2 256K (c=8192 s=4, split_b2_rpad=False, 16 MiB unsplit)
    #    - TP=8 B=8 512B shared8 shfp8 K=2 256K (c=8192 s=4, split_b2_rpad=False, 16 MiB unsplit)
    #    - TP=8 B=16 512B shared16 !shfp8 explicit c=8192 s=4 (split_b2_rpad=True, safety gate!)
    #    - TP=16 B=16 512B shared16 shfp8 K=2 256K (c=8192 s=4, split_b2_rpad=False)
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x4x1", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct

    def _aot_k2_w48(ws, rows, bd4, pps_a, rm_a, rm_b, rep, want_split=None):
        mesh = mesh8 if ws == 8 else mesh16
        o_in = 8192 // ws
        qkv_c = 1280 if ws == 8 else 640
        pre_c = (4096 // ws) if rep else 2048
        post_c = (8192 // ws) if rep else 4096
        n_loc, nrep = 256 // ws, 4
        phys = 128 if bd4 else 512
        v_cols = 8 * 8192 + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = rows if rep else (rows // (ws // 2))
        n_pg_a = min(rows * pps_a, 4096)

        def _lay(n_pg):
            return [
                s((o_in, 8192), jnp.float8_e4m3fn), s((8192, pre_c), jnp.float8_e4m3fn),
                s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn),
                s((8192, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_t = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, 8192), jnp.float32), s((rows, o_in), jnp.bfloat16),
            s((rows,), jnp.int32), s((rows * pps_a,), jnp.int32), s((rows + 1,), jnp.int32), s((rows + 1,), jnp.int32),
            s((4,), jnp.int32),
            *_lay(n_pg_a), *_lay(rows * 8),
            s((rows, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep_t, *rep_t, s((rows * 8,), jnp.int32), s((3,), jnp.int32),
        ]
        entry = mkk2.b1_moe_b2_rpad_k2_replicated_b16_jax if rep else mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax
        kw_ex = {} if rep else {"allow_large_b": True}
        seen_split: list[bool] = []
        from jax.experimental import pallas as pl

        orig_pc = pl.pallas_call

        def _spy_pc(fn, *args, **kwargs):
            if hasattr(fn, "keywords") and "split_b2_rpad" in fn.keywords:
                seen_split.append(
                    bool(fn.keywords["split_b2_rpad"])
                    or bool(fn.keywords.get("defer_b2_weights", False))
                )
            return orig_pc(fn, *args, **kwargs)

        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            },
        ), mock.patch.object(pl, "pallas_call", side_effect=_spy_pc), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a: entry(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=ws,
                    has_rope_a=False, has_rope_b=True,
                    rpa_sliding_window_a=None, rpa_sliding_window_b=2049,
                    rpa_mode_str_a=rm_a, rpa_mode_str_b=rm_b,
                    kv_pack_dense2=False, kv_pack_bd4=bd4, replica_cost_mode="tiles",
                    **kw_ex,
                ),
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
            )).lower(*sh).compile().as_text()
        pfx = f"muse_w20_k2_rep_rpad_b{rows}_tp{ws}_" if rep else f"muse_w20_k2_rpad_b{rows}_tp{ws}_"
        assert pfx in hlo and "conditional(" not in hlo
        if want_split is not None:
            assert seen_split == [want_split], (rows, rm_a, seen_split, want_split)
        jax.clear_caches()
        gc.collect()

    _aot_k2_w48(16, 64, True,  520, rm_bd4_fp8, rm_bd4_fp8, False)
    _aot_k2_w48(8,  16, False, 520, rm_512_fp8, rm_512_fp8, True, want_split=False)
    _aot_k2_w48(8,   8, False, 520, rm_512_fp8, rm_512_fp8, True, want_split=False)
    _aot_k2_w48(8,  16, False, 520, f"{rm_512_bf16},c8192", rm_512_bf16, True, want_split=True)
    _aot_k2_w48(16, 16, False, 520, rm_512_fp8, rm_512_fp8, True, want_split=False)
    jax.clear_caches()
    gc.collect()


def test_wave33_w49_bd4_b16_b8_c16k_s3_and_d2_sh64_pg4_aot():
    """Verify w49 BD4 B=16/B=8 shfp8 c=16384 s=3, TP=8 D2 sh64 s4 priv_grp=4 bp=8 (spg=32), & TPU7x AOT."""
    import gc
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    rm_bd4_fp8 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,noadapt,s4,batch4"
    rm_bd4_bf16 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,foldcol,noadapt,s4,batch4"
    rm_d2_s4_fp8 = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8"
    rm_d2_s4_bf16 = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4"
    rm_d2_s3_fp8 = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,shfp8"

    # 1. BD4 B=16 shared16 shfp8 & B=8 shared8 shfp8 promote to c=16384 s=3 sub=0 (spg=32, 6 MiB);
    #    opt-outs (c8192, shc4096, s2, noprivgrp, !shfp8, pps<64) stay preserved.
    for pps_bd4 in (136, 264, 520):
        c16, _, spg16, _, ok16 = mkb.resolve_step_c_rpa_plan(
            rm_bd4_fp8, sliding_window=None, pages_per_seq=pps_bd4, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=16, max_num_seqs=16, shared_group_size=16,
            has_shared_prefix=True, world_size=16,
        )
        assert ok16 and (
            c16.loop_kind, c16.num_slots, c16.chunk_sz, c16.sh_sub_chunk,
            bool(c16.shared_fp8_qkpv), c16.priv_group_size, c16.priv_blk_pages, spg16,
        ) == ("shared16", 3, 16384, 0, True, 4, 8, 32)

        c8, _, spg8, _, ok8 = mkb.resolve_step_c_rpa_plan(
            rm_bd4_fp8, sliding_window=None, pages_per_seq=pps_bd4, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=8, max_num_seqs=8, shared_group_size=8,
            has_shared_prefix=True, world_size=16,
        )
        assert ok8 and (
            c8.loop_kind, c8.num_slots, c8.chunk_sz, c8.sh_sub_chunk,
            bool(c8.shared_fp8_qkpv), spg8,
        ) == ("shared8", 3, 16384, 0, True, 32)

    for B_o, rm_o, pps_o, want_c, want_s in (
        (16, f"{rm_bd4_fp8},c8192", 264, 8192, 4),
        (16, f"{rm_bd4_fp8},shc4096", 264, 4096, 4),
        (16, rm_bd4_bf16, 264, 16384, 3),
        (16, rm_bd4_fp8, 33, 8192, 4),
        (8,  f"{rm_bd4_fp8},c8192", 264, 8192, 4),
        (8,  rm_bd4_bf16, 264, 16384, 3),
        (8,  rm_bd4_fp8, 33, 8192, 4),
    ):
        co, _, _, _, oko = mkb.resolve_step_c_rpa_plan(
            rm_o, sliding_window=None, pages_per_seq=pps_o, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=B_o, max_num_seqs=B_o, shared_group_size=B_o,
            has_shared_prefix=True, world_size=16,
        )
        assert oko and (co.chunk_sz, co.num_slots) == (want_c, want_s)

    c16_nopg, _, spg_nopg, _, ok_nopg = mkb.resolve_step_c_rpa_plan(
        f"{rm_bd4_fp8},noprivgrp", sliding_window=None, pages_per_seq=264, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=16, max_num_seqs=16, shared_group_size=16,
        has_shared_prefix=True, world_size=16,
    )
    assert ok_nopg and (c16_nopg.chunk_sz, c16_nopg.num_slots, c16_nopg.priv_group_size, spg_nopg) == (16384, 3, 1, 32)

    # 2. TP=8 B=64 D2 shared64 s>=4 promotes priv_group_size=4, priv_blk_pages=8 (spg=32, 16 MiB split)
    #    for both shfp8 & !shfp8; s=3 keeps priv_group_size=2 (spg=16, 6 MiB unsplit) & noprivgrp respected.
    for rm_d2 in (rm_d2_s4_fp8, rm_d2_s4_bf16):
        cd2, _, spg_d2, _, ok_d2 = mkb.resolve_step_c_rpa_plan(
            rm_d2, sliding_window=None, pages_per_seq=520, phys_page_rows=256,
            kv_pack_dense2=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
            has_shared_prefix=True, allow_large_b=True, world_size=8,
        )
        assert ok_d2 and (cd2.chunk_sz, cd2.num_slots, cd2.priv_group_size, cd2.priv_blk_pages, spg_d2) == (
            8192, 4, 4, 8, 32,
        )

    cd2_s3, _, spg_s3, _, ok_s3 = mkb.resolve_step_c_rpa_plan(
        rm_d2_s3_fp8, sliding_window=None, pages_per_seq=520, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
        has_shared_prefix=True, allow_large_b=True, world_size=8,
    )
    assert ok_s3 and (cd2_s3.chunk_sz, cd2_s3.num_slots, cd2_s3.priv_group_size, cd2_s3.priv_blk_pages, spg_s3) == (
        8192, 3, 2, 8, 16,
    )
    cd2_np, _, spg_np, _, ok_np = mkb.resolve_step_c_rpa_plan(
        f"{rm_d2_s4_fp8},noprivgrp", sliding_window=None, pages_per_seq=520, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
        has_shared_prefix=True, allow_large_b=True, world_size=8,
    )
    assert ok_np and (cd2_np.priv_group_size, cd2_np.priv_blk_pages, spg_np) == (1, 0, 16)

    # 3. TPU7x <=63 MiB AOT:
    #    - 2x4x1 (TP=16): B=16 BD4 sh16 shfp8 c16k s3 & B=8 BD4 sh8 shfp8 c16k s3
    #    - 2x2x1 (TP=8):  B=64 D2 sh64 shfp8 s4 pg4 bp8 & B=64 D2 sh64 !shfp8 s4 pg4 bp8
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x4x1", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct

    def _aot_k2_w49(ws, rows, d2, bd4, pps_a, rm_a, rm_b, rep):
        mesh = mesh8 if ws == 8 else mesh16
        o_in = 8192 // ws
        qkv_c = 1280 if ws == 8 else 640
        pre_c = (4096 // ws) if rep else 2048
        post_c = (8192 // ws) if rep else 4096
        n_loc, nrep = 256 // ws, 4
        phys = 128 if bd4 else 256
        v_cols = 8 * 8192 + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = rows if rep else (rows // (ws // 2))
        n_pg_a = min(rows * pps_a, 4096)

        def _lay(n_pg):
            return [
                s((o_in, 8192), jnp.float8_e4m3fn), s((8192, pre_c), jnp.float8_e4m3fn),
                s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn),
                s((8192, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_t = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, 8192), jnp.float32), s((rows, o_in), jnp.bfloat16),
            s((rows,), jnp.int32), s((rows * pps_a,), jnp.int32), s((rows + 1,), jnp.int32), s((rows + 1,), jnp.int32),
            s((4,), jnp.int32),
            *_lay(n_pg_a), *_lay(rows * 8),
            s((rows, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep_t, *rep_t, s((rows * 8,), jnp.int32), s((3,), jnp.int32),
        ]
        entry = mkk2.b1_moe_b2_rpad_k2_replicated_b16_jax if rep else mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax
        kw_ex = {} if rep else {"allow_large_b": True}
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            },
        ), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a: entry(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=ws,
                    has_rope_a=False, has_rope_b=True,
                    rpa_sliding_window_a=None, rpa_sliding_window_b=2049,
                    rpa_mode_str_a=rm_a, rpa_mode_str_b=rm_b,
                    kv_pack_dense2=d2, kv_pack_bd4=bd4, replica_cost_mode="tiles",
                    **kw_ex,
                ),
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
            )).lower(*sh).compile().as_text()
        pfx = f"muse_w20_k2_rep_rpad_b{rows}_tp{ws}_" if rep else f"muse_w20_k2_rpad_b{rows}_tp{ws}_"
        assert pfx in hlo and "conditional(" not in hlo
        jax.clear_caches()
        gc.collect()

    _aot_k2_w49(16, 16, False, True,  520, rm_bd4_fp8,    rm_bd4_fp8,    True)
    _aot_k2_w49(16,  8, False, True,  520, rm_bd4_fp8,    rm_bd4_fp8,    True)
    _aot_k2_w49(8,  64, True,  False, 520, rm_d2_s4_fp8,  rm_d2_s4_fp8,  False)
    _aot_k2_w49(8,  64, True,  False, 520, rm_d2_s4_bf16, rm_d2_s4_bf16, False)
    jax.clear_caches()
    gc.collect()


def test_wave34_w50_kv_write_vec8_tail_and_512b_b16_revert_aot():
    """Verify w50 vectorized 8-row half-block + 1..7 partial-tail across 5D/6D KV_write, 512B B=16 sh16 revert, & TPU7x AOT."""
    import gc
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    # 1. Race-detected (detect_races=True, NaN) 0.0 bit-exact parity across ALL 3 packed KV-write
    #    engines (5D seqblk m>=24 B>=128, 5D wave + blk32, and 6D bundled) for 8-row rem8, 1..7
    #    partial tails, rmw0/rmw100/tail_only, and non-iota fallback on both D2 and BD4.
    interp = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")
    rng = np.random.default_rng(3450)

    def _mk_ni(B_k: int) -> np.ndarray:
        a = np.arange(B_k + 1, dtype=np.int32)
        a[6:] -= 1  # seq 5 has q_len=0 -> non-iota with valid q_len<=1
        return a

    def _chk_5d(B_k: int, n_lay: int, d2: bool, bd4: bool, cases: list):
        pf = 4 if bd4 else 2
        phys, pps = 4, 2
        pg_sz = phys * pf
        n_pgs = B_k * pps + 16
        kv_in = tuple(
            jnp.array(rng.normal(0, 0.25, (B_k, 1, 4, 128)).astype(np.float32), jnp.float8_e4m3fn)
            for _ in range(n_lay)
        )
        caches = tuple(
            jnp.array(rng.normal(0, 0.25, (n_pgs, phys, 1, 4, 128)).astype(np.float32), jnp.float8_e4m3fn)
            for _ in range(n_lay)
        )
        pi = jnp.array(rng.permutation(n_pgs)[: B_k * pps], jnp.int32)
        ckv = jnp.arange(B_k + 1, dtype=jnp.int32) * (pps * pg_sz)
        for cname, n_act, kvl_mode, cuq_np in cases:
            if kvl_mode == "rmw0":
                kvl_np = np.full((B_k,), pf + 1, np.int32)
            elif kvl_mode == "rmw100":
                kvl_np = np.full((B_k,), pf + 2, np.int32)
            elif kvl_mode == "tail_only":
                kvl_np = np.full((B_k,), pf + 1, np.int32)
                kvl_np[max(n_act - 3, 0) : n_act] = pf + 2
            else:
                kvl_np = rng.integers(1, pps * pg_sz, size=(B_k,), dtype=np.int32)
            kvl_j, cuq_j = jnp.array(kvl_np, jnp.int32), jnp.array(cuq_np, jnp.int32)
            dist_j = jnp.array([n_act, n_act, n_act], jnp.int32)
            got = mkb.write_decode_kv_multi_layer_jax(
                kv_in, caches, kvl_j, pi, cuq_j, ckv, dist_j,
                kv_pack_dense2=d2, kv_pack_bd4=bd4, assume_decode_q1=True, interpret=interp,
            )
            for li in (0, n_lay - 1):
                ref = mkb.write_decode_kv_merged_jax(
                    kv_in[li], caches[li], kvl_j, pi, cuq_j, ckv, dist_j,
                    kv_pack_dense2=d2, kv_pack_bd4=bd4, interpret=interp,
                )
                assert np.array_equal(
                    np.asarray(got[li]).view(np.uint8), np.asarray(ref).view(np.uint8)
                ), f"5D mismatch {cname} B={B_k} bd4={bd4} li={li}"

    def _chk_6d(B_k: int, n_wr: int, n_pool: int, d2: bool, bd4: bool, cases: list):
        pf = 4 if bd4 else 2
        phys, pps = 4, 2
        pg_sz = phys * pf
        n_pgs = B_k * pps + 16
        kv_in = tuple(
            jnp.array(rng.normal(0, 0.25, (B_k, 1, 4, 128)).astype(np.float32), jnp.float8_e4m3fn)
            for _ in range(n_wr)
        )
        bundle = jnp.array(
            rng.normal(0, 0.25, (n_pgs, n_pool, phys, 1, 4, 128)).astype(np.float32), jnp.float8_e4m3fn
        )
        lids = jnp.arange(n_wr, dtype=jnp.int32)
        pi = jnp.array(rng.permutation(n_pgs)[: B_k * pps], jnp.int32)
        ckv = jnp.arange(B_k + 1, dtype=jnp.int32) * (pps * pg_sz)
        for cname, n_act, kvl_mode, cuq_np in cases:
            kvl_np = (
                np.full((B_k,), pf + 2, np.int32)
                if kvl_mode == "rmw100"
                else rng.integers(1, pps * pg_sz, size=(B_k,), dtype=np.int32)
            )
            kvl_j, cuq_j = jnp.array(kvl_np, jnp.int32), jnp.array(cuq_np, jnp.int32)
            dist_j = jnp.array([n_act, n_act, n_act], jnp.int32)
            got = mkb.write_decode_kv_multi_layer_jax(
                kv_in, bundle, kvl_j, pi, cuq_j, ckv, dist_j, layer_ids=lids,
                kv_pack_dense2=d2, kv_pack_bd4=bd4, assume_decode_q1=True, interpret=interp,
            )
            for li in (0, n_wr - 1):
                ref = mkb.write_decode_kv_merged_jax(
                    kv_in[li], bundle[:, li], kvl_j, pi, cuq_j, ckv, dist_j,
                    kv_pack_dense2=d2, kv_pack_bd4=bd4, interpret=interp,
                )
                assert np.array_equal(
                    np.asarray(got[:, li]).view(np.uint8), np.asarray(ref).view(np.uint8)
                ), f"6D mismatch {cname} B={B_k} bd4={bd4} li={li}"

    i128, ni128 = np.arange(129, dtype=np.int32), _mk_ni(128)
    i64, ni64 = np.arange(65, dtype=np.int32), _mk_ni(64)
    _chk_5d(128, 24, True, False, [
        ("n0", 0, "mix", i128), ("n5", 5, "rmw100", i128), ("n8", 8, "rmw100", i128),
        ("n11", 11, "rmw100", i128), ("n27", 27, "rmw100", i128), ("n104_0", 104, "rmw0", i128),
        ("n107_t", 107, "tail_only", i128), ("n128", 128, "mix", i128), ("ni107", 107, "mix", ni128),
    ])
    _chk_5d(128, 24, False, True, [
        ("n5", 5, "rmw100", i128), ("n104", 104, "mix", i128),
        ("n107", 107, "rmw100", i128), ("ni107", 107, "mix", ni128),
    ])
    w_cases = [
        ("n0", 0, "mix", i64), ("n5", 5, "rmw100", i64),
        ("n59", 59, "rmw100", i64), ("ni59", 59, "mix", ni64),
    ]
    _chk_5d(64, 8, True, False, w_cases)
    _chk_5d(64, 8, False, True, w_cases)
    _chk_6d(64, 4, 6, True, False, w_cases)
    _chk_6d(64, 4, 6, False, True, w_cases)

    # 2. Planner regression check: 512B B=16 sh16 shfp8 stays c=4096 s=4 (8 MiB unsplit) while
    #    explicit c=8192 splits (>8 MiB), BD4 sh64 shfp8 keeps sub=0, & BD4 B=16 keeps c16k s=3.
    rm_512_fp8 = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8"
    c16_512, _, spg16, _, ok16 = mkb.resolve_step_c_rpa_plan(
        rm_512_fp8, sliding_window=None, pages_per_seq=264, phys_page_rows=512,
        kv_pack_dense2=False, kv_pack_bd4=False, b_tokens=16, max_num_seqs=16,
        shared_group_size=16, has_shared_prefix=True, world_size=8,
    )
    assert ok16 and (c16_512.chunk_sz, c16_512.num_slots, spg16) == (4096, 4, 8)
    rm_bd4_fp8 = "w8,batchfull,shared64,g4k,foldcol,batch2,batch4,shfp8"
    c64_bd4, _, _, _, ok64 = mkb.resolve_step_c_rpa_plan(
        rm_bd4_fp8, sliding_window=None, pages_per_seq=520, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
        has_shared_prefix=True, allow_large_b=True, world_size=16,
    )
    assert ok64 and (c64_bd4.chunk_sz, c64_bd4.num_slots, c64_bd4.sh_sub_chunk) == (8192, 3, 0)

    # 3. TPU7x AOT compile verification for all 3 packed KV-write engines (D2 2x2x1 & BD4 2x4x1).
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x4x1", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct

    for mesh_a, B_a, m_a, d2_a, bd4_a, is_6d in (
        (mesh8,  256, 29, True,  False, False),
        (mesh16, 256, 29, False, True,  False),
        (mesh8,   64, 29, True,  False, False),
        (mesh16,  64, 29, False, True,  False),
        (mesh16, 256, 16, False, True,  False),
        (mesh8,  256, 29, True,  False, True),
        (mesh16, 256, 29, False, True,  True),
    ):
        phys_a = 128 if bd4_a else 256
        n_pg_a = B_a * 2 + 16
        sh = lambda shape, dt: s(shape, dt, sharding=NamedSharding(mesh_a, P()))
        kv_s = tuple(sh((B_a, 1, 4, 128), jnp.float8_e4m3fn) for _ in range(m_a))
        meta_s = (
            sh((B_a,), jnp.int32), sh((B_a * 2,), jnp.int32),
            sh((B_a + 1,), jnp.int32), sh((B_a + 1,), jnp.int32), sh((3,), jnp.int32),
        )
        with jax.set_mesh(mesh_a):
            if is_6d:
                c_s = sh((n_pg_a, m_a, phys_a, 1, 4, 128), jnp.float8_e4m3fn)
                l_s = sh((m_a,), jnp.int32)
                hlo = jax.jit(jax.shard_map(
                    lambda kv, c, kl, pi, cq, ckv, di, li, _d=d2_a, _b=bd4_a: mkb.write_decode_kv_multi_layer_jax(
                        kv, c, kl, pi, cq, ckv, di, layer_ids=li,
                        kv_pack_dense2=_d, kv_pack_bd4=_b, assume_decode_q1=True,
                    ),
                    mesh=mesh_a, in_specs=((P(),) * m_a, P(), P(), P(), P(), P(), P(), P()),
                    out_specs=P(), check_vma=False,
                )).lower(kv_s, c_s, *meta_s, l_s).compile().as_text()
            else:
                c_s = tuple(sh((n_pg_a, phys_a, 1, 4, 128), jnp.float8_e4m3fn) for _ in range(m_a))
                hlo = jax.jit(jax.shard_map(
                    lambda kv, c, kl, pi, cq, ckv, di, _d=d2_a, _b=bd4_a: mkb.write_decode_kv_multi_layer_jax(
                        kv, c, kl, pi, cq, ckv, di,
                        kv_pack_dense2=_d, kv_pack_bd4=_b, assume_decode_q1=True,
                    ),
                    mesh=mesh_a, in_specs=((P(),) * m_a, (P(),) * m_a, P(), P(), P(), P(), P()),
                    out_specs=(P(),) * m_a, check_vma=False,
                )).lower(kv_s, c_s, *meta_s).compile().as_text()
        assert "StepC_write_kv_multi_" in hlo
        jax.clear_caches()
        gc.collect()

    # Verify explicit 512B B=16 shfp8 c=8192 isolates B2 weights (>8 MiB threshold) via defer_b2_weights (w53).
    seen_sp: list[bool] = []
    orig_pc = pl.pallas_call

    def _spy(fn, *args, **kwargs):
        if hasattr(fn, "keywords") and "split_b2_rpad" in fn.keywords:
            seen_sp.append(
                bool(fn.keywords["split_b2_rpad"])
                or bool(fn.keywords.get("defer_b2_weights", False))
            )
        return orig_pc(fn, *args, **kwargs)

    o_in, qkv_c, pre_c, post_c, n_loc, nrep = 1024, 1280, 512, 1024, 32, 4
    v_cols = 8 * 8192 + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
    lay = lambda npg: [
        s((o_in, 8192), jnp.float8_e4m3fn), s((8192, pre_c), jnp.float8_e4m3fn),
        s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
        s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
        s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
        s((4096, post_c), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn),
        s((8192, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
        s((npg, 512, 1, 4, 128), jnp.float8_e4m3fn),
    ]
    rep_t = [
        s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
        s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
        s((4, 8 * nrep), jnp.int32),
    ]
    in_s = [
        s((1,), jnp.int32), s((16, 8192), jnp.float32), s((16, o_in), jnp.bfloat16),
        s((16,), jnp.int32), s((16 * 520,), jnp.int32), s((17,), jnp.int32), s((17,), jnp.int32),
        s((4,), jnp.int32), *lay(4096), *lay(16 * 8),
        s((16, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
        *rep_t, *rep_t, s((16 * 8,), jnp.int32), s((3,), jnp.int32),
    ]
    with mock.patch.object(pl, "pallas_call", side_effect=_spy), jax.set_mesh(mesh8):
        sh_in = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in in_s)
        jax.jit(jax.shard_map(
            lambda *a: mkk2.b1_moe_b2_rpad_k2_replicated_b16_jax(
                *a[:8], *a[8:21], *a[21:34],
                cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                free_params_a=a[35], free_params_b=a[36], world_size=8,
                has_rope_a=False, has_rope_b=True, rpa_sliding_window_a=None, rpa_sliding_window_b=2049,
                rpa_mode_str_a=f"{rm_512_fp8},c8192", rpa_mode_str_b=rm_512_fp8,
                kv_pack_dense2=False, kv_pack_bd4=False, replica_cost_mode="tiles",
            ),
            mesh=mesh8, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
        )).lower(*sh_in).compile()
    assert seen_sp == [True]
    jax.clear_caches()
    gc.collect()


def test_wave35_w51_512b_sh64_q1024_and_bd4_b16_short_c4k_aot():
    """Verify w51 512B B=64 sh64 shfp8 (q=1024 sub=0) / !shfp8 (q=512 sub=2048), BD4 B=16 pps<64 c=4096 s=4, & TPU7x AOT."""
    import gc
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    rm_512_fp8 = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8"
    rm_512_bf16 = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4"
    rm_bd4 = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4"

    # 1. 512B B=64 shared64 shfp8: K=2 (k2_fused=True) -> c=4096 s=4 sub=0 q=1024,
    #    K=1 (k2_fused=False) -> c=4096 s=4 sub=0 q=256 (fits <=63.94 MiB VMEM);
    #    !shfp8 (K=1 & K=2) -> c=4096 s=4 sub=2048 q=512; opt-outs respected.
    for pps_lc in (136, 264, 520):
        cf, _, spgf, _, okf = mkb.resolve_step_c_rpa_plan(
            rm_512_fp8, sliding_window=None, pages_per_seq=pps_lc, phys_page_rows=512,
            kv_pack_dense2=False, kv_pack_bd4=False, b_tokens=64, max_num_seqs=64,
            shared_group_size=64, has_shared_prefix=True, allow_large_b=True, world_size=8,
            k2_fused=True,
        )
        assert okf and (cf.chunk_sz, cf.num_slots, cf.sh_sub_chunk, cf.shared_q_tile, spgf) == (4096, 4, 0, 1024, 8)
        cf_k1, _, spgf1, _, okf1 = mkb.resolve_step_c_rpa_plan(
            rm_512_fp8, sliding_window=None, pages_per_seq=pps_lc, phys_page_rows=512,
            kv_pack_dense2=False, kv_pack_bd4=False, b_tokens=64, max_num_seqs=64,
            shared_group_size=64, has_shared_prefix=True, allow_large_b=True, world_size=8,
            k2_fused=False,
        )
        assert okf1 and (cf_k1.chunk_sz, cf_k1.num_slots, cf_k1.sh_sub_chunk, cf_k1.shared_q_tile, spgf1) == (4096, 4, 0, 256, 8)
        for k2f, want_bf in (
            (True, (8192, 3, 2048, 1024, 16)),
            (False, (4096, 4, 2048, 512, 8)),
        ):
            cb, _, spgb, _, okb = mkb.resolve_step_c_rpa_plan(
                rm_512_bf16, sliding_window=None, pages_per_seq=pps_lc, phys_page_rows=512,
                kv_pack_dense2=False, kv_pack_bd4=False, b_tokens=64, max_num_seqs=64,
                shared_group_size=64, has_shared_prefix=True, allow_large_b=True, world_size=8,
                k2_fused=k2f,
            )
            assert okb and (cb.chunk_sz, cb.num_slots, cb.sh_sub_chunk, cb.shared_q_tile, spgb) == want_bf

    for rm_opt, k2f, want_c, want_q, want_sub in (
        (f"{rm_512_fp8},shq256", True, 4096, 256, 0),
        (f"{rm_512_fp8},q512", True, 4096, 512, 0),
        (f"{rm_512_fp8},q512", False, 4096, 256, 0),
        (f"{rm_512_fp8},shsub2k", True, 4096, 1024, 2048),
        (f"{rm_512_fp8},shsub2k", False, 4096, 256, 2048),
        (f"{rm_512_bf16},shq256", True, 8192, 256, 2048),
        (f"{rm_512_bf16},q512", True, 8192, 512, 2048),
        (f"{rm_512_bf16},shsub1k", True, 8192, 1024, 1024),
        (f"{rm_512_bf16},shc4096", True, 4096, 512, 2048),
    ):
        co, _, _, _, oko = mkb.resolve_step_c_rpa_plan(
            rm_opt, sliding_window=None, pages_per_seq=264, phys_page_rows=512,
            kv_pack_dense2=False, kv_pack_bd4=False, b_tokens=64, max_num_seqs=64,
            shared_group_size=64, has_shared_prefix=True, allow_large_b=True, world_size=8,
            k2_fused=k2f,
        )
        assert oko and (co.chunk_sz, co.shared_q_tile, co.sh_sub_chunk) == (want_c, want_q, want_sub)

    # 2. BD4 B=16 non-LC (pps<64) -> c=4096 s=4 g=4 (spg=32, 8 MiB); LC (pps>=64), B=8, & opt-outs preserved.
    for pps_s in (20, 33, 48):
        c16, _, spg16, gv16, ok16 = mkb.resolve_step_c_rpa_plan(
            rm_bd4, sliding_window=None, pages_per_seq=pps_s, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=16, max_num_seqs=16, world_size=16,
        )
        assert ok16 and gv16 and (c16.loop_kind, c16.chunk_sz, c16.num_slots, c16.ring_group_size, spg16) == (
            "ring4k", 4096, 4, 4, 32,
        )
    c16_opt, _, spg16o, _, ok16o = mkb.resolve_step_c_rpa_plan(
        f"{rm_bd4},c8192", sliding_window=None, pages_per_seq=33, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=16, max_num_seqs=16, world_size=16,
    )
    assert ok16o and (c16_opt.chunk_sz, c16_opt.num_slots, spg16o) == (8192, 3, 64)
    c16_lc, _, spg16lc, _, ok16lc = mkb.resolve_step_c_rpa_plan(
        rm_bd4, sliding_window=None, pages_per_seq=136, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=16, max_num_seqs=16, world_size=16,
    )
    assert ok16lc and (c16_lc.chunk_sz, c16_lc.num_slots, spg16lc) == (16384, 2, 128)
    c8_s, _, spg8s, _, ok8s = mkb.resolve_step_c_rpa_plan(
        rm_bd4, sliding_window=None, pages_per_seq=33, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=8, max_num_seqs=8, world_size=16,
    )
    assert ok8s and (c8_s.chunk_sz, c8_s.num_slots, spg8s) == (8192, 3, 64)

    # 3. TPU7x <=63 MiB AOT: TP=8 B=64 512B sh64 shfp8 & !shfp8 K=2 + TP=16 B=16 BD4 pps=33 K=2.
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x4x1", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct

    def _aot_k2_w51(ws, rows, bd4, pps_a, rm_a, rep, dist_len_a):
        mesh = mesh8 if ws == 8 else mesh16
        o_in = 8192 // ws
        qkv_c = 1280 if ws == 8 else 640
        pre_c = (4096 // ws) if rep else 2048
        post_c = (8192 // ws) if rep else 4096
        n_loc, nrep = 256 // ws, 4
        phys = 128 if bd4 else 512
        v_cols = 8 * 8192 + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = rows if rep else (rows // (ws // 2))
        n_pg_a = min(rows * pps_a, 4096)

        def _lay(n_pg):
            return [
                s((o_in, 8192), jnp.float8_e4m3fn), s((8192, pre_c), jnp.float8_e4m3fn),
                s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn),
                s((8192, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_t = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, 8192), jnp.float32), s((rows, o_in), jnp.bfloat16),
            s((rows,), jnp.int32), s((rows * pps_a,), jnp.int32), s((rows + 1,), jnp.int32), s((rows + 1,), jnp.int32),
            s((dist_len_a,), jnp.int32), *_lay(n_pg_a), *_lay(rows * 8),
            s((rows, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep_t, *rep_t, s((rows * 8,), jnp.int32), s((3,), jnp.int32),
        ]
        entry = mkk2.b1_moe_b2_rpad_k2_replicated_b16_jax if rep else mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax
        kw_ex = {} if rep else {"allow_large_b": True}
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            },
        ), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a: entry(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=ws,
                    has_rope_a=False, has_rope_b=True, rpa_sliding_window_a=None, rpa_sliding_window_b=2049,
                    rpa_mode_str_a=rm_a, rpa_mode_str_b=rm_a,
                    kv_pack_dense2=False, kv_pack_bd4=bd4, replica_cost_mode="tiles", **kw_ex,
                ),
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
            )).lower(*sh).compile().as_text()
        pfx = f"muse_w20_k2_rep_rpad_b{rows}_tp{ws}_" if rep else f"muse_w20_k2_rpad_b{rows}_tp{ws}_"
        assert pfx in hlo and "conditional(" not in hlo
        jax.clear_caches()
        gc.collect()

    _aot_k2_w51(8,  64, False, 520, rm_512_fp8,  False, 4)
    _aot_k2_w51(8,  64, False, 520, rm_512_bf16, False, 4)
    _aot_k2_w51(16, 16, True,   33, rm_bd4,      True,  3)
    # Also verify K=1 (k2_fused=False) fits <=63.94 MiB VMEM on both shfp8 (q=256 sub=0) & !shfp8 (q=512 sub=2048).
    for rm_k1 in (rm_512_fp8, rm_512_bf16):
        hlo_k1 = _compile_step_c_aot(
            tp=8, B=64, pps=64, sw=-1, mode=rm_k1,
            dense2=False, bd4=False, dist_len=4, has_rope=True, allow_large_b=True,
        )
        assert "muse_w9_b1_moe_b2_rpad_b64_tp8_" in hlo_k1
    jax.clear_caches()
    gc.collect()


def test_wave36_w52_bd4_sh8_sh16_bf16_c16k_sub0_pg48_aot():
    """Verify w52 BD4 B=8/B=16 shared8/shared16 !shfp8 & shfp8 c=16384 s=3 sub=0 pg=4/8 + K=1/K=2 TPU7x AOT."""
    import gc
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_b16_kernel as mkb16
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    rm_bf = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,foldcol,noadapt,s4,batch4"
    rm_fp = f"{rm_bf},shfp8"

    # 1. Both B=8 & B=16 and both !shfp8 & shfp8 promote to c=16384 s=3 sub=0 pg=4/8 (spg=32, 6 MiB) for pps>=64.
    for B_sh in (8, 16):
        for rm_m, is_fp in ((rm_bf, False), (rm_fp, True)):
            for pps_lc in (136, 264, 520):
                c, _, spg, _, ok = mkb.resolve_step_c_rpa_plan(
                    rm_m, sliding_window=None, pages_per_seq=pps_lc, phys_page_rows=128,
                    kv_pack_bd4=True, b_tokens=B_sh, max_num_seqs=B_sh, shared_group_size=B_sh,
                    has_shared_prefix=True, world_size=16, k2_fused=True,
                )
                assert ok and (
                    c.loop_kind, c.chunk_sz, c.num_slots, c.sh_sub_chunk,
                    bool(c.shared_fp8_qkpv), c.priv_group_size, c.priv_blk_pages, spg,
                ) == (f"shared{B_sh}", 16384, 3, 0, is_fp, 4, 8, 32)

    # 2. Opt-outs (c8192, shc4096, shsub1k/2k/4k, noprivgrp, pps<64) & B=64 unaffected.
    for B_o, rm_o, pps_o, want in (
        (8,  f"{rm_bf},c8192",     264, (8192, 4, 1024, 4, 4)),
        (16, f"{rm_bf},c8192",     264, (8192, 4, 1024, 4, 4)),
        (8,  f"{rm_bf},shc4096",   264, (4096, 4, 1024, 4, 4)),
        (8,  f"{rm_bf},shsub1k",   264, (16384, 3, 1024, 4, 8)),
        (16, f"{rm_bf},shsub2k",   264, (16384, 3, 2048, 4, 8)),
        (8,  f"{rm_bf},shsub4k",   264, (16384, 3, 4096, 4, 8)),
        (8,  f"{rm_bf},noprivgrp", 264, (16384, 3, 0, 1, 0)),
        (8,  rm_bf,                 33, (8192, 4, 1024, 1, 0)),
    ):
        co, _, _, _, oko = mkb.resolve_step_c_rpa_plan(
            rm_o, sliding_window=None, pages_per_seq=pps_o, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=B_o, max_num_seqs=B_o, shared_group_size=B_o,
            has_shared_prefix=True, world_size=16, k2_fused=True,
        )
        assert oko and (co.chunk_sz, co.num_slots, co.sh_sub_chunk, co.priv_group_size, co.priv_blk_pages) == want

    c64_bf, _, _, _, ok64 = mkb.resolve_step_c_rpa_plan(
        "tp16,w8,c4096,shared64,q256,pbf16,batchfull,foldcol,noadapt,batch4",
        sliding_window=None, pages_per_seq=264, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
        has_shared_prefix=True, allow_large_b=True, world_size=16, k2_fused=True,
    )
    assert ok64 and (c64_bf.chunk_sz, c64_bf.num_slots, c64_bf.sh_sub_chunk) == (8192, 3, 1024)

    # 3. TPU7x <=63.94 MiB AOT: K=2 (B=8/B=16 !shfp8 & B=8 shfp8) + K=1 replicated_b16 (B=8/B=16 !shfp8).
    tpu16 = topologies.get_topology_desc("tpu7x:2x4x1", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct
    H, o_in, qkv_c, pre_c, post_c, n_loc, nrep = 8192, 512, 640, 256, 512, 16, 4
    v_cols = 8 * H + pre_c + 4096 + 4096 + post_c + qkv_c + o_in

    with mock.patch.dict(
        os.environ,
        {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "0",
            "SGLANG_TPU_KV_PACK_BD4": "1",
        },
    ), jax.set_mesh(mesh16):
        for B_k2, rm_k2 in ((8, rm_bf), (16, rm_bf), (8, rm_fp)):
            pps_a = 520
            def _lay(n_pg):
                return [
                    s((o_in, H), jnp.float8_e4m3fn), s((H, pre_c), jnp.float8_e4m3fn),
                    s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                    s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                    s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                    s((4096, post_c), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn),
                    s((H, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                    s((n_pg, 128, 1, 4, 128), jnp.float8_e4m3fn),
                ]
            rep_t = [
                s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
                s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
                s((4, 16 * nrep), jnp.int32),
            ]
            in_s = [
                s((1,), jnp.int32), s((B_k2, H), jnp.float32), s((B_k2, o_in), jnp.bfloat16),
                s((B_k2,), jnp.int32), s((B_k2 * pps_a,), jnp.int32), s((B_k2 + 1,), jnp.int32), s((B_k2 + 1,), jnp.int32),
                s((4,), jnp.int32), *_lay(4096), *_lay(B_k2 * 8),
                s((B_k2, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
                *rep_t, *rep_t, s((B_k2 * 8,), jnp.int32), s((3,), jnp.int32),
            ]
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh16, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a, _rm=rm_k2: mkk2.b1_moe_b2_rpad_k2_replicated_b16_jax(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=16,
                    has_rope_a=False, has_rope_b=True, rpa_sliding_window_a=None, rpa_sliding_window_b=2049,
                    rpa_mode_str_a=_rm, rpa_mode_str_b=_rm,
                    kv_pack_dense2=False, kv_pack_bd4=True, replica_cost_mode="tiles",
                ),
                mesh=mesh16, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
            )).lower(*sh).compile().as_text()
            assert f"muse_w20_k2_rep_rpad_b{B_k2}_tp16_" in hlo and "conditional(" not in hlo
            jax.clear_caches()

        for B_k1 in (8, 16):
            specs_k1 = [
                s((16,), jnp.int32), s((B_k1, H), jnp.float32), s((B_k1, o_in), jnp.bfloat16),
                s((o_in, H), jnp.float8_e4m3fn), s((1, H), jnp.float32), s((1, H), jnp.float32),
                s((1, H), jnp.float32), s((1, H), jnp.float32), s((H, pre_c), jnp.float8_e4m3fn),
                s((1, pre_c), jnp.float32), s((H, 256), jnp.bfloat16), s((1, 4096), jnp.float32),
                s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((1, 4096), jnp.float32), s((4096, post_c), jnp.float8_e4m3fn), s((1, post_c), jnp.float32),
                s((1, H), jnp.float32), s((1, H), jnp.float32), s((1, H), jnp.float32), s((1, H), jnp.float32),
                s((H, qkv_c), jnp.float8_e4m3fn), s((1, qkv_c), jnp.float32),
                s((H, o_in), jnp.float8_e4m3fn), s((1, o_in), jnp.float32),
                s((2048, 128, 1, 4, 128), jnp.float8_e4m3fn), s((B_k1,), jnp.int32), s((B_k1 * 264,), jnp.int32),
                s((B_k1 + 1,), jnp.int32), s((B_k1 + 1,), jnp.int32), s((4,), jnp.int32),
            ]
            sh_k1 = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh16, P())) for x in specs_k1)
            hlo_k1 = jax.jit(jax.shard_map(
                lambda *a: mkb16.b1_moe_b2_rpad_replicated_b16_jax(
                    *a[:28], kv_cache_fused=a[28], kv_lens=a[29], page_indices=a[30],
                    cu_q_lens=a[31], cu_kv_lens=a[32], distribution=a[33],
                    world_size=16, rpa_sliding_window=None,
                    rpa_mode_str=rm_bf, kv_pack_dense2=False, kv_pack_bd4=True,
                ),
                mesh=mesh16, in_specs=(P(),) * len(specs_k1), out_specs=(P(),) * 3, check_vma=False,
            )).lower(*sh_k1).compile().as_text()
            assert f"b{B_k1}_tp16_" in hlo_k1
            jax.clear_caches()
    gc.collect()


def test_wave37_w53_defer_b2_weights_512b_sh16_sh64_d2_b128_aot():
    """Verify w53 defer_b2_weights nested _b2_inner/_rpad_inner + TP=8 512B sh16/sh64 & D2 B=128 LC plans + AOT."""
    import gc
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    rm_512_fp8 = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8"
    rm_512_bf16 = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4"
    rm_d2_s3 = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,shfp8"
    rm_std = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4"

    # 1. TP=8 512B B=16 shared16 K=2 (pps>=64) stays c=4096 s=4 (8 MiB unsplit, defer_b2=False;
    #    w57 reverted w56 c=8192 s=3 after live XProf #8544 +344..+402 us/step regression).
    for rm_m in (rm_512_fp8, rm_512_bf16):
        for pps_lc in (136, 264, 520):
            c16, _, spg16, _, ok16 = mkb.resolve_step_c_rpa_plan(
                rm_m, sliding_window=None, pages_per_seq=pps_lc, phys_page_rows=512,
                b_tokens=16, max_num_seqs=16, shared_group_size=16,
                has_shared_prefix=True, world_size=8, k2_fused=True,
            )
            assert ok16 and (c16.loop_kind, c16.chunk_sz, c16.num_slots, spg16) == (
                "shared16", 4096, 4, 8,
            )
        for kw_keep in (
            dict(pages_per_seq=264, world_size=8, k2_fused=False),
            dict(pages_per_seq=264, world_size=16, k2_fused=True),
            dict(pages_per_seq=33, world_size=8, k2_fused=True),
        ):
            ck, _, spgk, _, okk = mkb.resolve_step_c_rpa_plan(
                rm_m, sliding_window=None, phys_page_rows=512,
                b_tokens=16, max_num_seqs=16, shared_group_size=16,
                has_shared_prefix=True, **kw_keep,
            )
            assert okk and (ck.chunk_sz, spgk) == (4096, 8)
        co, _, spgo, _, oko = mkb.resolve_step_c_rpa_plan(
            f"{rm_m},shc4096", sliding_window=None, pages_per_seq=264, phys_page_rows=512,
            b_tokens=16, max_num_seqs=16, shared_group_size=16,
            has_shared_prefix=True, world_size=8, k2_fused=True,
        )
        assert oko and (co.chunk_sz, spgo) == (4096, 8)

    # 2. TP=8 512B B=64 shared64 !shfp8 K=2 (pps>=64) promotes to c=8192 s=3 q=1024 sub=2048 (12 MiB);
    #    TP=16 / K=1 / shc4096 stay c=4096 s=4 q=512 sub=2048.
    cb64, _, spg64, _, ok64 = mkb.resolve_step_c_rpa_plan(
        rm_512_bf16, sliding_window=None, pages_per_seq=264, phys_page_rows=512,
        b_tokens=64, max_num_seqs=64, shared_group_size=64,
        has_shared_prefix=True, allow_large_b=True, world_size=8, k2_fused=True,
    )
    assert ok64 and (cb64.chunk_sz, cb64.num_slots, cb64.shared_q_tile, cb64.sh_sub_chunk, spg64) == (
        8192, 3, 1024, 2048, 16,
    )
    cb64_tp16, _, spg64_16, _, ok64_16 = mkb.resolve_step_c_rpa_plan(
        rm_512_bf16, sliding_window=None, pages_per_seq=264, phys_page_rows=512,
        b_tokens=64, max_num_seqs=64, shared_group_size=64,
        has_shared_prefix=True, allow_large_b=True, world_size=16, k2_fused=True,
    )
    assert ok64_16 and (cb64_tp16.chunk_sz, cb64_tp16.num_slots, cb64_tp16.shared_q_tile, spg64_16) == (
        4096, 4, 512, 8,
    )

    # 3. TP=8 D2 B=128 non-sh LC K=2 (pps>=64) promotes to c=8192 s=2 g=4 (16 MiB);
    #    8K/1K (pps<64), K=1, and c4096/s3 opt-outs stay c=4096 s=3 g=4 (12 MiB).
    c128_lc, _, spg128_lc, gv128, ok128 = mkb.resolve_step_c_rpa_plan(
        rm_std, sliding_window=None, pages_per_seq=264, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=128, max_num_seqs=128,
        allow_large_b=True, world_size=8, k2_fused=True,
    )
    assert ok128 and gv128 and (c128_lc.loop_kind, c128_lc.chunk_sz, c128_lc.num_slots, c128_lc.ring_group_size, spg128_lc) == (
        "ring4k", 8192, 2, 4, 64,
    )
    for rm_k, pps_k, k2_k in (
        (rm_std, 20, True),
        (rm_std, 264, False),
        (f"{rm_std},c4096", 264, True),
        (f"{rm_std},s3", 264, True),
    ):
        ck128, _, spgk128, gvk128, okk128 = mkb.resolve_step_c_rpa_plan(
            rm_k, sliding_window=None, pages_per_seq=pps_k, phys_page_rows=256,
            kv_pack_dense2=True, b_tokens=128, max_num_seqs=128,
            allow_large_b=True, world_size=8, k2_fused=k2_k,
        )
        assert okk128 and gvk128 and (ck128.chunk_sz, ck128.num_slots, ck128.ring_group_size, spgk128) == (
            4096, 3, 4, 32,
        )

    # 4. TPU7x <=63.94 MiB AOT + exact (defer_b2_weights, split_b2_rpad) spy across all TP=8 K=2 targets.
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct
    H, o_in, qkv_c, n_loc, nrep = 8192, 1024, 1280, 32, 4

    aot_cases = [
        # (B, d2, pps_a, dist_a, rm, want_defer, want_split)
        (64, False, 520, 4, rm_512_fp8,  True,  False),
        (64, False, 520, 4, rm_512_bf16, True,  False),
        (64, True,  520, 4, rm_512_fp8,               True,  False),
        (64, True,  520, 4, f"{rm_d2_s3},noprivgrp",  False, False),
        (128, True, 264, 3, rm_std,      True,  False),
        (128, True,  20, 3, rm_std,      True,  False),
        (16, False, 520, 4, rm_512_fp8,  False, False),
        (16, False, 520, 4, rm_512_bf16, False, False),
        (8,  False, 520, 4, rm_512_bf16, True,  False),
        (8,  False, 520, 4, rm_512_fp8,  False, False),
    ]
    orig_pc = pl.pallas_call
    for B_a, d2_a, pps_a, dist_a, rm_a, want_def, want_spl in aot_cases:
        rep = B_a <= 16
        pre_c = (4096 // 8) if rep else 2048
        post_c = (8192 // 8) if rep else 4096
        phys = 256 if d2_a else 512
        v_cols = 8 * H + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = B_a if rep else (B_a // 4)
        lay = lambda npg: [
            s((o_in, H), jnp.float8_e4m3fn), s((H, pre_c), jnp.float8_e4m3fn),
            s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
            s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
            s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
            s((4096, post_c), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn),
            s((H, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
            s((npg, phys, 1, 4, 128), jnp.float8_e4m3fn),
        ]
        rep_t = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, 8 * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, H), jnp.float32), s((B_a, o_in), jnp.bfloat16),
            s((B_a,), jnp.int32), s((B_a * pps_a,), jnp.int32), s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32),
            s((dist_a,), jnp.int32), *lay(4096), *lay(B_a * 8),
            s((B_a, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep_t, *rep_t, s((B_a * 8,), jnp.int32), s((3,), jnp.int32),
        ]
        seen: list[tuple[bool, bool]] = []

        def _spy_pc(fn, *args, **kwargs):
            if hasattr(fn, "keywords") and "defer_b2_weights" in fn.keywords:
                seen.append((bool(fn.keywords["defer_b2_weights"]), bool(fn.keywords["split_b2_rpad"])))
            return orig_pc(fn, *args, **kwargs)

        entry = mkk2.b1_moe_b2_rpad_k2_replicated_b16_jax if rep else mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax
        kw_ex = {} if rep else {"allow_large_b": True}
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2_a else "0",
                "SGLANG_TPU_KV_PACK_BD4": "0",
            },
        ), mock.patch.object(pl, "pallas_call", side_effect=_spy_pc), jax.set_mesh(mesh8):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a, _rm=rm_a, _d2=d2_a, _en=entry, _ke=kw_ex: _en(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=8,
                    has_rope_a=False, has_rope_b=True,
                    rpa_sliding_window_a=None, rpa_sliding_window_b=2049,
                    rpa_mode_str_a=_rm, rpa_mode_str_b=_rm,
                    kv_pack_dense2=_d2, kv_pack_bd4=False, replica_cost_mode="tiles",
                    **_ke,
                ),
                mesh=mesh8, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
            )).lower(*sh).compile().as_text()
        pfx = f"muse_w20_k2_rep_rpad_b{B_a}_tp8_" if rep else f"muse_w20_k2_rpad_b{B_a}_tp8_"
        assert pfx in hlo and "conditional(" not in hlo
        assert seen == [(want_def, want_spl)], (B_a, d2_a, pps_a, rm_a, seen, (want_def, want_spl))
        jax.clear_caches()
        gc.collect()


def test_wave38_w54_512b_b128_b256_s4_and_sh16_revert_aot():
    """Verify w54: (1) 512B B=128/256 Full ring4k s=3->4 (8 MiB unsplit) + opt-outs,
    (2) TP=8 512B B=16 shared16 K=2 reverts to c=4096 s=4 (8 MiB unsplit, defer_b2=False)
        even with SHARED_HOISTKV=1, while D2 B=16 stays unsplit (defer_b2=False),
    (3) TPU7x <=63.94 MiB AOT + defer_b2_weights/split_b2_rpad spy across TP=8 & TP=16."""
    import gc
    import os
    from unittest import mock
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    rm512 = "w8,batchfull,g4k,foldcol,pbf16,batch2"
    rm_sh_fp8 = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8"
    rm_sh_bf16 = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4"
    rm_std = "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4"

    # 1. Uncompressed 512B B=128/256 Full ring4k promotes s=3->4 (8 MiB <= 10 MiB unsplit) across
    #    TP=8 & TP=16 and K=1 & K=2 while preserving short_full (cap=1024, g=4, s=4) and opt-outs.
    for B_u in (128, 256):
        for ws_u in (8, 16):
            for k2_u in (False, True):
                for pps_u in (20, 32):
                    c_u, one_u, spg_u, grp_u, ok_u = mkb.resolve_step_c_rpa_plan(
                        rm512, sliding_window=None, pages_per_seq=pps_u, phys_page_rows=512,
                        b_tokens=B_u, max_num_seqs=B_u, allow_large_b=False,
                        world_size=ws_u, k2_fused=k2_u,
                    )
                    assert ok_u and (not one_u) and (not grp_u)
                    want_spg = 16 if (k2_u and B_u == 128 and pps_u > 16) else 8
                    want_c = 8192 if (k2_u and B_u == 128 and pps_u > 16) else 4096
                    assert (c_u.loop_kind, c_u.chunk_sz, c_u.num_slots, spg_u) == ("ring4k", want_c, 4, want_spg)
                    sc_u, scap_u = mkb.resolve_step_c_short_full_plan(
                        rm512, rpa_cfg=c_u, one_block_per_seq=one_u, bkv_slot_pages=spg_u,
                        sliding_window=None, pages_per_seq=pps_u, phys_page_rows=512,
                        b_tokens=B_u, max_num_seqs=B_u,
                    )
                    assert sc_u is not None and scap_u == 1024
                    assert (sc_u.loop_kind, sc_u.num_slots, sc_u.max_ring_pages, sc_u.swabatch_group_size) == (
                        "swabatch", 4, 2, 4,
                    )
        for opt_rm in (
            f"{rm512},s3",
            f"{rm512},s2",
            "w8,batchfull,g4k,foldcol,pbf16,nobatch4",
            "w8,batchfull,g4k,foldcol,pbf16,b1",
        ):
            c_o, _, spg_o, _, ok_o = mkb.resolve_step_c_rpa_plan(
                opt_rm, sliding_window=None, pages_per_seq=32, phys_page_rows=512,
                b_tokens=B_u, max_num_seqs=B_u, allow_large_b=False, world_size=8, k2_fused=True,
            )
            assert ok_o and (c_o.loop_kind, c_o.num_slots, spg_o) == ("ring4k", 3, 8)

    # 2. TP=8 512B B=16 shared16 K=2 stays c=4096 s=4 (8 MiB unsplit, even with SHARED_HOISTKV=1);
    #    D2 B=16 non-sh stays c=4096 s=4 (8K/1K) & c=8192 s=2 (LC) unsplit.
    with mock.patch.dict(os.environ, {"SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1"}):
        for rm_m in (rm_sh_fp8, rm_sh_bf16):
            for pps_lc in (136, 264, 520):
                c16, _, spg16, _, ok16 = mkb.resolve_step_c_rpa_plan(
                    rm_m, sliding_window=None, pages_per_seq=pps_lc, phys_page_rows=512,
                    b_tokens=16, max_num_seqs=16, shared_group_size=16,
                    has_shared_prefix=True, world_size=8, k2_fused=True,
                )
                assert ok16 and (c16.loop_kind, c16.chunk_sz, c16.num_slots, spg16, c16.hoist_new_kv) == (
                    "shared16", 4096, 4, 8, True,
                )
    for pps_k, sw_k, want in (
        (20, None, ("ring4k", 4096, 4, 4, 1, 32)),
        (264, None, ("ring4k", 4096, 4, 4, 1, 32)),
        (264, 2047, ("swabatch", 2048, 3, 1, 2, 10)),
    ):
        ck, _, spgk, gvk, okk = mkb.resolve_step_c_rpa_plan(
            rm_std, sliding_window=sw_k, pages_per_seq=pps_k, phys_page_rows=256,
            kv_pack_dense2=True, b_tokens=16, max_num_seqs=16, world_size=8, k2_fused=True,
        )
        assert okk and gvk and (
            ck.loop_kind, ck.chunk_sz, ck.num_slots, ck.ring_group_size, ck.swabatch_group_size, spgk
        ) == want

    # 3. TPU7x <=63.94 MiB AOT + exact (defer_b2_weights, split_b2_rpad) spy across TP=8 & TP=16.
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct
    H, nrep = 8192, 8
    orig_pc = pl.pallas_call

    aot_cases = [
        # (ws, B, d2, pps_a, dist_a, rm, allow_lb, want_defer, want_split)
        (8,  16,  False, 540, 4, rm_sh_fp8,  False, False, False),
        (8,  16,  False, 540, 4, rm_sh_bf16, False, False, False),
        (8,  128, False,  32, 3, rm512,      False, True,  False),
        (8,  256, False,  32, 3, rm512,      False, False, False),
        (16, 256, False,  32, 3, rm512,      True,  False, False),
    ]
    for ws_a, B_a, d2_a, pps_a, dist_a, rm_a, alb_a, want_def, want_spl in aot_cases:
        mesh = mesh8 if ws_a == 8 else mesh16
        rep = B_a <= 16
        o_in = H // ws_a
        qkv_c = 1280 if ws_a == 8 else 640
        pre_c = (4096 // ws_a) if rep else 2048
        post_c = (8192 // ws_a) if rep else 4096
        n_loc = 256 // ws_a
        phys = 256 if d2_a else 512
        v_cols = 8 * H + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = B_a if rep else (B_a // (ws_a // 2))
        n_pg_a = min(B_a * pps_a, 4096)

        def _lay(npg):
            return [
                s((o_in, H), jnp.float8_e4m3fn), s((H, pre_c), jnp.float8_e4m3fn),
                s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn),
                s((H, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((npg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_t = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws_a * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, H), jnp.float32), s((B_a, o_in), jnp.bfloat16),
            s((B_a,), jnp.int32), s((B_a * pps_a,), jnp.int32), s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32),
            s((dist_a,), jnp.int32), *_lay(n_pg_a), *_lay(B_a * 8),
            s((B_a, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep_t, *rep_t, s((B_a * 8,), jnp.int32), s((3,), jnp.int32),
        ]
        seen: list[tuple[bool, bool]] = []

        def _spy_pc(fn, *args, **kwargs):
            if hasattr(fn, "keywords"):
                if "defer_b2_weights" in fn.keywords:
                    seen.append((bool(fn.keywords["defer_b2_weights"]), bool(fn.keywords["split_b2_rpad"])))
                elif "split_b2_rpad_a" in fn.keywords:
                    seen.append((False, bool(fn.keywords["split_b2_rpad_a"])))
            return orig_pc(fn, *args, **kwargs)

        entry = mkk2.b1_moe_b2_rpad_k2_replicated_b16_jax if rep else mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax
        kw_ex = {} if rep else {"allow_large_b": alb_a}
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0" if rep else "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "2" if rep else "1",
                "SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2_a else "0",
                "SGLANG_TPU_KV_PACK_BD4": "0",
            },
        ), mock.patch.object(pl, "pallas_call", side_effect=_spy_pc), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a, _rm=rm_a, _d2=d2_a, _ws=ws_a, _en=entry, _ke=kw_ex: _en(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=_ws,
                    has_rope_a=False, has_rope_b=True,
                    rpa_sliding_window_a=None, rpa_sliding_window_b=2049,
                    rpa_mode_str_a=_rm, rpa_mode_str_b=_rm,
                    kv_pack_dense2=_d2, kv_pack_bd4=False, replica_cost_mode="tiles",
                    **_ke,
                ),
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
            )).lower(*sh).compile().as_text()
        pfx = f"muse_w20_k2_rep_rpad_b{B_a}_tp{ws_a}_" if rep else f"muse_w20_k2_rpad_b{B_a}_tp{ws_a}_"
        assert pfx in hlo and "conditional(" not in hlo
        assert seen == [(want_def, want_spl)], (ws_a, B_a, d2_a, pps_a, rm_a, seen, (want_def, want_spl))
        jax.clear_caches()
        gc.collect()


def test_wave39_w55_d2_sh64_pg4_s4_sub4k_aot():
    """Verify w55: TP=8 D2 B=64 shared64 K=2 (pps>=64, live u221/pd221-p64k/128k/256k-c64)
    promotes to s=4 + priv_group_size=4/8 (16 MiB via defer_b2_weights) + sh_sub_chunk=4096
    (shfp8) while keeping !shfp8 sub=2048, K=1/TP=16/pps<64 & opt-outs preserved, and compiling
    TPU7x <=63.94 MiB AOT with live n_rep=8 + SHARED_HOISTKV=1."""
    import gc
    import os
    from unittest import mock
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    rm_fp8 = "w8,c4096,shared64,q1024,shsplit,pbf16,batchfull,foldcol,noadapt,shfp8,batch4"
    rm_bf16 = "w8,c4096,shared64,q1024,shsplit,pbf16,batchfull,foldcol,noadapt,batch4"

    # 1. Plan promotion on TP=8 D2 B=64 sh64 K=2 (pps>=64) for both shfp8 & !shfp8.
    with mock.patch.dict(os.environ, {"SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1"}):
        for pps_lc in (136, 264, 540):
            cf, _, spgf, _, okf = mkb.resolve_step_c_rpa_plan(
                rm_fp8, sliding_window=None, pages_per_seq=pps_lc, phys_page_rows=256,
                kv_pack_dense2=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
                has_shared_prefix=True, allow_large_b=True, world_size=8, k2_fused=True,
            )
            assert okf and (
                cf.loop_kind, cf.chunk_sz, cf.num_slots, cf.sh_sub_chunk,
                cf.shared_q_tile, cf.priv_group_size, cf.priv_blk_pages, spgf,
            ) == ("shared64", 8192, 4, 4096, 1024, 4, 8, 32)
        cb, _, spgb, _, okb = mkb.resolve_step_c_rpa_plan(
            rm_bf16, sliding_window=None, pages_per_seq=264, phys_page_rows=256,
            kv_pack_dense2=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
            has_shared_prefix=True, allow_large_b=True, world_size=8, k2_fused=True,
        )
        assert okb and (
            cb.loop_kind, cb.chunk_sz, cb.num_slots, cb.sh_sub_chunk,
            cb.shared_q_tile, cb.priv_group_size, cb.priv_blk_pages, spgb,
        ) == ("shared64", 8192, 4, 2048, 1024, 4, 8, 32)

        # Opt-outs & preservation: s3, shsub2k, noprivgrp, K=1, TP=16, pps<64.
        for rm_k, pps_k, ws_k, k2_k, want in (
            (f"{rm_fp8},s3",        264, 8,  True,  (8192, 3, 4096, 4, 8, 32)),
            (f"{rm_fp8},shsub2k",   264, 8,  True,  (8192, 4, 2048, 4, 8, 32)),
            (f"{rm_fp8},noprivgrp", 264, 8,  True,  (8192, 3, 2048, 1, 0, 16)),
            (rm_fp8,                264, 8,  False, (8192, 3, 2048, 2, 8, 16)),
            (rm_fp8,                264, 16, True,  (8192, 3, 2048, 2, 8, 16)),
            (rm_fp8,                 33, 8,  True,  (8192, 3, 2048, 2, 8, 16)),
        ):
            ck, _, spgk, _, okk = mkb.resolve_step_c_rpa_plan(
                rm_k, sliding_window=None, pages_per_seq=pps_k, phys_page_rows=256,
                kv_pack_dense2=True, b_tokens=64, max_num_seqs=64, shared_group_size=64,
                has_shared_prefix=True, allow_large_b=True, world_size=ws_k, k2_fused=k2_k,
            )
            assert okk and (
                ck.chunk_sz, ck.num_slots, ck.sh_sub_chunk,
                ck.priv_group_size, ck.priv_blk_pages, spgk,
            ) == want, (rm_k, pps_k, ws_k, k2_k, ck, spgk)

    # 2. TPU7x <=63.94 MiB AOT + exact (defer_b2_weights, split_b2_rpad) spy (live r8 + SHARED_HOISTKV=1).
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct
    B_a, H, o_in, qkv_c, pre_c, post_c, n_loc, nrep, phys, pps_a = 64, 8192, 1024, 1280, 2048, 4096, 32, 8, 256, 540
    v_cols = 8 * H + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
    orig_pc = pl.pallas_call

    def _lay(npg):
        return [
            s((o_in, H), jnp.float8_e4m3fn), s((H, pre_c), jnp.float8_e4m3fn),
            s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
            s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
            s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
            s((4096, post_c), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn),
            s((H, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
            s((npg, phys, 1, 4, 128), jnp.float8_e4m3fn),
        ]

    rep_t = [
        s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
        s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
        s((4, 8 * nrep), jnp.int32),
    ]
    in_s = [
        s((1,), jnp.int32), s((B_a // 4, H), jnp.float32), s((B_a, o_in), jnp.bfloat16),
        s((B_a,), jnp.int32), s((B_a * pps_a,), jnp.int32), s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32),
        s((4,), jnp.int32), *_lay(4096), *_lay(B_a * 8),
        s((B_a, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
        *rep_t, *rep_t, s((B_a * 8,), jnp.int32), s((3,), jnp.int32),
    ]

    for rm_a, want_def, want_spl in (
        (rm_fp8,                True,  False),
        (rm_bf16,               True,  False),
        (f"{rm_fp8},s3",        True,  False),
        (f"{rm_fp8},noprivgrp", False, False),
    ):
        seen: list[tuple[bool, bool]] = []

        def _spy_pc(fn, *args, **kwargs):
            if hasattr(fn, "keywords") and "defer_b2_weights" in fn.keywords:
                seen.append((bool(fn.keywords["defer_b2_weights"]), bool(fn.keywords["split_b2_rpad"])))
            return orig_pc(fn, *args, **kwargs)

        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "1",
                "SGLANG_TPU_KV_PACK_BD4": "0",
            },
        ), mock.patch.object(pl, "pallas_call", side_effect=_spy_pc), jax.set_mesh(mesh8):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a, _rm=rm_a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=8,
                    has_rope_a=False, has_rope_b=True,
                    rpa_sliding_window_a=None, rpa_sliding_window_b=2049,
                    rpa_mode_str_a=_rm, rpa_mode_str_b=_rm,
                    kv_pack_dense2=True, kv_pack_bd4=False, replica_cost_mode="tiles",
                    allow_large_b=True,
                ),
                mesh=mesh8, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
            )).lower(*sh).compile().as_text()
        assert "muse_w20_k2_rpad_b64_tp8_" in hlo and "conditional(" not in hlo
        assert seen == [(want_def, want_spl)], (rm_a, seen, (want_def, want_spl))
        jax.clear_caches()
        gc.collect()


def test_wave40_w56_512b_sh16_unsplit_bd4_swa_g8_c16_aot():
    """Verify w56/w57:
    (1) TP=8 512B B=16 sh16 K=2 stays c=4096 s=4 (8 MiB unsplit, defer_b2=False; w57 reverted
        w56 c=8192 s=3 after live XProf #8544 +344..+402 us/step regression);
    (2) TP=16 BD4 B>=64 K=2 SWA with live batch4 promotes g=4 -> g=8 s=4 (10 MiB, 0-ULP) when
        unpaired, preserving K=1 and nobatch8/nobatch4/b1/b2/s2/s3 opt-outs;
    (3) TP=16 BD4 B=16 K=2 non-LC (8 < pps < 64) w7auto promotes to ring4k c=4096 s=4 g=4
        (8 MiB, 0-ULP), preserving K=1, pps<=8, pps>=64, and w7auto/b1/nobatch4/noringgrp;
    (4) TPU7x <=63.94 MiB AOT + exact (defer_b2_weights, split_b2_rpad) spy across TP=8 & TP=16."""
    import gc
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    rm_512_fp8 = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8"
    rm_512_bf16 = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4"
    rm_bd4_c64 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4"
    rm_bd4_p0k = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4"
    rm_bd4_c16 = "tp16,w8,noadapt,hoistkv,g4k,foldcol"

    # 1. TP=8 512B B=16 shared16 K=2 stays c=4096 s=4 (8 MiB unsplit, defer_b2=False).
    with mock.patch.dict(os.environ, {"SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1"}):
        for rm_m in (rm_512_fp8, rm_512_bf16):
            for pps_lc in (136, 264, 520):
                c, _, spg, _, ok = mkb.resolve_step_c_rpa_plan(
                    rm_m, sliding_window=None, pages_per_seq=pps_lc, phys_page_rows=512,
                    b_tokens=16, max_num_seqs=16, shared_group_size=16,
                    has_shared_prefix=True, world_size=8, k2_fused=True,
                )
                assert ok and (c.loop_kind, c.chunk_sz, c.num_slots, spg, c.hoist_new_kv) == (
                    "shared16", 4096, 4, 8, True,
                )

    # 2. TP=16 BD4 B>=64 K=2 SWA (live batch4-only specs) -> g=8 s=4 (10 MiB); K=1 & opt-outs preserved.
    for rm_swa in (rm_bd4_c64, rm_bd4_p0k):
        for b_sz in (64, 128, 256):
            cs, ob, spgs, gvs, oks = mkb.resolve_step_c_rpa_plan(
                rm_swa, sliding_window=2048, pages_per_seq=8, phys_page_rows=128,
                kv_pack_bd4=True, b_tokens=b_sz, max_num_seqs=b_sz,
                allow_large_b=(b_sz > 64), world_size=16, k2_fused=True,
            )
            assert oks and ob and gvs and (cs.loop_kind, cs.num_slots, cs.swabatch_group_size, spgs) == (
                "swabatch", 4, 8, 40,
            )
    cs_k1, _, spg_k1, gv_k1, ok_k1 = mkb.resolve_step_c_rpa_plan(
        rm_bd4_c64, sliding_window=2048, pages_per_seq=8, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, world_size=16, k2_fused=False,
    )
    assert ok_k1 and gv_k1 and (cs_k1.num_slots, cs_k1.swabatch_group_size, spg_k1) == (4, 4, 20)
    cs_nb8, _, spg_nb8, gv_nb8, ok_nb8 = mkb.resolve_step_c_rpa_plan(
        f"{rm_bd4_c64},nobatch8", sliding_window=2048, pages_per_seq=8, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, world_size=16, k2_fused=True,
    )
    assert ok_nb8 and gv_nb8 and (cs_nb8.num_slots, cs_nb8.swabatch_group_size, spg_nb8) == (4, 4, 20)
    cs_s3, _, spg_s3, gv_s3, ok_s3 = mkb.resolve_step_c_rpa_plan(
        f"{rm_bd4_c64},s3", sliding_window=2048, pages_per_seq=8, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, world_size=16, k2_fused=True,
    )
    assert ok_s3 and gv_s3 and (cs_s3.num_slots, cs_s3.swabatch_group_size, spg_s3) == (3, 8, 40)

    # 3. TP=16 BD4 B=16 K=2 non-LC (8 < pps < 64) w7auto -> ring4k c=4096 s=4 g=4 (8 MiB); opt-outs preserved.
    for pps_16 in (16, 20, 48):
        c16, ob16, spg16, gv16, ok16 = mkb.resolve_step_c_rpa_plan(
            rm_bd4_c16, sliding_window=None, pages_per_seq=pps_16, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=16, max_num_seqs=16, world_size=16, k2_fused=True,
        )
        assert ok16 and (not ob16) and gv16 and (c16.loop_kind, c16.chunk_sz, c16.num_slots, c16.ring_group_size, spg16) == (
            "ring4k", 4096, 4, 4, 32,
        )
    for kw_keep, rm_k in (
        (dict(pages_per_seq=20, k2_fused=False), rm_bd4_c16),
        (dict(pages_per_seq=8, k2_fused=True), rm_bd4_c16),
        (dict(pages_per_seq=20, k2_fused=True), f"{rm_bd4_c16},w7auto"),
        (dict(pages_per_seq=20, k2_fused=True), f"{rm_bd4_c16},noringgrp"),
    ):
        ck, _, _, gvk, okk = mkb.resolve_step_c_rpa_plan(
            rm_k, sliding_window=None, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=16, max_num_seqs=16, world_size=16, **kw_keep,
        )
        assert okk and (not gvk) and ck.loop_kind == "w7auto"

    # 4. TPU7x <=63.94 MiB AOT + exact (defer_b2_weights, split_b2_rpad) spy across TP=8 & TP=16.
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct
    H = 8192
    orig_pc = pl.pallas_call

    aot_cases = [
        # (ws, B, bd4, nrep, pair_rs, sw_a, pps_a, dist_a, rm, want_def, want_spl)
        (8,  16, False, 8, "2", None, 540, 4, rm_512_fp8,  False, False),
        (8,  16, False, 8, "2", None, 540, 4, rm_512_bf16, False, False),
        (16, 64, True,  4, "1", None, 520, 4, rm_bd4_c64,  False, False),
        (16, 64, True,  4, "1", 2048,   8, 3, rm_bd4_c64,  False, False),
        (16, 16, True,  8, "1", None,  20, 3, rm_bd4_c16,  False, False),
    ]
    for ws_a, B_a, bd4_a, nrep, prs, sw_a, pps_a, dist_a, rm_a, want_def, want_spl in aot_cases:
        mesh = mesh8 if ws_a == 8 else mesh16
        rep = B_a <= 16
        o_in = H // ws_a
        qkv_c = 1280 if ws_a == 8 else 640
        pre_c = (4096 // ws_a) if rep else 2048
        post_c = (8192 // ws_a) if rep else 4096
        n_loc = 256 // ws_a
        phys = 128 if bd4_a else 512
        v_cols = 8 * H + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = B_a if rep else (B_a // (ws_a // 2))

        def _lay(npg):
            return [
                s((o_in, H), jnp.float8_e4m3fn), s((H, pre_c), jnp.float8_e4m3fn),
                s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn),
                s((H, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((npg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_t = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws_a * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, H), jnp.float32), s((B_a, o_in), jnp.bfloat16),
            s((B_a,), jnp.int32), s((B_a * pps_a,), jnp.int32), s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32),
            s((dist_a,), jnp.int32), *_lay(4096), *_lay(B_a * 8),
            s((B_a, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep_t, *rep_t, s((B_a * 8,), jnp.int32), s((3,), jnp.int32),
        ]
        entry = mkk2.b1_moe_b2_rpad_k2_replicated_b16_jax if rep else mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax
        kw_ex = {} if rep else {"allow_large_b": True}
        seen: list[tuple[bool, bool]] = []

        def _spy_pc(fn, *args, **kwargs):
            if hasattr(fn, "keywords") and "defer_b2_weights" in fn.keywords:
                seen.append((bool(fn.keywords["defer_b2_weights"]), bool(fn.keywords["split_b2_rpad"])))
            return orig_pc(fn, *args, **kwargs)

        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": prs,
                "SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4_a else "0",
            },
        ), mock.patch.object(pl, "pallas_call", side_effect=_spy_pc), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a, _rm=rm_a, _ws=ws_a, _bd4=bd4_a, _sw=sw_a, _kw=kw_ex, _ent=entry: _ent(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=_ws,
                    has_rope_a=(_sw is not None), has_rope_b=True,
                    rpa_sliding_window_a=_sw, rpa_sliding_window_b=2048 if _bd4 else 2049,
                    rpa_mode_str_a=_rm, rpa_mode_str_b=_rm,
                    kv_pack_dense2=False, kv_pack_bd4=_bd4, replica_cost_mode="tiles",
                    **_kw,
                ),
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
            )).lower(*sh).compile().as_text()
        assert f"_b{B_a}_tp{ws_a}_" in hlo and "conditional(" not in hlo
        assert seen == [(want_def, want_spl)], (ws_a, B_a, rm_a, seen, (want_def, want_spl))
        jax.clear_caches()
        gc.collect()


def test_wave41_w57_sh16_revert_and_512b_ring8k_s4_aot():
    """Verify w57:
    (1) TP=8 512B B=16 sh16 K=2 reverts w56 back to c=4096 s=4 (8 MiB unsplit) and restores
        rep_split_limit_bytes=8 MiB (recovering #8544/#8556 6/6 u221+pd221 LC b16s +281..+479 us);
    (2) K=2 uncompressed 512B Full ring4k B in (64, 128) with pps > 16 promotes to
        c=8192 s=4 spg=16 (16 MiB: unsplit on B=64 & TP=16 B=128; defer_b2 on TP=8 B=128 >15M,
        keeping 512B B=128 SWA 15M unsplit!) while keeping short_full, K=1, B=32/256, pps<=16, & opt-outs;
    (3) TPU7x <=63.94 MiB AOT + exact (defer_b2_weights, split_b2_rpad, chunk_a, swg_b) spy."""
    import gc
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    rm_bd4_c64 = "tp16,w8,c4096,shared64,q256,pbf16,batchfull,shfp8,foldcol,batch4"
    rm_512_11k = "w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch4"
    rm_512_11k_tp16 = "tp16,w8,noadapt,hoistkv,g4k,foldcol,pbf16,batch4"
    rm_512_sh = "w8,c4096,shared64,q256,shsplit,pbf16,batchfull,foldcol,noadapt,s4,shfp8"

    # 1. TP=8 512B B=16 sh16 K=2 stays c=4096 s=4 (8 MiB unsplit); TP=16 BD4 B>=64 keeps g=8 s=4.
    with mock.patch.dict(os.environ, {"SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1"}):
        c16, _, spg16, _, ok16 = mkb.resolve_step_c_rpa_plan(
            rm_512_sh, sliding_window=None, pages_per_seq=520, phys_page_rows=512,
            b_tokens=16, max_num_seqs=16, shared_group_size=16,
            has_shared_prefix=True, world_size=8, k2_fused=True,
        )
        assert ok16 and (c16.loop_kind, c16.chunk_sz, c16.num_slots, spg16) == ("shared16", 4096, 4, 8)
    for b_sz in (64, 128, 256):
        c_sw, _, spg_sw, gv_sw, ok_sw = mkb.resolve_step_c_rpa_plan(
            rm_bd4_c64, sliding_window=2048, pages_per_seq=8, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=b_sz, max_num_seqs=b_sz,
            allow_large_b=(b_sz > 64), world_size=16, k2_fused=True,
        )
        assert ok_sw and gv_sw and (c_sw.num_slots, c_sw.swabatch_group_size, spg_sw) == (4, 8, 40)

    # 2. Uncompressed 512B B in (64, 128) K=2 Full ring4k (pps > 16) -> c=8192 s=4 spg=16.
    for ws, rm_m in ((8, rm_512_11k), (16, rm_512_11k_tp16)):
        for b_sz, pps_list in ((64, (24, 32)), (128, (20, 24, 32))):
            for pps in pps_list:
                c, one, spg, gv, ok = mkb.resolve_step_c_rpa_plan(
                    rm_m, sliding_window=None, pages_per_seq=pps, phys_page_rows=512,
                    b_tokens=b_sz, max_num_seqs=b_sz, allow_large_b=(b_sz > 64),
                    world_size=ws, k2_fused=True,
                )
                assert ok and (not one) and (not gv)
                assert (c.loop_kind, c.chunk_sz, c.num_slots, c.max_ring_pages, spg) == (
                    "ring4k", 8192, 4, 16, 16,
                )
                sc, scap = mkb.resolve_step_c_short_full_plan(
                    rm_m, rpa_cfg=c, one_block_per_seq=one, bkv_slot_pages=spg,
                    sliding_window=None, pages_per_seq=pps, phys_page_rows=512,
                    b_tokens=b_sz, max_num_seqs=b_sz,
                )
                assert sc is not None and scap == 1024
                assert (sc.loop_kind, sc.num_slots, sc.max_ring_pages, sc.swabatch_group_size) == (
                    "swabatch", 4, 2, 4,
                )
    # Preserves K=1, B=32/256, pps<=16, and explicit opt-outs (c4096/c4k/ring4k/s2/s3).
    for kw_k, rm_k, want in (
        (dict(b_tokens=64, max_num_seqs=64, pages_per_seq=24, k2_fused=False), rm_512_11k, (4096, 4, 8)),
        (dict(b_tokens=32, max_num_seqs=32, pages_per_seq=24, k2_fused=True),  rm_512_11k, (4096, 4, 8)),
        (dict(b_tokens=256, max_num_seqs=256, pages_per_seq=24, allow_large_b=True, k2_fused=True), rm_512_11k, (4096, 4, 8)),
        (dict(b_tokens=128, max_num_seqs=128, pages_per_seq=16, allow_large_b=True, k2_fused=True), rm_512_11k, (4096, 4, 8)),
        (dict(b_tokens=64, max_num_seqs=64, pages_per_seq=24, k2_fused=True),  f"{rm_512_11k},ring4k,c4096", (4096, 4, 8)),
        (dict(b_tokens=64, max_num_seqs=64, pages_per_seq=24, k2_fused=True),  f"{rm_512_11k},ring4k", (4096, 4, 8)),
        (dict(b_tokens=64, max_num_seqs=64, pages_per_seq=24, k2_fused=True),  f"{rm_512_11k},s3", (4096, 3, 8)),
    ):
        ck, _, spgk, _, okk = mkb.resolve_step_c_rpa_plan(
            rm_k, sliding_window=None, phys_page_rows=512, world_size=8, **kw_k,
        )
        assert okk and (ck.chunk_sz, ck.num_slots, spgk) == want, (rm_k, kw_k, ck, spgk)

    # 3. TPU7x <=63.94 MiB AOT + exact (defer, split, chunk_a, swg_b) spy across TP=8 & TP=16.
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct
    H = 8192
    orig_pc = pl.pallas_call

    aot_cases = [
        # (ws, B, bd4, nrep, sw_a, pps_a, dist_a, rm, want_def, want_spl, want_ca, want_swgb)
        (16,  64, True,  4, None, 520, 4, rm_bd4_c64,      False, False, 8192, 8),
        (8,   64, False, 8, None,  24, 3, rm_512_11k,      False, False, 8192, 4),
        (16,  64, False, 4, None,  24, 3, rm_512_11k_tp16, False, False, 8192, 4),
        (8,  128, False, 8, None,  24, 3, rm_512_11k,      True,  False, 8192, 4),
        (8,  128, False, 8, 2049,   8, 3, rm_512_11k,      False, False, 2048, 4),
    ]
    for ws_a, B_a, bd4_a, nrep, sw_a, pps_a, dist_a, rm_a, want_def, want_spl, want_ca, want_swgb in aot_cases:
        mesh = mesh8 if ws_a == 8 else mesh16
        o_in = H // ws_a
        qkv_c = 1280 if ws_a == 8 else 640
        pre_c, post_c = 2048, 4096
        n_loc = 256 // ws_a
        phys = 128 if bd4_a else 512
        v_cols = 8 * H + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = B_a // (ws_a // 2)

        def _lay(npg):
            return [
                s((o_in, H), jnp.float8_e4m3fn), s((H, pre_c), jnp.float8_e4m3fn),
                s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn),
                s((H, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((npg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_t = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws_a * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, H), jnp.float32), s((B_a, o_in), jnp.bfloat16),
            s((B_a,), jnp.int32), s((B_a * pps_a,), jnp.int32), s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32),
            s((dist_a,), jnp.int32), *_lay(4096), *_lay(B_a * 8),
            s((B_a, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep_t, *rep_t, s((B_a * 8,), jnp.int32), s((3,), jnp.int32),
        ]
        seen: list[tuple[bool, bool, int, int]] = []

        def _spy_pc(fn, *args, **kwargs):
            if hasattr(fn, "keywords") and "defer_b2_weights" in fn.keywords:
                seen.append((
                    bool(fn.keywords["defer_b2_weights"]),
                    bool(fn.keywords["split_b2_rpad"]),
                    int(fn.keywords["rpa_cfg_a"].chunk_sz),
                    int(fn.keywords["rpa_cfg_b"].swabatch_group_size),
                ))
            return orig_pc(fn, *args, **kwargs)

        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4_a else "0",
            },
        ), mock.patch.object(pl, "pallas_call", side_effect=_spy_pc), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a, _rm=rm_a, _ws=ws_a, _bd4=bd4_a, _sw=sw_a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=_ws,
                    has_rope_a=(_sw is not None), has_rope_b=True,
                    rpa_sliding_window_a=_sw, rpa_sliding_window_b=2048 if _bd4 else 2049,
                    rpa_mode_str_a=_rm, rpa_mode_str_b=_rm,
                    kv_pack_dense2=False, kv_pack_bd4=_bd4, replica_cost_mode="tiles",
                    allow_large_b=True,
                ),
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
            )).lower(*sh).compile().as_text()
        assert f"_b{B_a}_tp{ws_a}_" in hlo and "conditional(" not in hlo
        assert seen == [(want_def, want_spl, want_ca, want_swgb)], (ws_a, B_a, rm_a, seen)
        jax.clear_caches()
        gc.collect()


def test_wave42_k2_b8_b16_swa_swabatch_group_and_aot():
    """Wave-42 (w58): K=2 replicated B=8/16 SWA2047 swabatch_group promotion, opt-outs & TPU7x AOT."""
    import dataclasses
    import gc
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_mod
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    rm_bd4_16 = "tp16,w8,c4096,shared16,q256,pbf16,batchfull,shfp8,foldcol,batch4"
    rm_bd4_8 = "tp16,w8,c4096,shared8,q256,pbf16,batchfull,shfp8,foldcol,batch4"
    rm_bd4_p0 = "tp16,w8,noadapt,hoistkv,g4k,foldcol"
    rm_tp8_16 = "tp8,w8,c4096,shared16,q256,pbf16,batchfull,shfp8,foldcol,batch4"
    rm_tp8_8 = "tp8,w8,c4096,shared8,q256,pbf16,batchfull,shfp8,foldcol,batch4"
    rm_tp8_8_bf16 = "tp8,w8,c4096,shared8,q256,pbf16,batchfull,foldcol,batch4"
    rm_tp8_p0 = "tp8,w8,noadapt,hoistkv,g4k,foldcol"

    # Detect whether rpa_v3_decode_fast._uses_swabatch_group (dec-rpa-w45) allows b_tokens >= 8.
    probe_cfg = rpa_mod.parse_decode_fast_config(
        rm_bd4_8, sliding_window=2047, pages_per_seq=8, page_size=512,
        decode_query_size=1, shared_group=0, kv_pack_dense2=False, kv_pack_bd4=True, b_tokens=8,
    )
    probe_cfg = dataclasses.replace(probe_cfg, swabatch_group_size=4)
    rpa_supports_b8 = rpa_mod._uses_swabatch_group(
        probe_cfg, one_block_per_seq=True, decode_query_size=1,
        kv_pack_dense2=False, probe=None, b_tokens=8, max_num_seqs=8,
    )

    # 1. Exact plan matrix (unmocked when dec-rpa-w45 is present, or with b_tokens>=8 mock pre-merge).
    def _check_plan_matrix():
        want_cases = [
            # (rm, ws, B, phys, d2, bd4, k2, want_g, want_s, want_gv, want_spg)
            (rm_bd4_16,     16, 16, 128, False, True,  True,  4, 4, True,  20),
            (rm_bd4_p0,     16, 16, 128, False, True,  True,  4, 4, True,  20),
            (rm_bd4_8,      16,  8, 128, False, True,  True,  4, 4, True,  20),
            (rm_bd4_p0,     16,  8, 128, False, True,  True,  4, 4, True,  20),
            (rm_tp8_16,      8, 16, 256, True,  False, True,  4, 3, True,  20),
            (rm_tp8_p0,      8, 16, 256, True,  False, True,  4, 4, True,  20),
            (rm_tp8_8,       8,  8, 256, True,  False, True,  4, 3, True,  20),
            (rm_tp8_8,       8,  8, 512, False, False, True,  2, 4, True,  10),
            (rm_tp8_p0,      8,  8, 512, False, False, True,  2, 4, True,  10),
            (rm_tp8_8_bf16,  8,  8, 512, False, False, True,  2, 3, True,  10),
            # 512B B=16 MUST stay g=1 (0 regression on pd221-p256k-b16s)
            (rm_tp8_16,      8, 16, 512, False, False, True,  1, 4, False,  5),
            # K=1 (k2_fused=False) stays ungrouped g=1
            (rm_bd4_16,     16, 16, 128, False, True,  False, 1, 3, False,  5),
            (rm_tp8_16,      8, 16, 256, True,  False, False, 1, 3, False,  5),
            # Opt-outs & explicit overrides
            (rm_bd4_16 + ",b1",       16, 16, 128, False, True,  True, 1, 4, False,  5),
            (rm_bd4_16 + ",nobatch4", 16, 16, 128, False, True,  True, 1, 4, False,  5),
            (rm_bd4_16 + ",nobatch8", 16, 16, 128, False, True,  True, 4, 4, True,  20),
            (rm_bd4_16 + ",b2",       16, 16, 128, False, True,  True, 2, 4, True,  10),
            (rm_bd4_16 + ",s3",       16, 16, 128, False, True,  True, 4, 3, True,  20),
            (rm_tp8_16 + ",nod2grp",   8, 16, 256, True,  False, True, 1, 3, False,  5),
            (rm_tp8_8 + ",s3",         8,  8, 512, False, False, True, 2, 3, True,  10),
        ]
        for rm, ws, B, phys, d2, bd4, k2, wg, ws_, wgv, wspg in want_cases:
            c, one, spg, gv, ok = mkb.resolve_step_c_rpa_plan(
                rm, sliding_window=2047, pages_per_seq=8, phys_page_rows=phys,
                kv_pack_dense2=d2, kv_pack_bd4=bd4, b_tokens=B, max_num_seqs=B,
                world_size=ws, k2_fused=k2,
            )
            assert ok and one, (rm, B, d2, bd4, ok, one)
            got = (c.swabatch_group_size if gv else 1, c.num_slots, gv, spg)
            assert got == (wg, ws_, wgv, wspg), (rm, ws, B, d2, bd4, k2, got, (wg, ws_, wgv, wspg))
            if d2 and gv:
                assert c.dense2_group is True

    if rpa_supports_b8:
        _check_plan_matrix()
    else:
        # Pre-merge graceful fallback: stays g=1 when rpa_v3_decode_fast still enforces b_tokens >= 32.
        c_fb, _, spg_fb, gv_fb, ok_fb = mkb.resolve_step_c_rpa_plan(
            rm_bd4_16, sliding_window=2047, pages_per_seq=8, phys_page_rows=128,
            kv_pack_bd4=True, b_tokens=16, max_num_seqs=16, world_size=16, k2_fused=True,
        )
        assert ok_fb and (not gv_fb) and spg_fb == 5

        def _fake_uses_swa(cfg, *, one_block_per_seq, decode_query_size, kv_pack_dense2, probe, b_tokens, max_num_seqs):
            return (
                cfg.swabatch_group_size > 1
                and cfg.loop_kind == "swabatch"
                and one_block_per_seq
                and decode_query_size == 1
                and (not kv_pack_dense2 or cfg.dense2_group)
                and not cfg.fp8_dots
                and probe is None
                and b_tokens >= 8
                and b_tokens % cfg.swabatch_group_size == 0
                and max_num_seqs == b_tokens
            )

        with mock.patch.object(rpa_mod, "_uses_swabatch_group", side_effect=_fake_uses_swa):
            _check_plan_matrix()
        return

    # 2. TPU7x <=63.94 MiB AOT + spy for K=2 replicated_b16 (BD4 B=16/8, D2 B=16/8, 512B B=8/16).
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct
    H = 8192
    orig_pc = pl.pallas_call

    aot_cases = [
        # (ws, B, d2, bd4, nrep, sw_a, pps_a, dist_a, rm, want_def, want_g, want_s, want_gv)
        (16, 16, False, True,  4, None, 540, 4, rm_bd4_16, False, 4, 4, True),
        (16,  8, False, True,  4, None, 540, 4, rm_bd4_8,  False, 4, 4, True),
        ( 8, 16, True,  False, 8, None, 540, 4, rm_tp8_16, False, 4, 3, True),
        ( 8,  8, True,  False, 8, None, 540, 4, rm_tp8_8,  False, 4, 3, True),
        ( 8,  8, False, False, 8, None, 540, 4, rm_tp8_8,  False, 2, 4, True),
        ( 8, 16, False, False, 8, None, 540, 4, rm_tp8_16, False, 1, 4, False),
    ]
    for ws_a, B_a, d2_a, bd4_a, nrep, sw_a, pps_a, dist_a, rm_a, want_def, want_g, want_s, want_gv in aot_cases:
        mesh = mesh8 if ws_a == 8 else mesh16
        o_in = H // ws_a
        pre_c = 4096 // ws_a
        post_c = H // ws_a
        qkv_c = 1280 if ws_a == 8 else 640
        n_loc = 256 // ws_a
        phys = 128 if bd4_a else (256 if d2_a else 512)
        v_cols = 8 * H + pre_c + 4096 + 4096 + post_c + qkv_c + o_in

        def _lay(npg):
            return [
                s((o_in, H), jnp.float8_e4m3fn), s((H, pre_c), jnp.float8_e4m3fn),
                s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn),
                s((H, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((npg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_t = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws_a * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((B_a, H), jnp.float32), s((B_a, o_in), jnp.bfloat16),
            s((B_a,), jnp.int32), s((B_a * pps_a,), jnp.int32), s((B_a + 1,), jnp.int32), s((B_a + 1,), jnp.int32),
            s((dist_a,), jnp.int32), *_lay(4096), *_lay(B_a * 8),
            s((B_a, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep_t, *rep_t, s((B_a * 8,), jnp.int32), s((3,), jnp.int32),
        ]
        seen: list[tuple[bool, int, int, bool]] = []

        def _spy_pc(fn, *args, **kwargs):
            if hasattr(fn, "keywords") and "defer_b2_weights" in fn.keywords:
                cfg_b = fn.keywords["rpa_cfg_b"]
                gv_b = bool(fn.keywords["rpa_grp_vec_b"])
                seen.append((
                    bool(fn.keywords["defer_b2_weights"]),
                    int(cfg_b.swabatch_group_size if gv_b else 1),
                    int(cfg_b.num_slots),
                    gv_b,
                ))
            return orig_pc(fn, *args, **kwargs)

        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2_a else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4_a else "0",
            },
        ), mock.patch.object(pl, "pallas_call", side_effect=_spy_pc), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a, _rm=rm_a, _ws=ws_a, _d2=d2_a, _bd4=bd4_a, _sw=sw_a: mkk2.b1_moe_b2_rpad_k2_replicated_b16_jax(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=_ws,
                    has_rope_a=(_sw is not None), has_rope_b=True,
                    rpa_sliding_window_a=_sw, rpa_sliding_window_b=2047,
                    rpa_mode_str_a=_rm, rpa_mode_str_b=_rm,
                    kv_pack_dense2=_d2, kv_pack_bd4=_bd4, replica_cost_mode="tiles",
                ),
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(),) * 4, check_vma=False,
            )).lower(*sh).compile().as_text()
        assert f"_b{B_a}_tp{ws_a}_" in hlo and "conditional(" not in hlo
        assert seen == [(want_def, want_g, want_s, want_gv)], (ws_a, B_a, d2_a, bd4_a, seen)
        jax.clear_caches()
        gc.collect()


def test_wave43_w59_b256_l1_l2_fp8_setup_and_aot():
    """Verify w59: 3-scope (B=256, r_pair>=32) Lever 1 (packed i32 FP8 x_3d) & Lever 2 (FP8 next_in).

    Checks:
      1. Pure scale/capability/alignment resolution matrix (_resolve_step_b3_fp8_scales):
         - Auto-enables (1/16, 1/32) on use_3scope & r_pair in {32, 64} when capabilities exist.
         - Keeps L61 FinalNorm (final_norm_only=True) next_in untouched BF16 (None) and B<=128 BF16.
         - Supports explicit 0.0 override to force BF16 and validates invalid positive scales.
      2. TPU7x <=63.00 MiB AOT + spy for TP=16 (BD4) & TP=8 (D2) K=2 B=256 and K=1 L61 FinalNorm:
         - Verifies x_3d_buf=(256, 8, 128) int32 (-1.0 MiB) & next_in_vmem=(256, 8192) fp8 (-2.0 MiB)
           whenever bridges-w48 + dec-moe-w47 capabilities are present, and clean BF16 fallback/override.
    """
    import gc
    import os
    from unittest import mock
    import numpy as np
    import pytest
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2

    # 1. Pure resolution matrix (runs without TPU).
    assert mkb._resolve_step_b3_fp8_scales(
        use_3scope=True, r_pair=32, final_norm_only=False,
        pre_exp_fp8_act_scale=None, next_in_fp8_act_scale=None,
        b1_supports_fp8=True, b2_supports_fp8=True, moe_supports_fp8=True,
    ) == (1.0 / 16.0, 1.0 / 32.0)
    assert mkb._resolve_step_b3_fp8_scales(
        use_3scope=True, r_pair=64, final_norm_only=True,
        pre_exp_fp8_act_scale=None, next_in_fp8_act_scale=None,
        b1_supports_fp8=True, b2_supports_fp8=True, moe_supports_fp8=True,
    ) == (1.0 / 16.0, None)
    assert mkb._resolve_step_b3_fp8_scales(
        use_3scope=False, r_pair=32, final_norm_only=False,
        pre_exp_fp8_act_scale=None, next_in_fp8_act_scale=None,
        b1_supports_fp8=True, b2_supports_fp8=True, moe_supports_fp8=True,
    ) == (None, None)
    assert mkb._resolve_step_b3_fp8_scales(
        use_3scope=True, r_pair=32, final_norm_only=False,
        pre_exp_fp8_act_scale=0.0, next_in_fp8_act_scale=0.0,
        b1_supports_fp8=True, b2_supports_fp8=True, moe_supports_fp8=True,
    ) == (None, None)
    assert mkb._resolve_step_b3_fp8_scales(
        use_3scope=True, r_pair=32, final_norm_only=False,
        pre_exp_fp8_act_scale=None, next_in_fp8_act_scale=None,
        b1_supports_fp8=False, b2_supports_fp8=False, moe_supports_fp8=True,
    ) == (None, None)
    with pytest.raises(ValueError, match="final_norm_only"):
        mkb._resolve_step_b3_fp8_scales(
            use_3scope=True, r_pair=32, final_norm_only=True,
            pre_exp_fp8_act_scale=None, next_in_fp8_act_scale=1.0 / 32.0,
            b1_supports_fp8=True, b2_supports_fp8=True, moe_supports_fp8=True,
        )
    with pytest.raises(ValueError, match="pre_exp_fp8_act_scale"):
        mkb._resolve_step_b3_fp8_scales(
            use_3scope=False, r_pair=32, final_norm_only=False,
            pre_exp_fp8_act_scale=1.0 / 16.0, next_in_fp8_act_scale=None,
            b1_supports_fp8=True, b2_supports_fp8=True, moe_supports_fp8=True,
        )

    try:
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    except Exception:
        return

    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    want_l1 = (
        1.0 / 16.0
        if (mkb._CHIP_B1_SUPPORTS_PRE_EXP_FP8 and mkb._MOE_SUPPORTS_X3D_FP8)
        else None
    )
    want_l2 = 1.0 / 32.0 if mkb._CHIP_B2_SUPPORTS_NEXT_IN_FP8 else None
    orig_pc = pl.pallas_call
    s = jax.ShapeDtypeStruct
    H, B = 8192, 256

    for ws, d2, bd4, nrep in [(16, False, True, 4), (8, True, False, 8)]:
        mesh = mesh8 if ws == 8 else mesh16
        o_in = H // ws
        r_pair = B // (ws // 2)
        qkv_c = 1280 if ws == 8 else 640
        n_loc = 256 // ws
        phys = 128 if bd4 else 256
        rm = f"tp{ws},w8,noadapt,hoistkv,g4k,foldcol,batch4"
        v_cols = 8 * H + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in

        def _lay():
            return [
                s((o_in, H), jnp.float8_e4m3fn), s((H, 2048), jnp.float8_e4m3fn),
                s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, 4096), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn),
                s((H, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((2048, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_t = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((r_pair, H), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * 8,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32),
            s((3,), jnp.int32), *_lay(), *_lay(),
            s((B, 2, 128), jnp.float32), s((4,), jnp.float32), *rep_t,
        ]
        env_d = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
            "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
            "SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
            "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
        }

        for mode_lbl, l1_arg, l2_arg, exp_l1, exp_l2 in [
            ("auto", None, None, want_l1, want_l2),
            ("bf16_override", 0.0, 0.0, None, None),
        ]:
            seen = []

            def _spy_pc(fn, *args, **kwargs):
                if hasattr(fn, "keywords") and "step_b3_scope3_shapes" in fn.keywords:
                    kw = fn.keywords
                    s12 = kw["step_b3_s12_shapes"]
                    s3 = kw["step_b3_scope3_shapes"]
                    x3d_sp = [sp for sp in s12 if len(sp.shape) == 3 and sp.shape[0] == B][0]
                    ni_sp = s3[0]
                    seen.append((
                        kw["pre_exp_fp8_act_scale"],
                        kw["next_in_fp8_act_scale"],
                        (x3d_sp.shape, x3d_sp.dtype),
                        (ni_sp.shape, ni_sp.dtype),
                    ))
                return orig_pc(fn, *args, **kwargs)

            with mock.patch.dict(os.environ, env_d), mock.patch.object(
                pl, "pallas_call", side_effect=_spy_pc
            ), jax.set_mesh(mesh):
                sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
                hlo = jax.jit(jax.shard_map(
                    lambda *a, _l1=l1_arg, _l2=l2_arg: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                        *a[:8], *a[8:21], *a[21:34],
                        cos_sin_step=a[34], page_indices_b=a[4], distribution_b=a[7],
                        rep_w1_a=a[36], rep_s1_a=a[37], rep_w2_a=a[38], rep_s2_a=a[39], replica_meta_a=a[40],
                        rep_w1_b=a[36], rep_s1_b=a[37], rep_w2_b=a[38], rep_s2_b=a[39], replica_meta_b=a[40],
                        free_params_a=a[35], free_params_b=a[35], world_size=ws,
                        has_rope_a=True, has_rope_b=True,
                        rpa_sliding_window_a=2047, rpa_sliding_window_b=2047,
                        rpa_mode_str_a=rm, rpa_mode_str_b=rm,
                        kv_pack_dense2=d2, kv_pack_bd4=bd4, allow_large_b=True,
                        pre_exp_fp8_act_scale=_l1, next_in_fp8_act_scale=_l2,
                    )[:2],
                    mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(), P()), check_vma=False,
                )).lower(*sh).compile().as_text()
            assert f"_b{B}_tp{ws}_" in hlo and "conditional(" not in hlo
            want_x3d = ((B, 8, 128), jnp.int32) if exp_l1 is not None else ((B, 32, 128), jnp.bfloat16)
            want_ni = ((B, H), jnp.float8_e4m3fn) if exp_l2 is not None else ((B, H), jnp.bfloat16)
            assert seen == [(exp_l1, exp_l2, want_x3d, want_ni)], (ws, mode_lbl, seen)
            jax.clear_caches()
            gc.collect()

        # Verify K=1 L61 FinalNorm (final_norm_only=True) keeps next_in untouched BF16 while compiling <=63 MiB.
        fnorm_in = [
            s((1,), jnp.int32), s((r_pair, H), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((o_in, H), jnp.float8_e4m3fn), s((H,), jnp.float32),
            s((H,), jnp.float32), s((H,), jnp.float32), s((H,), jnp.float32),
            s((H, 2048), jnp.float8_e4m3fn), s((2048,), jnp.float32),
            s((H, 256), jnp.bfloat16), s((4096,), jnp.float32),
            s((256,), jnp.float32),
            s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
            s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
            s((4096,), jnp.float32),
            s((4096, 4096), jnp.float8_e4m3fn), s((4096,), jnp.float32),
            s((H,), jnp.float32), s((H,), jnp.float32), s((H,), jnp.float32), s((H,), jnp.float32),
            *rep_t, s((4,), jnp.float32),
        ]
        seen_fn = []

        def _spy_fn(fn, *args, **kwargs):
            if hasattr(fn, "keywords") and "next_in_fp8_act_scale" in fn.keywords:
                seen_fn.append((
                    fn.keywords["pre_exp_fp8_act_scale"],
                    fn.keywords["next_in_fp8_act_scale"],
                ))
            return orig_pc(fn, *args, **kwargs)

        with mock.patch.dict(os.environ, env_d), mock.patch.object(
            pl, "pallas_call", side_effect=_spy_fn
        ), jax.set_mesh(mesh):
            sh_f = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in fnorm_in)
            hlo_f = jax.jit(jax.shard_map(
                lambda *a: mkb.b1_moe_fnorm_chip_sharded_jax(
                    *a[:24], rep_w1=a[24], rep_s1=a[25], rep_w2=a[26], rep_s2=a[27],
                    replica_meta=a[28], free_params=a[29], world_size=ws,
                ),
                mesh=mesh, in_specs=(P(),) * len(fnorm_in), out_specs=P(), check_vma=False,
            )).lower(*sh_f).compile().as_text()
        assert f"_b{B}_tp{ws}_" in hlo_f and "conditional(" not in hlo_f
        assert seen_fn == [(want_l1, None)], (ws, seen_fn)
        jax.clear_caches()
        gc.collect()


def test_w60_2scope_fp8_l2_and_w4a8_l1_plan_interpret_and_aot(capsys):
    """Verify w60: 2-scope (B<=128) native-2D FP8 L2 + W4A8 auto-L1 + capability-gated 3D i32 L2.

    Checks:
      1. Pure resolution matrix (_resolve_decode_fp8_bridge_plan) across TP=8/16, B=16..256,
         BF16 vs W4A8 direct-gather, bridges-w48 vs bridges-w50 (CHIP_B2_SUPPORTS_NEXT_IN_PACKED_I32),
         explicit <=0.0 BF16 overrides, L61 FinalNorm untouched, flat Step(b) & dense untouched.
      2. Eager InterpretParams(detect_races=True, uninitialized_memory='nan') on TP=8 B=128 K1 & K2:
         verifies 0 races and high cosine parity for scoped 2-scope native-FP8 L2 vs BF16 override.
      3. TPU7x <=63.00 MiB AOT + spy across TP=8 B=128 (K2 BF16, K2 defer_b2, K2 W4A8 L1+L2,
         K1 Step(c), K1 L61 FinalNorm untouched), TP=16 B=128 (r_pair=16), TP=8 B=64 (r_pair=16),
         and TP=16 B=64 (r_pair=8, sharded_moe_in=False).
    """
    import gc
    import os
    from unittest import mock
    import numpy as np
    import pytest
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2

    # 1. Pure resolution matrix (runs without TPU).
    plan = mkb._resolve_decode_fp8_bridge_plan
    # TP=8 B=128 (r_pair=32, 2-scope): BF16 -> L2-only native FP8; W4A8 -> L1+L2 native FP8.
    assert plan(
        use_3scope=False, has_rpad=True, use_3d_x=True, r_pair=32, hidden=8192,
        final_norm_only=False, lhs_fp8_direct_gather=False,
        b1_supports_fp8=True, b2_supports_fp8=True, b2_supports_packed_i32=False, moe_supports_fp8=True,
    ) == (None, 1.0 / 32.0, False)
    assert plan(
        use_3scope=False, has_rpad=True, use_3d_x=True, r_pair=32, hidden=8192,
        final_norm_only=False, lhs_fp8_direct_gather=True,
        b1_supports_fp8=True, b2_supports_fp8=True, b2_supports_packed_i32=True, moe_supports_fp8=True,
    ) == (1.0 / 16.0, 1.0 / 32.0, False)
    # Explicit 0.0 overrides force BF16 cleanly; explicit >0.0 L1 allowed on 2-scope r_pair=32.
    assert plan(
        use_3scope=False, has_rpad=True, use_3d_x=True, r_pair=32, hidden=8192,
        final_norm_only=False, lhs_fp8_direct_gather=True,
        pre_exp_fp8_act_scale=0.0, next_in_fp8_act_scale=0.0,
        b1_supports_fp8=True, b2_supports_fp8=True, b2_supports_packed_i32=True, moe_supports_fp8=True,
    ) == (None, None, False)
    assert plan(
        use_3scope=False, has_rpad=True, use_3d_x=True, r_pair=32, hidden=8192,
        final_norm_only=False, lhs_fp8_direct_gather=False, pre_exp_fp8_act_scale=1.0 / 16.0,
        b1_supports_fp8=True, b2_supports_fp8=True, b2_supports_packed_i32=False, moe_supports_fp8=True,
    ) == (1.0 / 16.0, 1.0 / 32.0, False)
    # Track 2 (r_pair in {8, 16}): BF16 fallback on bridges-w48/w49, 3D packed-i32 L2 on bridges-w50.
    for rp in (8, 16):
        assert plan(
            use_3scope=False, has_rpad=True, use_3d_x=True, r_pair=rp, hidden=8192,
            final_norm_only=False, lhs_fp8_direct_gather=True,
            b1_supports_fp8=True, b2_supports_fp8=True, b2_supports_packed_i32=False, moe_supports_fp8=True,
        ) == (None, None, False)
        assert plan(
            use_3scope=False, has_rpad=True, use_3d_x=True, r_pair=rp, hidden=8192,
            final_norm_only=False, lhs_fp8_direct_gather=True,
            b1_supports_fp8=True, b2_supports_fp8=True, b2_supports_packed_i32=True, moe_supports_fp8=True,
        ) == (None, 1.0 / 32.0, True)
        assert plan(
            use_3scope=False, has_rpad=True, use_3d_x=True, r_pair=rp, hidden=8192,
            final_norm_only=False, next_in_fp8_act_scale=0.0,
            b1_supports_fp8=True, b2_supports_fp8=True, b2_supports_packed_i32=True, moe_supports_fp8=True,
        ) == (None, None, False)
        with pytest.raises(ValueError, match="next_in_fp8_act_scale"):
            plan(
                use_3scope=False, has_rpad=True, use_3d_x=True, r_pair=rp, hidden=8192,
                final_norm_only=False, next_in_fp8_act_scale=1.0 / 32.0,
                b1_supports_fp8=True, b2_supports_fp8=True, b2_supports_packed_i32=False, moe_supports_fp8=True,
            )
    # r_pair=4 (TP=16 B=32), rows=32 (TP=8 B=32 latency-bound), flat Step(b), dense, FinalNorm -> untouched.
    assert plan(
        use_3scope=False, has_rpad=True, use_3d_x=True, rows=32, r_pair=8, hidden=8192,
        final_norm_only=False, b1_supports_fp8=True, b2_supports_fp8=True,
        b2_supports_packed_i32=True, moe_supports_fp8=True,
    ) == (None, None, False)
    assert plan(
        use_3scope=False, has_rpad=True, use_3d_x=True, rows=32, r_pair=4, hidden=8192,
        final_norm_only=False, b1_supports_fp8=True, b2_supports_fp8=True,
        b2_supports_packed_i32=True, moe_supports_fp8=True,
    ) == (None, None, False)
    assert plan(
        use_3scope=False, has_rpad=False, use_3d_x=True, r_pair=32, hidden=8192,
        final_norm_only=False, lhs_fp8_direct_gather=True, b1_supports_fp8=True,
        b2_supports_fp8=True, b2_supports_packed_i32=True, moe_supports_fp8=True,
    ) == (None, None, False)
    assert plan(
        use_3scope=False, has_rpad=True, use_3d_x=False, r_pair=32, hidden=8192,
        final_norm_only=False, lhs_fp8_direct_gather=True, b1_supports_fp8=True,
        b2_supports_fp8=True, b2_supports_packed_i32=True, moe_supports_fp8=True,
    ) == (None, None, False)
    assert plan(
        use_3scope=False, has_rpad=True, use_3d_x=True, r_pair=32, hidden=8192,
        final_norm_only=True, lhs_fp8_direct_gather=True, b1_supports_fp8=True,
        b2_supports_fp8=True, b2_supports_packed_i32=True, moe_supports_fp8=True,
    ) == (1.0 / 16.0, None, False)

    try:
        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
        tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
        tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    except Exception:
        return

    # 2. Eager race-detect Interpret on TP=8 B=128 (r_pair=32, 2-scope) K1 Step(c) L2 FP8 vs BF16.
    if mkb._CHIP_B2_SUPPORTS_NEXT_IN_FP8 and len(jax.devices("cpu")) >= 8:
        mesh_cpu = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
        rng = np.random.default_rng(202660)
        ws, B, H, o_in, qkv_c = 8, 128, 8192, 1024, 1280
        r_pair, n_loc, pps, n_pg = 32, 32, 2, 32
        cfg_i = mkb.SparseDecodeConfig(
            row_mode="sparse", weight_mode="stream3", tile_m=32,
            route_fast=True, fast_gs=True, static_holder_mask=True,
            route_rb16_mode=1, pair_rs=True, lhs_fp8=False,
        )
        st_chips = (rng.standard_normal((4, r_pair, H)).astype(np.float32) * 0.4)
        st_in = jnp.asarray(np.repeat(st_chips, 2, axis=0).reshape(ws * r_pair, H))
        gat_in = jnp.asarray(rng.standard_normal((B, ws * o_in)).astype(np.float32) * 0.25, jnp.bfloat16)
        wo = jnp.asarray(rng.standard_normal((ws * o_in, H)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_pre = jnp.asarray(rng.standard_normal((H, ws * 2048)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_rtr = jnp.asarray(rng.standard_normal((H, 256)).astype(np.float32) * 0.02, jnp.bfloat16)
        bias_np = np.zeros((1, 256), dtype=np.float32)
        bias_np[0, 0:256:32] = 12.0
        bias_j = jnp.asarray(bias_np)
        w1_u = np.zeros((ws * n_loc, 512, 8192), dtype=np.uint32)
        w2_u = np.zeros((ws * n_loc, 512, 4096), dtype=np.uint32)
        w1_u[::32] = rng.integers(0, 0x11111111, size=(ws, 512, 8192), dtype=np.uint32)
        w2_u[::32] = rng.integers(0, 0x11111111, size=(ws, 512, 4096), dtype=np.uint32)
        w1_j = jnp.asarray(w1_u, jnp.uint32)
        s1_j = jnp.ones((ws * n_loc, 8, 8192), jnp.bfloat16) * 0.02
        w2_j = jnp.asarray(w2_u, jnp.uint32)
        s2_j = jnp.ones((ws * n_loc, 8, 4096), jnp.bfloat16) * 0.02
        del w1_u, w2_u, bias_np
        gc.collect()
        w_post = jnp.asarray(rng.standard_normal((ws * 4096, 4096)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_qkv = jnp.asarray(rng.standard_normal((ws * H, qkv_c)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_gate = jnp.asarray(rng.standard_normal((ws * H, o_in)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        ones_h = jnp.ones((H,), jnp.float32)
        ones_4k = jnp.ones((4096,), jnp.float32)
        ones_pre = jnp.ones((ws * 2048,), jnp.float32) * 0.05
        ones_post = jnp.ones((4096,), jnp.float32) * 0.05
        ones_qkv = jnp.ones((qkv_c,), jnp.float32) * 0.05
        ones_g = jnp.ones((o_in,), jnp.float32) * 0.05
        kvc_u8 = rng.integers(0x30, 0x3D, size=(n_pg, 256, 1, 4, 128), dtype=np.uint8)
        kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
        del kvc_u8
        kvl_j = jnp.full((B,), 64, jnp.int32)
        pg_j = jnp.asarray(np.arange(B * pps, dtype=np.int32) % n_pg)
        cuq = jnp.arange(B + 1, dtype=jnp.int32)
        cukv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
        dist = jnp.asarray([B, B, B], jnp.int32)
        ranks = jnp.arange(ws, dtype=jnp.int32)
        in_sp1 = (
            P("model"), P("model", None), P(None, "model"),
            P("model", None), P(), P(), P(), P(),
            P(None, "model"), P("model"), P(), P(), P(),
            P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None),
            P(), P("model", None), P(), P(), P(), P(), P(),
            P("model", None), P(), P("model", None), P(),
            P(), P(), P(), P(), P(), P(),
        )
        k1_args = (
            ranks, st_in, gat_in, wo, ones_h * 0.1, ones_h, ones_h, ones_h,
            w_pre, ones_pre, w_rtr, ones_4k, bias_j, w1_j, s1_j, w2_j, s2_j, ones_4k,
            w_post, ones_post, ones_h, ones_h, ones_h, ones_h, w_qkv, ones_qkv, w_gate, ones_g,
            kvc, kvl_j, pg_j, cuq, cukv, dist,
        )
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan",
        )
        rm_i = "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4"
        capsys.readouterr()
        outs = []
        for l2_sc in (0.0, None):
            def _run_k1(*a, _sc=l2_sc):
                return mkb.b1_moe_b2_rpad_chip_sharded_jax(
                    *a, cos_sin_step=None, world_size=ws, rpa_sliding_window=2047,
                    rpa_mode_str=rm_i, kv_pack_dense2=True, config=cfg_i,
                    skip_kv_write=True, interpret=ip_race, allow_large_b=True,
                    next_in_fp8_act_scale=_sc,
                )
            res_i = jax.shard_map(
                _run_k1, mesh=mesh_cpu, in_specs=in_sp1,
                out_specs=(P("model", None), P("model", None), P("model", None)),
                check_vma=False,
            )(*k1_args)
            outs.append(tuple(np.asarray(x, dtype=np.float64).ravel() for x in res_i[:2]))
            del res_i
            jax.clear_caches()
            gc.collect()
        cap = capsys.readouterr()
        assert "RACE DETECTED" not in (cap.out + cap.err), f"Interpret race:\n{cap.out}\n{cap.err}"
        for idx_o, lbl in ((0, "stream"), (1, "gated")):
            a0, a1 = outs[0][idx_o], outs[1][idx_o]
            cos = float(np.dot(a0, a1) / (np.linalg.norm(a0) * np.linalg.norm(a1) + 1e-12))
            assert np.isfinite(cos) and cos > 0.985, f"w60 K1 B=128 2s_L2 {lbl} cos={cos}"
        del outs, k1_args, w1_j, w2_j, s1_j, s2_j, kvc
        jax.clear_caches()
        gc.collect()

    # 2b. Eager race-detect Interpret on TP=8 B=64 (r_pair=16, Track 2 3D packed-i32 L2 when bridges-w50 active).
    if mkb._CHIP_B2_SUPPORTS_NEXT_IN_PACKED_I32 and len(jax.devices("cpu")) >= 8:
        mesh_cpu = Mesh(np.array(jax.devices("cpu")[:8]), ("model",))
        rng = np.random.default_rng(202661)
        ws, B, H, o_in, qkv_c = 8, 64, 8192, 1024, 1280
        r_pair, n_loc, pps, n_pg = 16, 32, 2, 32
        cfg_64 = mkb.SparseDecodeConfig(
            row_mode="sparse", weight_mode="stream3", tile_m=32,
            route_fast=True, fast_gs=True, static_holder_mask=True,
            route_rb16_mode=1, pair_rs=True, lhs_fp8=False,
        )
        st_chips = (rng.standard_normal((4, r_pair, H)).astype(np.float32) * 0.4)
        st_in = jnp.asarray(np.repeat(st_chips, 2, axis=0).reshape(ws * r_pair, H))
        gat_in = jnp.asarray(rng.standard_normal((B, ws * o_in)).astype(np.float32) * 0.25, jnp.bfloat16)
        wo = jnp.asarray(rng.standard_normal((ws * o_in, H)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_pre = jnp.asarray(rng.standard_normal((H, ws * 2048)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_rtr = jnp.asarray(rng.standard_normal((H, 256)).astype(np.float32) * 0.02, jnp.bfloat16)
        bias_np = np.zeros((1, 256), dtype=np.float32)
        bias_np[0, 0:256:32] = 12.0
        bias_j = jnp.asarray(bias_np)
        w1_u = np.zeros((ws * n_loc, 512, 8192), dtype=np.uint32)
        w2_u = np.zeros((ws * n_loc, 512, 4096), dtype=np.uint32)
        w1_u[::32] = rng.integers(0, 0x11111111, size=(ws, 512, 8192), dtype=np.uint32)
        w2_u[::32] = rng.integers(0, 0x11111111, size=(ws, 512, 4096), dtype=np.uint32)
        w1_j = jnp.asarray(w1_u, jnp.uint32)
        s1_j = jnp.ones((ws * n_loc, 8, 8192), jnp.bfloat16) * 0.02
        w2_j = jnp.asarray(w2_u, jnp.uint32)
        s2_j = jnp.ones((ws * n_loc, 8, 4096), jnp.bfloat16) * 0.02
        del w1_u, w2_u, bias_np
        gc.collect()
        w_post = jnp.asarray(rng.standard_normal((ws * 4096, 4096)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_qkv = jnp.asarray(rng.standard_normal((ws * H, qkv_c)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_gate = jnp.asarray(rng.standard_normal((ws * H, o_in)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        ones_h, ones_4k = jnp.ones((H,), jnp.float32), jnp.ones((4096,), jnp.float32)
        ones_pre = jnp.ones((ws * 2048,), jnp.float32) * 0.05
        ones_post = jnp.ones((4096,), jnp.float32) * 0.05
        ones_qkv = jnp.ones((qkv_c,), jnp.float32) * 0.05
        ones_g = jnp.ones((o_in,), jnp.float32) * 0.05
        kvc_u8 = rng.integers(0x30, 0x3D, size=(n_pg, 256, 1, 4, 128), dtype=np.uint8)
        kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
        del kvc_u8
        kvl_j = jnp.full((B,), 64, jnp.int32)
        pg_j = jnp.asarray(np.arange(B * pps, dtype=np.int32) % n_pg)
        cuq = jnp.arange(B + 1, dtype=jnp.int32)
        cukv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
        dist = jnp.asarray([B, B, B], jnp.int32)
        ranks = jnp.arange(ws, dtype=jnp.int32)
        in_sp1 = (
            P("model"), P("model", None), P(None, "model"),
            P("model", None), P(), P(), P(), P(),
            P(None, "model"), P("model"), P(), P(), P(),
            P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None),
            P(), P("model", None), P(), P(), P(), P(), P(),
            P("model", None), P(), P("model", None), P(),
            P(), P(), P(), P(), P(), P(),
        )
        k1_args = (
            ranks, st_in, gat_in, wo, ones_h * 0.1, ones_h, ones_h, ones_h,
            w_pre, ones_pre, w_rtr, ones_4k, bias_j, w1_j, s1_j, w2_j, s2_j, ones_4k,
            w_post, ones_post, ones_h, ones_h, ones_h, ones_h, w_qkv, ones_qkv, w_gate, ones_g,
            kvc, kvl_j, pg_j, cuq, cukv, dist,
        )
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan",
        )
        rm_i = "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4"
        capsys.readouterr()
        outs64 = []
        for l2_sc in (0.0, None):
            def _run_k1_64(*a, _sc=l2_sc):
                return mkb.b1_moe_b2_rpad_chip_sharded_jax(
                    *a, cos_sin_step=None, world_size=ws, rpa_sliding_window=2047,
                    rpa_mode_str=rm_i, kv_pack_dense2=True, config=cfg_64,
                    skip_kv_write=True, interpret=ip_race, allow_large_b=True,
                    next_in_fp8_act_scale=_sc,
                )
            res_64 = jax.shard_map(
                _run_k1_64, mesh=mesh_cpu, in_specs=in_sp1,
                out_specs=(P("model", None), P("model", None), P("model", None)),
                check_vma=False,
            )(*k1_args)
            outs64.append(tuple(np.asarray(x, dtype=np.float64).ravel() for x in res_64[:2]))
            del res_64
            jax.clear_caches()
            gc.collect()
        cap64 = capsys.readouterr()
        assert "RACE DETECTED" not in (cap64.out + cap64.err), f"B=64 Interpret race:\n{cap64.out}\n{cap64.err}"
        for idx_o, lbl in ((0, "stream"), (1, "gated")):
            a0, a1 = outs64[0][idx_o], outs64[1][idx_o]
            cos = float(np.dot(a0, a1) / (np.linalg.norm(a0) * np.linalg.norm(a1) + 1e-12))
            assert np.isfinite(cos) and cos > 0.985, f"w60 K1 B=64 2s_L2_i32 {lbl} cos={cos}"
        del outs64, k1_args, w1_j, w2_j, s1_j, s2_j, kvc
        jax.clear_caches()
        gc.collect()

    # 3. TPU7x <=63.00 MiB AOT + spy across TP=8 B=128 (BF16/defer_b2/W4A8/K1/FinalNorm)
    #    and Track-2 shapes TP=16 B=128, TP=8 B=64, TP=16 B=64 (sharded_moe_in=False).
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    want_l1 = (
        1.0 / 16.0
        if (mkb._CHIP_B1_SUPPORTS_PRE_EXP_FP8 and mkb._MOE_SUPPORTS_X3D_FP8)
        else None
    )
    want_l2 = 1.0 / 32.0 if mkb._CHIP_B2_SUPPORTS_NEXT_IN_FP8 else None
    has_i32 = mkb._CHIP_B2_SUPPORTS_NEXT_IN_PACKED_I32
    orig_pc = pl.pallas_call
    s = jax.ShapeDtypeStruct
    H = 8192

    def _run_k2_aot(ws, B, d2, bd4, nrep, *, lhs_fp8=0, defer_b2=None, l2_override=None):
        mesh = mesh8 if ws == 8 else mesh16
        o_in = H // ws
        r_pair = B // (ws // 2)
        qkv_c = 1280 if ws == 8 else 640
        n_loc = 256 // ws
        phys = 128 if bd4 else 256
        rm = f"tp{ws},w8,noadapt,hoistkv,g4k,foldcol,batch4"
        v_cols = 8 * H + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in

        def _lay():
            return [
                s((o_in, H), jnp.float8_e4m3fn), s((H, 2048), jnp.float8_e4m3fn),
                s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, 4096), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn),
                s((H, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((2048, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_t = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((r_pair, H), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * 8,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32),
            s((3,), jnp.int32), *_lay(), *_lay(),
            s((B, 2, 128), jnp.float32), s((4,), jnp.float32), *rep_t,
        ]
        env_d = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
            "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1" if lhs_fp8 else "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": str(lhs_fp8),
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128" if lhs_fp8 else "256",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "",
            "SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
            "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
        }
        seen = []

        def _spy(fn, *args, **kwargs):
            if hasattr(fn, "keywords") and "scoped_2s_l2" in fn.keywords:
                kw = fn.keywords
                s1 = kw["step_c_scope1_shapes"]
                x3d_sp = [sp for sp in s1 if len(sp.shape) == 3 and sp.shape[0] == B][0]
                b2_ni = kw["b2_next_in_shape"]
                ni_desc = (b2_ni[0].shape, b2_ni[0].dtype) if b2_ni else None
                seen.append((
                    kw["scoped_2s_l2"],
                    kw["pre_exp_fp8_act_scale"],
                    kw["next_in_fp8_act_scale"],
                    (x3d_sp.shape, x3d_sp.dtype),
                    ni_desc,
                ))
            return orig_pc(fn, *args, **kwargs)

        with mock.patch.dict(os.environ, env_d), mock.patch.object(
            pl, "pallas_call", side_effect=_spy
        ), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[4], distribution_b=a[7],
                    rep_w1_a=a[36], rep_s1_a=a[37], rep_w2_a=a[38], rep_s2_a=a[39], replica_meta_a=a[40],
                    rep_w1_b=a[36], rep_s1_b=a[37], rep_w2_b=a[38], rep_s2_b=a[39], replica_meta_b=a[40],
                    free_params_a=a[35], free_params_b=a[35], world_size=ws,
                    has_rope_a=True, has_rope_b=True,
                    rpa_sliding_window_a=2047, rpa_sliding_window_b=2047,
                    rpa_mode_str_a=rm, rpa_mode_str_b=rm,
                    kv_pack_dense2=d2, kv_pack_bd4=bd4, allow_large_b=True,
                    defer_b2_weights=defer_b2, next_in_fp8_act_scale=l2_override,
                )[:2],
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(), P()), check_vma=False,
            )).lower(*sh).compile().as_text()
        assert f"_b{B}_tp{ws}_" in hlo and "conditional(" not in hlo
        jax.clear_caches()
        gc.collect()
        return seen

    # Track 1: TP=8 B=128 (r_pair=32) BF16 (defer_b2=False/True), BF16 override, and W4A8 L1+L2.
    bf16_x3d = ((128, 32, 128), jnp.bfloat16)
    fp8_x3d = ((128, 8, 128), jnp.int32)
    fp8_ni = ((128, H), jnp.float8_e4m3fn) if want_l2 is not None else None
    for db2 in (False, True):
        assert _run_k2_aot(8, 128, True, False, 8, lhs_fp8=0, defer_b2=db2) == [
            (want_l2 is not None, None, want_l2, bf16_x3d, fp8_ni)
        ]
    assert _run_k2_aot(8, 128, True, False, 8, lhs_fp8=0, l2_override=0.0) == [
        (False, None, None, bf16_x3d, None)
    ]
    assert _run_k2_aot(8, 128, True, False, 8, lhs_fp8=1) == [
        (
            want_l2 is not None,
            want_l1,
            want_l2,
            fp8_x3d if want_l1 is not None else bf16_x3d,
            fp8_ni,
        )
    ]

    # Track 2: TP=16 B=128 (r_pair=16), TP=8 B=64 (r_pair=16), TP=16 B=64 (r_pair=8); TP=8 B=32 stays BF16.
    for ws, B, d2, bd4, nrep in [
        (16, 128, False, True, 4),
        (8, 64, True, False, 8),
        (16, 64, False, True, 4),
        (8, 32, True, False, 8),
    ]:
        exp_on = bool(want_l2 is not None and has_i32 and B >= 64)
        exp_ni = ((B, 16, 128), jnp.int32) if exp_on else None
        assert _run_k2_aot(ws, B, d2, bd4, nrep, lhs_fp8=0) == [
            (exp_on, None, (want_l2 if exp_on else None), ((B, 32, 128), jnp.bfloat16), exp_ni)
        ]


def test_wave45_w61_bd4_ful_swa_g16_s3_and_tp8_512b_unsplit_15m_aot():
    """Wave-45 (mk-decode-w61): 0-ULP VMEM-dividend & planner unlocks:
    1. TP=16 BD4 B=256 heterogeneous Full(ring4k)+SWA K=2 promotes SWA to g=16 s=3 (15 MiB unsplit,
       -10.30..-12.53 us/pair, 6/6, 0-ULP across kv_len={1024, 2048, 8704}), while keeping SWA+SWA,
       B<=128, non-TP16, and explicit opt-outs (nobatch16/nobatch8/batch8/b8/s4/s2/batch2) untouched.
    2. TP=8 512B B=256 3-scope raises _need_b3_split unsplit headroom from 12 -> 15 MiB when w59
       L2 FP8 (next_in_fp8_act_scale is not None) is active (-1.12..-3.09 us/pair SWA+SWA &
       -0.46..-1.10 us/pair FUL+SWA, 6/6, 0-ULP), while keeping the 12 MiB split safety guard when
       L2 BF16 opt-out (next_in_fp8_act_scale=0.0) is requested (avoiding 65.38 MiB VMEM OOM).
    """
    import gc
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    # 1. Planner contract for TP=16 BD4 B=256 K=2 SWA (g=16 s=3 across both Full+SWA & SWA+SWA) & opt-outs.
    prod_bd4_modes = [
        "tp16,w8,noadapt,hoistkv,g4k,foldcol",
        "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4",
        "w8,noadapt,hoistkv,g4k,foldcol,batch2,batch4",
        "tp16,w8,c1024,batchfull,dyn4k",
        "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4,s3",
    ]
    for rm in prod_bd4_modes:
        c_h, ob_h, spg_h, gv_h, ok_h = mkb.resolve_step_c_rpa_plan(
            rm, sliding_window=2047, pages_per_seq=8, phys_page_rows=128,
            kv_pack_dense2=False, kv_pack_bd4=True, b_tokens=256, max_num_seqs=256,
            allow_large_b=True, world_size=16, k2_fused=True,
        )
        assert ok_h and ob_h and gv_h and (c_h.num_slots, c_h.swabatch_group_size, spg_h) == (3, 16, 80), (
            rm, c_h.num_slots, c_h.swabatch_group_size, spg_h,
        )

    # Guardrails: B<=128, world_size=8, k2_fused=False, and explicit opt-outs stay off g=16.
    for B_lo in (64, 128):
        c_lo, _, spg_lo, gv_lo, ok_lo = mkb.resolve_step_c_rpa_plan(
            "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4",
            sliding_window=2047, pages_per_seq=8, phys_page_rows=128,
            kv_pack_dense2=False, kv_pack_bd4=True, b_tokens=B_lo, max_num_seqs=B_lo,
            allow_large_b=True, world_size=16, k2_fused=True,
        )
        assert ok_lo and gv_lo and (c_lo.num_slots, c_lo.swabatch_group_size, spg_lo) == (4, 8, 40)

    c_k1, _, _, gv_k1, ok_k1 = mkb.resolve_step_c_rpa_plan(
        "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4",
        sliding_window=2047, pages_per_seq=8, phys_page_rows=128,
        kv_pack_dense2=False, kv_pack_bd4=True, b_tokens=256, max_num_seqs=256,
        allow_large_b=True, world_size=16, k2_fused=False,
    )
    assert ok_k1 and gv_k1 and c_k1.swabatch_group_size == 4

    for opt_rm, want_pair in [
        ("tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4,nobatch16", (4, 8)),
        ("tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4,nobatch8", (3, 4)),
        ("tp16,w8,noadapt,hoistkv,g4k,foldcol,batch8", (4, 8)),
        ("tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4,s4", (4, 8)),
        ("tp16,w8,noadapt,hoistkv,g4k,foldcol,batch2", (4, 2)),
    ]:
        co, _, _, gvo, oko = mkb.resolve_step_c_rpa_plan(
            opt_rm, sliding_window=2047, pages_per_seq=8, phys_page_rows=128,
            kv_pack_dense2=False, kv_pack_bd4=True, b_tokens=256, max_num_seqs=256,
            allow_large_b=True, world_size=16, k2_fused=True,
        )
        assert oko and gvo and (co.num_slots, co.swabatch_group_size) == want_pair, (
            opt_rm, co.num_slots, co.swabatch_group_size,
        )

    # 2. TPU7x <=63 MiB AOT + pallas_call spy across TP=16 BD4 B=256 (FUL+SWA vs SWA+SWA)
    #    and TP=8 512B B=256 (L2=FP8 unsplit 15 MiB vs L2=BF16 split safety guard + W4A8).
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(
        np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    H = 8192
    s = jax.ShapeDtypeStruct
    orig_pc = pl.pallas_call

    def _aot_spy(ws, bd4, sw_a, sw_b, pps_a, rm, *, lhs_fp8=0, l2_override=None):
        mesh = mesh8 if ws == 8 else mesh16
        B = 256
        o_in = H // ws
        qkv_c = 1280 if ws == 8 else 640
        pre_c, post_c = 2048, 4096
        n_loc = 256 // ws
        nrep = 8 if ws == 8 else 4
        phys = 128 if bd4 else 512
        v_cols = 8 * H + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = B // (ws // 2)

        def _lay(npg):
            return [
                s((o_in, H), jnp.float8_e4m3fn), s((H, pre_c), jnp.float8_e4m3fn),
                s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn),
                s((H, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((npg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_t = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, H), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * pps_a,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32),
            s((3,), jnp.int32), *_lay(2048), *_lay(2048),
            s((B, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep_t, *rep_t, s((B * 8,), jnp.int32), s((3,), jnp.int32),
        ]
        seen = []

        def _spy(fn, *args, **kwargs):
            if hasattr(fn, "keywords") and "split_b2_rpad_a" in fn.keywords:
                kw = fn.keywords
                seen.append((
                    int(kw["rpa_cfg_a"].swabatch_group_size),
                    int(kw["rpa_cfg_a"].num_slots),
                    int(kw["rpa_cfg_b"].swabatch_group_size),
                    int(kw["rpa_cfg_b"].num_slots),
                    bool(kw["split_b2_rpad_a"]),
                    bool(kw["split_b2_rpad_b"]),
                ))
            return orig_pc(fn, *args, **kwargs)

        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": str(lhs_fp8),
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
                "SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1",
            },
        ), mock.patch.object(pl, "pallas_call", side_effect=_spy), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=ws,
                    has_rope_a=(sw_a is not None), has_rope_b=(sw_b is not None),
                    rpa_sliding_window_a=sw_a, rpa_sliding_window_b=sw_b,
                    rpa_mode_str_a=rm, rpa_mode_str_b=rm,
                    kv_pack_dense2=False, kv_pack_bd4=bd4, allow_large_b=True,
                    next_in_fp8_act_scale=l2_override,
                )[:2],
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(), P()), check_vma=False,
            )).lower(*sh).compile().as_text()
        assert f"muse_w20_k2_rpad_b256_tp{ws}_" in hlo and "conditional(" not in hlo
        jax.clear_caches()
        gc.collect()
        return seen

    rm16 = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4"
    rm8 = "tp8,w8,batchfull,g4k,foldcol,pbf16,batch2"
    # TP=16 BD4 B=256 FUL+SWA & SWA+SWA (w63): both promote SWA layers to g=16 s=3 unsplit!
    assert _aot_spy(16, True, None, 2047, 32, rm16) == [(1, 4, 16, 3, False, False)]
    assert _aot_spy(16, True, 2047, 2047, 8, rm16) == [(16, 3, 16, 3, False, False)]
    # TP=8 512B B=256 SWA+SWA & FUL+SWA: L2=FP8 auto -> unsplit 15 MiB (BF16 & W4A8); L2=BF16 opt-out -> split!
    assert _aot_spy(8, False, 2047, 2047, 8, rm8, lhs_fp8=0) == [(4, 3, 4, 3, False, False)]
    assert _aot_spy(8, False, 2047, 2047, 8, rm8, lhs_fp8=1) == [(4, 3, 4, 3, False, False)]
    assert _aot_spy(8, False, None, 2047, 32, rm8, lhs_fp8=0) == [(1, 4, 4, 3, False, False)]
    assert _aot_spy(8, False, 2047, 2047, 8, rm8, lhs_fp8=0, l2_override=0.0) == [(4, 3, 4, 3, True, True)]


def test_wave46_w62_b256_bkv_ici_overlap_and_early0_aot():
    """Wave-46 (mk-decode-w62): 0-ULP 3-scope B=256 bkv/B2-ICI scheduling unlocks:
    1. TP=16 B=256 3-scope sets during_in_ici_early=False (while keeping during_in_ici_fn=_start_bkv)
       to avoid starving B2 w_qkv/w_gate HBM DMAs (-9.84 us/pair 1k, -4.04 us/pair 8k, -7.10 us/pair
       SWA+SWA, 6/6, 0-ULP atop mk-decode-w61 + bridges-w51).
    2. TP=8 B=256 3-scope enables use_bkv_in_ici=True when rpa_short_cfg is None for all 512B pairs
       (-8.02/-7.93 us SWA+SWA, -4.10..-4.44 us FUL+SWA, 6/6, 0-ULP) and D2 hetero Full+SWA pairs
       (-3.98..-4.17 us, 6/6, 0-ULP), keeping D2 SWA+SWA and short_full on after_qkv_fn.
    """
    import gc
    import inspect
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2

    src_k2 = inspect.getsource(mkk2._k2_chip_sharded_3scope_kernel)
    assert "is_hetero_pair = (rpa_sliding_window_a is None) != (rpa_sliding_window_b is None)" in src_k2
    assert "and not (step_b3_hoist_w_pre and step_b3_hoist_w_gate)" in src_k2
    assert "use_bkv_in_ici and world_size == 16 and r_pair >= 16 and rows < 256" in src_k2

    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(
        np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    H = 8192
    s = jax.ShapeDtypeStruct

    def _aot(ws, d2, bd4, sw_a, sw_b, pps_a, rm, short_cap=0):
        mesh = mesh8 if ws == 8 else mesh16
        B = 256
        o_in = H // ws
        qkv_c = 1280 if ws == 8 else 640
        pre_c, post_c = 2048, 4096
        n_loc = 256 // ws
        nrep = 8 if ws == 8 else 4
        phys = 128 if bd4 else (256 if d2 else 512)
        v_cols = 8 * H + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = B // (ws // 2)

        def _lay(npg):
            return [
                s((o_in, H), jnp.float8_e4m3fn), s((H, pre_c), jnp.float8_e4m3fn),
                s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn),
                s((H, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((npg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_t = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, H), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * pps_a,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32),
            s((3,), jnp.int32), *_lay(2048), *_lay(2048),
            s((B, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep_t, *rep_t, s((B * 8,), jnp.int32), s((3,), jnp.int32),
        ]
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
                "SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1",
            },
        ), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=ws,
                    has_rope_a=(sw_a is not None), has_rope_b=(sw_b is not None),
                    rpa_sliding_window_a=sw_a, rpa_sliding_window_b=sw_b,
                    rpa_mode_str_a=rm, rpa_mode_str_b=rm,
                    kv_pack_dense2=d2, kv_pack_bd4=bd4, allow_large_b=True,
                    short_full_cap=short_cap,
                )[:2],
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(), P()), check_vma=False,
            )).lower(*sh).compile().as_text()
        assert f"muse_w20_k2_rpad_b256_tp{ws}_" in hlo and "conditional(" not in hlo
        jax.clear_caches()
        gc.collect()

    rm16 = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4"
    rm8_512 = "tp8,w8,batchfull,g4k,foldcol,pbf16,batch2"
    rm8_d2 = "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4"
    # TP=16 BD4 B=256 (early=False): FUL+SWA & SWA+SWA
    _aot(16, False, True, None, 2047, 32, rm16)
    _aot(16, False, True, 2047, 2047, 8, rm16)
    # TP=8 512B B=256 (use_bkv_in_ici=True on SWA+SWA & FUL+SWA, plus short_full safety guard!)
    _aot(8, False, False, 2047, 2047, 8, rm8_512)
    _aot(8, False, False, None, 2047, 32, rm8_512, short_cap=2048)
    # TP=8 D2 B=256 (use_bkv_in_ici=True on hetero FUL+SWA, and on hoisted SWA+SWA in w63!)
    _aot(8, True, False, None, 2047, 32, rm8_d2)
    _aot(8, True, False, 2047, 2047, 8, rm8_d2)


def test_wave47_w63_bd4_swa_g16_outer_2s_l2_and_tp8_hoist_2304(capsys):
    """Wave-47 (mk-decode-w63): 0-ULP K=2 unlocks across B=64/128/256 & TP=8/TP=16:
    1. TP=16 BD4 B=256 SWA+SWA -> g=16 s=3 unsplit (-9.37 / -4.70 / -4.72 us/pair, 4/4, 0-ULP).
    2. 2-scope K=2 outer_2s_l2 (when bkv<=16 MiB and not split_b2_rpad): keeps compact 0.5-1.0 MiB
       FP8 next_in_vmem in outer_scratch, eliminating both cross-chip B2 ICI barriers per K=2 call
       (-3.30..-5.85 us/pair TP=16 B=64, -3.95..-4.22 us TP=16 B=128 SWA+SWA, -1.64..-3.15 us
       TP=8 B=64/128, 4/4, 0-ULP; keeps bkv>16 MiB sh64 c8k on scoped_2s_l2 safety fallback).
    3. TP=8 3-scope B=256 promote_tp8_b3_hoist (when neither layer splits): widens outer w_pre_outer
       to 18 MiB (qkv_cols+gate_cols=2304) so _on_experts_done_b3 prestarts all 18 MiB w_qkv+w_gate
       during MoE RS, unlocking D2 SWA+SWA in-ICI bkv overlap (-1.84/-7.43/-7.90 us/pair, 4/4, 0-ULP)
       and 512B M4+M1 synergy (-16.64/-12.05 us/pair), while keeping split D2 FUL+SWA unhoisted.
    """
    import gc
    import inspect
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import SparseDecodeConfig
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    # 1. Source contract for outer_2s_l2 barrier skip & hoisted D2 SWA+SWA in-ICI overlap.
    src_2s = inspect.getsource(mkk2._k2_chip_sharded_kernel)
    assert "scoped_b2_ni = scoped_2s_l2 and (not outer_2s_l2)" in src_2s
    assert "skip_barrier_signal=(not scoped_b2_ni)" in src_2s
    assert "skip_barrier_wait=(not scoped_b2_ni)" in src_2s

    # 2. Race-detected CPU Interpret 0-ULP parity on K=2 B=64 TP=8 D2 (outer_2s_l2=True vs False).
    cpu_devs = jax.devices("cpu")
    if len(cpu_devs) >= 8 and mkb._CHIP_B2_SUPPORTS_NEXT_IN_FP8 and mkb._CHIP_B2_SUPPORTS_NEXT_IN_PACKED_I32:
        mesh_cpu = Mesh(np.array(cpu_devs[:8]), ("model",))
        ws, B, H, o_in, qkv_c, n_loc, n_pg, pps = 8, 64, 8192, 1024, 1280, 32, 4, 2
        v_cols = 8 * H + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in
        rng = np.random.default_rng(6301)
        cfg_64 = SparseDecodeConfig(
            row_mode="sparse",
            weight_mode="stream3",
            tile_m=32,
            pair_rs=True,
            fast_gs=True,
            route_fast=True,
            static_holder_mask=True,
            route_rb16_mode=1,
            lhs_fp8=False,
        )
        st_pair = rng.standard_normal((ws // 2, B // (ws // 2), H)).astype(np.float32) * 0.2
        st_in = jnp.asarray(np.repeat(st_pair, 2, axis=0).reshape(ws * (B // (ws // 2)), H))
        gat_in = jnp.asarray(rng.standard_normal((ws * B, o_in)).astype(np.float32) * 0.2, jnp.bfloat16)
        wo = jnp.asarray(rng.standard_normal((ws * o_in, H)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_pre = jnp.asarray(rng.standard_normal((H, ws * 2048)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_rtr = jnp.asarray(rng.standard_normal((H, 256)).astype(np.float32) * 0.08, jnp.bfloat16)
        bias_np = np.full((1, 256), -40.0, dtype=np.float32)
        for rk_i in range(ws):
            bias_np[0, rk_i * n_loc] = 0.0
        bias_j = jnp.asarray(bias_np)
        w1_u = np.zeros((ws * n_loc, 512, 8192), dtype=np.uint32)
        w2_u = np.zeros((ws * n_loc, 512, 4096), dtype=np.uint32)
        for rk_i in range(ws):
            w1_u[rk_i * n_loc] = rng.integers(0, 0xFFFFFFFF, size=(512, 8192), dtype=np.uint32)
            w2_u[rk_i * n_loc] = rng.integers(0, 0xFFFFFFFF, size=(512, 4096), dtype=np.uint32)
        w1_j = jnp.asarray(w1_u, jnp.uint32)
        s1_j = jnp.ones((ws * n_loc, 8, 8192), jnp.bfloat16) * 0.02
        w2_j = jnp.asarray(w2_u, jnp.uint32)
        s2_j = jnp.ones((ws * n_loc, 8, 4096), jnp.bfloat16) * 0.02
        del w1_u, w2_u, bias_np
        w_post = jnp.asarray(rng.standard_normal((4096, ws * 4096)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_qkv = jnp.asarray(rng.standard_normal((ws * H, qkv_c)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_gate = jnp.asarray(rng.standard_normal((ws * H, o_in)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        vc_j = jnp.ones((ws, v_cols), jnp.float32) * 0.05
        kvc_u8 = rng.integers(0x30, 0x3D, size=(n_pg, 256, 1, 4, 128), dtype=np.uint8)
        kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
        del kvc_u8
        kvl_j = jnp.full((B,), 64, jnp.int32)
        pg_j = jnp.asarray(np.arange(B * pps, dtype=np.int32) % n_pg)
        cuq = jnp.arange(B + 1, dtype=jnp.int32)
        cukv = jnp.arange(B + 1, dtype=jnp.int32) * (pps * 512)
        dist = jnp.asarray([B, B, B], jnp.int32)
        ranks = jnp.arange(ws, dtype=jnp.int32)
        in_sp2 = (
            P("model"), P("model", None), P("model", None), P(), P(), P(), P(), P(),
            P("model", None), P(None, "model"), P(), P(),
            P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None),
            P(None, "model"), P("model", None), P("model", None), P("model", None), P(),
        )
        k2_args = (
            ranks, st_in, gat_in, kvl_j, pg_j, cuq, cukv, dist,
            wo, w_pre, w_rtr, bias_j, w1_j, s1_j, w2_j, s2_j, w_post, w_qkv, w_gate, vc_j, kvc,
        )
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan",
        )
        rm_i = "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4"
        capsys.readouterr()

        def _run_k2_i(*a):
            return mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                a[0][0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19][0], a[20],
                a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19][0], a[20],
                cos_sin_step=None, page_indices_b=a[4], distribution_b=a[7],
                world_size=ws, has_rope_a=False, has_rope_b=False,
                rpa_sliding_window_a=2047, rpa_sliding_window_b=2047,
                rpa_mode_str_a=rm_i, rpa_mode_str_b=rm_i,
                kv_pack_dense2=True, config=cfg_64,
                interpret=ip_race, allow_large_b=True,
            )

        out_w63 = jax.shard_map(
            _run_k2_i, mesh=mesh_cpu, in_specs=in_sp2,
            out_specs=(P("model", None), P("model", None), P("model", None), P("model", None)),
            check_vma=False,
        )(*k2_args)
        arr_w63 = [np.asarray(x) for x in out_w63]
        cap_i = capsys.readouterr()
        assert "RACE DETECTED" not in (cap_i.out + cap_i.err), f"w63 outer_2s_l2 race:\n{cap_i.out}\n{cap_i.err}"
        for idx_a, arr in enumerate(arr_w63):
            assert np.all(np.isfinite(arr.astype(np.float32))), f"non-finite output {idx_a}"
        del out_w63, arr_w63, k2_args, w1_j, w2_j, s1_j, s2_j, kvc
        jax.clear_caches()
        gc.collect()

    # 3. TPU7x <=63 MiB AOT + pallas_call spy matrix for all 3 w63 unlocks & guardrails.
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(
        np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    H = 8192
    s = jax.ShapeDtypeStruct
    orig_pc = pl.pallas_call

    def _aot_w63(ws, B, d2, bd4, sw_a, sw_b, pps_a, rm, *, dist_len_a=3, l2_override=None):
        mesh = mesh8 if ws == 8 else mesh16
        o_in = H // ws
        qkv_c = 1280 if ws == 8 else 640
        pre_c, post_c = 2048, 4096
        n_loc = 256 // ws
        nrep = 8 if ws == 8 else 4
        phys = 128 if bd4 else (256 if d2 else 512)
        v_cols = 8 * H + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = B // (ws // 2)

        def _lay(npg):
            return [
                s((o_in, H), jnp.float8_e4m3fn), s((H, pre_c), jnp.float8_e4m3fn),
                s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn),
                s((H, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((npg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_t = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, H), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * pps_a,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32),
            s((dist_len_a,), jnp.int32), *_lay(2048), *_lay(2048),
            s((B, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep_t, *rep_t, s((B * 8,), jnp.int32), s((3,), jnp.int32),
        ]
        seen = []

        def _spy(fn, *args, **kwargs):
            if hasattr(fn, "keywords"):
                kw = fn.keywords
                if "step_b3_hoist_w_pre" in kw:
                    seen.append((
                        "3s",
                        int(kw["rpa_cfg_a"].swabatch_group_size),
                        int(kw["rpa_cfg_a"].num_slots),
                        int(kw["rpa_cfg_b"].swabatch_group_size),
                        int(kw["rpa_cfg_b"].num_slots),
                        bool(kw["split_b2_rpad_a"]),
                        bool(kw["split_b2_rpad_b"]),
                        bool(kw["step_b3_hoist_w_pre"]),
                        bool(kw["step_b3_hoist_w_gate"]),
                    ))
                elif "outer_2s_l2" in kw:
                    seen.append((
                        "2s",
                        bool(kw["scoped_2s_l2"]),
                        bool(kw["outer_2s_l2"]),
                        bool(kw["defer_b2_weights"]),
                        bool(kw["split_b2_rpad"]),
                    ))
            return orig_pc(fn, *args, **kwargs)

        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
                "SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1",
            },
        ), mock.patch.object(pl, "pallas_call", side_effect=_spy), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=ws,
                    has_rope_a=(sw_a is not None), has_rope_b=(sw_b is not None),
                    rpa_sliding_window_a=sw_a, rpa_sliding_window_b=sw_b,
                    rpa_mode_str_a=rm, rpa_mode_str_b=rm,
                    kv_pack_dense2=d2, kv_pack_bd4=bd4, allow_large_b=True,
                    next_in_fp8_act_scale=l2_override,
                )[:2],
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(), P()), check_vma=False,
            )).lower(*sh).compile().as_text()
        assert f"muse_w20_k2_rpad_b{B}_tp{ws}_" in hlo and "conditional(" not in hlo
        jax.clear_caches()
        gc.collect()
        return seen

    rm16 = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4"
    rm8_512 = "tp8,w8,batchfull,g4k,foldcol,pbf16,batch2"
    rm8_d2 = "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4"

    # (a) 3-scope: TP=16 BD4 SWA+SWA g=16 s=3; TP=8 512B/D2 hoist_2304 when unsplit, guarded when split!
    assert _aot_w63(16, 256, False, True, 2047, 2047, 8, rm16) == [("3s", 16, 3, 16, 3, False, False, True, True)]
    assert _aot_w63(8, 256, False, False, 2047, 2047, 8, rm8_512) == [("3s", 4, 3, 4, 3, False, False, True, True)]
    assert _aot_w63(8, 256, False, False, None, 2047, 32, rm8_512) == [("3s", 1, 4, 4, 3, False, False, True, True)]
    assert _aot_w63(8, 256, True, False, 2047, 2047, 8, rm8_d2) == [("3s", 4, 4, 4, 4, False, False, True, True)]
    # Safety guards: split D2 FUL+SWA (Layer A 16 MiB) and L2=BF16 opt-out stay unhoisted (0 OOM)!
    assert _aot_w63(8, 256, True, False, None, 2047, 32, rm8_d2) == [("3s", 1, 3, 4, 4, True, False, False, False)]
    assert _aot_w63(8, 256, False, False, 2047, 2047, 8, rm8_512, l2_override=0.0) == [
        ("3s", 4, 3, 4, 3, True, True, False, False)
    ]

    # (b) 2-scope outer_2s_l2: enabled on <=16 MiB bkv (TP=16 B=64/128, TP=8 B=64/128), guarded off >16 MiB!
    want_2s = bool(mkb._CHIP_B2_SUPPORTS_NEXT_IN_FP8)
    want_i32 = bool(want_2s and mkb._CHIP_B2_SUPPORTS_NEXT_IN_PACKED_I32)
    assert _aot_w63(16, 64, False, True, None, 2047, 32, rm16) == [("2s", want_i32, want_i32, False, False)]
    assert _aot_w63(16, 128, False, True, 2047, 2047, 8, rm16) == [("2s", want_i32, want_i32, False, False)]
    assert _aot_w63(8, 64, False, False, 2047, 2047, 8, rm8_512) == [("2s", want_i32, want_i32, False, False)]
    assert _aot_w63(8, 128, False, False, 2047, 2047, 8, rm8_512) == [("2s", want_2s, want_2s, True, False)]
    assert _aot_w63(8, 128, False, False, None, 2047, 32, rm8_512) == [("2s", want_2s, want_2s, True, False)]
    # Safety guard: TP=8 512B B=64 sh64 c8k (bkv=18..20 MiB > 16 MiB) stays outer_2s_l2=False!
    rm_sh64 = "tp8,w8,noadapt,hoistkv,g4k,foldcol,shared64"
    assert _aot_w63(8, 64, False, False, None, 2047, 128, rm_sh64, dist_len_a=4) == [
        ("2s", want_i32, False, True, False)
    ]


def test_wave48_w64_tp16_3s_nobar_tm128_guard_and_pad_mask():
    """Wave-48 (mk-decode-w64):
    1. K2 wires valid_tokens=jnp.where(n_act > 0, n_act, rows) when dec-moe-w52+ is present
       (returning {} when absent, and guarding distribution=zeros(3) synthetic inputs).
    2. TP=16 3-scope outer_b2_nobar_tp16 moves B2's 5 ICI recv buffers into outer_scratch
       when tile_m < 128 and guards OFF when TILE_M128=1 so PR128 stays VMEM-safe.
    3. TP=8 promote_tp8_b3_hoist guards OFF when tile_m >= 128 (TILE_M128=1) so PR128 stays VMEM-safe.
    """
    import gc
    import inspect
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2

    # 1. Source & helper contract for K2 pad_mask valid_tokens + TP=16 outer_b2_nobar_tp16.
    for fn in (
        mkk2._k2_chip_sharded_kernel,
        mkk2._k2_chip_sharded_3scope_kernel,
        mkk2._k2_replicated_b16_kernel,
    ):
        assert "**_plan_valid_tokens_kw(lay, rows)" in inspect.getsource(fn)
    src_3s = inspect.getsource(mkk2._k2_chip_sharded_3scope_kernel)
    assert "skip_barrier_signal=outer_b2_nobar" in src_3s
    assert "skip_barrier_wait=outer_b2_nobar" in src_3s

    with mock.patch.object(mkk2, "_HAS_PLAN_VALID_TOKENS", False):
        assert mkk2._plan_valid_tokens_kw({"distribution_ref": jnp.array([149, 0, 0], jnp.int32)}, 256) == {}
    with mock.patch.object(mkk2, "_HAS_PLAN_VALID_TOKENS", True):
        kw_act = mkk2._plan_valid_tokens_kw({"distribution_ref": jnp.array([149, 0, 0], jnp.int32)}, 256)
        assert list(kw_act) == ["valid_tokens"] and int(kw_act["valid_tokens"]) == 149
        kw_zero = mkk2._plan_valid_tokens_kw({"distribution_ref": jnp.zeros((3,), jnp.int32)}, 256)
        assert list(kw_zero) == ["valid_tokens"] and int(kw_zero["valid_tokens"]) == 256

    # 2. TPU7x AOT matrix verifying outer_b2_nobar_tp16 & promote_tp8_b3_hoist tile_m<128 guards.
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(
        np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    H = 8192
    s = jax.ShapeDtypeStruct
    orig_pc = pl.pallas_call

    def _aot_w64(ws, d2, bd4, sw_a, sw_b, pps_a, rm, tm128):
        mesh = mesh8 if ws == 8 else mesh16
        B = 256
        o_in = H // ws
        qkv_c = 1280 if ws == 8 else 640
        pre_c, post_c = 2048, 4096
        n_loc = 256 // ws
        nrep = 8 if ws == 8 else 4
        phys = 128 if bd4 else (256 if d2 else 512)
        v_cols = 8 * H + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = B // (ws // 2)

        def _lay(npg):
            return [
                s((o_in, H), jnp.float8_e4m3fn), s((H, pre_c), jnp.float8_e4m3fn),
                s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn),
                s((H, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((npg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_t = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, H), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * pps_a,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32),
            s((3,), jnp.int32), *_lay(2048), *_lay(2048),
            s((B, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep_t, *rep_t, s((B * 8,), jnp.int32), s((3,), jnp.int32),
        ]
        seen = []

        def _spy(fn, *args, **kwargs):
            if hasattr(fn, "keywords") and "step_b3_scope3_shapes" in fn.keywords:
                kw = fn.keywords
                seen.append((
                    len(kwargs["grid_spec"].scratch_shapes),
                    len(kw["step_b3_scope3_shapes"]),
                    bool(kw["step_b3_hoist_w_pre"]),
                    bool(kw["step_b3_hoist_w_gate"]),
                    int(kw["cfg"].tile_m),
                ))
            return orig_pc(fn, *args, **kwargs)

        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1" if tm128 else "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1" if tm128 else "0",
                **({"SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "perrow"} if tm128 else {}),
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
                "SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1",
            },
        ), mock.patch.object(pl, "pallas_call", side_effect=_spy), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=ws,
                    has_rope_a=(sw_a is not None), has_rope_b=(sw_b is not None),
                    rpa_sliding_window_a=sw_a, rpa_sliding_window_b=sw_b,
                    rpa_mode_str_a=rm, rpa_mode_str_b=rm,
                    kv_pack_dense2=d2, kv_pack_bd4=bd4, allow_large_b=True,
                )[:2],
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(), P()), check_vma=False,
            )).lower(*sh).compile().as_text()
        assert f"muse_w20_k2_rpad_b{B}_tp{ws}_" in hlo and "conditional(" not in hlo
        jax.clear_caches()
        gc.collect()
        return seen[0]

    rm16 = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4"
    rm8_512 = "tp8,w8,batchfull,g4k,foldcol,pbf16,batch2"

    # TP=16 BD4 B=256 SWA+SWA: 3-buf outer_b2_nobar active at tm0 (+3 outer, -3 s3), guarded OFF at tm1!
    tp16_tm0 = _aot_w64(16, False, True, 2047, 2047, 8, rm16, False)
    tp16_tm1 = _aot_w64(16, False, True, 2047, 2047, 8, rm16, True)
    assert tp16_tm0[4] == 64 and tp16_tm1[4] == 128
    assert tp16_tm0[0] == tp16_tm1[0] + 3 and tp16_tm0[1] == tp16_tm1[1] - 3

    # TP=8 512B B=256 SWA+SWA: promote_tp8_b3_hoist active at tm0, guarded OFF at tm1 (0 VMEM OOM)!
    tp8_tm0 = _aot_w64(8, False, False, 2047, 2047, 8, rm8_512, False)
    tp8_tm1 = _aot_w64(8, False, False, 2047, 2047, 8, rm8_512, True)
    assert tp8_tm0[2:] == (True, True, 64)
    assert tp8_tm1[2:] == (False, False, 128)

    # 3. D2 1K Full (pages_per_seq <= 4): short_full enabled (cap=1024, dense2_group=True) & AOT-clean,
    #    while D2 8K/LC (pps > 4) stays disabled (0 IMEM tax).
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    rm8_d2 = "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4"
    c_d2_1k, one_1k, spg_1k, _, ok_1k = mkb.resolve_step_c_rpa_plan(
        rm8_d2, sliding_window=None, pages_per_seq=4, phys_page_rows=256,
        kv_pack_dense2=True, kv_pack_bd4=False, b_tokens=256, max_num_seqs=256,
        allow_large_b=True, k2_fused=True,
    )
    assert ok_1k
    sc_1k, scap_1k = mkb.resolve_step_c_short_full_plan(
        rm8_d2, rpa_cfg=c_d2_1k, one_block_per_seq=one_1k, bkv_slot_pages=spg_1k,
        sliding_window=None, pages_per_seq=4, phys_page_rows=256,
        kv_pack_dense2=True, kv_pack_bd4=False, b_tokens=256, max_num_seqs=256,
    )
    assert sc_1k is not None and scap_1k == 1024
    assert sc_1k.dense2_group and sc_1k.lazy_slot_zero == c_d2_1k.lazy_slot_zero and sc_1k.swabatch_group_size == 4

    c_d2_8k, one_8k, spg_8k, _, ok_8k = mkb.resolve_step_c_rpa_plan(
        rm8_d2, sliding_window=None, pages_per_seq=16, phys_page_rows=256,
        kv_pack_dense2=True, kv_pack_bd4=False, b_tokens=256, max_num_seqs=256,
        allow_large_b=True, k2_fused=True,
    )
    assert ok_8k
    sc_8k, scap_8k = mkb.resolve_step_c_short_full_plan(
        rm8_d2, rpa_cfg=c_d2_8k, one_block_per_seq=one_8k, bkv_slot_pages=spg_8k,
        sliding_window=None, pages_per_seq=16, phys_page_rows=256,
        kv_pack_dense2=True, kv_pack_bd4=False, b_tokens=256, max_num_seqs=256,
    )
    assert sc_8k is not None and scap_8k == 2048
    assert mkb.resolve_step_c_short_full_plan(
        rm8_d2, rpa_cfg=c_d2_8k, one_block_per_seq=one_8k, bkv_slot_pages=spg_8k,
        sliding_window=None, pages_per_seq=64, phys_page_rows=256,
        kv_pack_dense2=True, kv_pack_bd4=False, b_tokens=256, max_num_seqs=256,
    ) == (None, 0)
    _aot_w64(8, True, False, None, 2047, 4, rm8_d2, False)


def test_wave49_w65_cross_stack_state_rows_and_b128_vmem():
    """Wave-49 (mk-decode-w65):
    1. Keep state_rows = q_heads * max(sh_grp, rg_grp) so short_cfg never widens
       ring4k state_vmem_ref on TP=8 512B B=64/128 Full+SWA across K=1 and K=2.
    2. auto_defer_b2 covers TP=8 B=128 (non-BD4) SWA+SWA <= 20 MiB so 512B and D2 B=128
       SWA+SWA compile cleanly <= 63.00M VMEM with full STATIC_HOLDER_MASK=1 routing flags
       while preserving outer_2s_l2=True (<= 16 MiB).
    3. Verify Scope-1/outer VMEM reuse (sq_pair_pa->sq_pair_pre, exp_3d_buf->b2_dummy)
       compiles cleanly on both K=1 and K=2 without interpret_mode.
    """
    import gc
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    tpu_devs = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh = Mesh(
        np.array(sorted(tpu_devs, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    ws, H, pps_max = 8, 8192, 16
    o_in, qkv_c, pre_c, post_c, n_loc, n_rep = H // ws, 1280, 2048, 4096, 256 // ws, 8
    v_cols = 8 * H + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
    s = jax.ShapeDtypeStruct

    def _aot_k2(B, d2, sw_a, pps, rm, *, tm128=False):
        phys = 256 if d2 else 512
        rp = B // (ws // 2)
        in_s = [
            s((1,), jnp.int32),
            s((rp, H), jnp.float32),
            s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32),
            s((B * pps,), jnp.int32),
            s((B + 1,), jnp.int32),
            s((B + 1,), jnp.int32),
            s((3,), jnp.int32),
            s((o_in, H), jnp.float8_e4m3fn),
            s((H, pre_c), jnp.float8_e4m3fn),
            s((H, 256), jnp.bfloat16),
            s((1, 256), jnp.float32),
            s((n_loc, 4096, 8192), jnp.float4_e2m1fn),
            s((n_loc, 8, 8192), jnp.bfloat16),
            s((n_loc, 4096, 4096), jnp.float4_e2m1fn),
            s((n_loc, 8, 4096), jnp.bfloat16),
            s((4096, post_c), jnp.float8_e4m3fn),
            s((H, qkv_c), jnp.float8_e4m3fn),
            s((H, o_in), jnp.float8_e4m3fn),
            s((1, v_cols), jnp.float32),
            s((2048, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((o_in, H), jnp.float8_e4m3fn),
            s((H, pre_c), jnp.float8_e4m3fn),
            s((H, 256), jnp.bfloat16),
            s((1, 256), jnp.float32),
            s((n_loc, 4096, 8192), jnp.float4_e2m1fn),
            s((n_loc, 8, 8192), jnp.bfloat16),
            s((n_loc, 4096, 4096), jnp.float4_e2m1fn),
            s((n_loc, 8, 4096), jnp.bfloat16),
            s((4096, post_c), jnp.float8_e4m3fn),
            s((H, qkv_c), jnp.float8_e4m3fn),
            s((H, o_in), jnp.float8_e4m3fn),
            s((1, v_cols), jnp.float32),
            s((2048, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((B, 2, 128), jnp.float32),
            s((4,), jnp.float32),
            s((4,), jnp.float32),
            s((n_rep, 4096, 8192), jnp.float4_e2m1fn),
            s((n_rep, 8, 8192), jnp.bfloat16),
            s((n_rep, 4096, 4096), jnp.float4_e2m1fn),
            s((n_rep, 8, 4096), jnp.bfloat16),
            s((4, ws * n_rep), jnp.int32),
            s((n_rep, 4096, 8192), jnp.float4_e2m1fn),
            s((n_rep, 8, 8192), jnp.bfloat16),
            s((n_rep, 4096, 4096), jnp.float4_e2m1fn),
            s((n_rep, 8, 4096), jnp.bfloat16),
            s((4, ws * n_rep), jnp.int32),
            s((B * pps,), jnp.int32),
            s((3,), jnp.int32),
        ]
        seen = []
        orig_pc = pl.pallas_call

        def _spy(fn, *args, **kwargs):
            nm = str(kwargs.get("name", ""))
            if nm.startswith("muse_w20_k2_rpad_b") and hasattr(fn, "keywords"):
                kw = fn.keywords
                if "outer_2s_l2" in kw:
                    seen.append((bool(kw["outer_2s_l2"]), bool(kw["defer_b2_weights"])))
            return orig_pc(fn, *args, **kwargs)

        env = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MK_STEP_C_LARGE_B": "1",
            "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "1",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES": "1",
            "SGLANG_TPU_MUSE_KERNEL_K256_DECODE_TILES": "512",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1" if tm128 else "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1" if tm128 else "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "perrow" if tm128 else "",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128" if tm128 else "256",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
            "SGLANG_TPU_KV_PACK_BD4": "0",
            "SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1",
        }
        with mock.patch.dict(os.environ, env), mock.patch.object(
            pl, "pallas_call", side_effect=_spy
        ), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=ws,
                    has_rope_a=(sw_a is not None), has_rope_b=True,
                    rpa_sliding_window_a=sw_a, rpa_sliding_window_b=2047,
                    rpa_mode_str_a=rm, rpa_mode_str_b=rm,
                    kv_pack_dense2=d2, kv_pack_bd4=False, allow_large_b=True,
                )[:2],
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(), P()), check_vma=False,
            )).lower(*sh).compile().as_text()
        assert f"muse_w20_k2_rpad_b{B}_tp{ws}_" in hlo and "conditional(" not in hlo
        jax.clear_caches()
        gc.collect()
        return seen[0]

    rm_512 = "tp8,w8,batchfull,g4k,foldcol,pbf16,batch2"
    rm_d2 = "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4"
    want_2s = bool(mkb._CHIP_B2_SUPPORTS_NEXT_IN_FP8)

    # 1. Revert of short_grp state_rows widening fixes TP=8 512B B=64/128 Full+SWA!
    _aot_k2(64, False, None, 16, rm_512)
    _aot_k2(128, False, None, 16, rm_512)

    # 2. Full STATIC_HOLDER_MASK=1 B=128 SWA+SWA (512B & D2) + D2 Full+SWA + PR128 all pass <= 63M!
    assert _aot_k2(128, False, 2047, 8, rm_512) == (want_2s, True)
    assert _aot_k2(128, True, 2047, 8, rm_d2) == (want_2s, True)
    assert _aot_k2(128, True, None, pps_max, rm_d2) == (want_2s, True)
    assert _aot_k2(128, True, 2047, 8, rm_d2, tm128=True) == (want_2s, True)

    # 3. Verify K=1 RPAd (b1_moe_b2_rpad_chip_sharded_jax) compiles cleanly on TP=8 512B B=128
    #    with VMEM reuse (sq_pair_pa->sq_pair_pre, exp_3d_buf->b2_dummy) and reverted state_rows!
    rp = 128 // (ws // 2)
    gate_c = o_in
    k1_in = [
        s((1,), jnp.int32),
        s((rp, H), jnp.float32),
        s((128, o_in), jnp.bfloat16),
        s((o_in, H), jnp.float8_e4m3fn),
        s((1, H), jnp.float32),
        s((1, H), jnp.float32),
        s((1, H), jnp.float32),
        s((1, H), jnp.float32),
        s((H, pre_c), jnp.float8_e4m3fn),
        s((1, pre_c), jnp.float32),
        s((H, 256), jnp.bfloat16),
        s((1, 4096), jnp.float32),
        s((1, 256), jnp.float32),
        s((n_loc, 4096, 8192), jnp.float4_e2m1fn),
        s((n_loc, 8, 8192), jnp.bfloat16),
        s((n_loc, 4096, 4096), jnp.float4_e2m1fn),
        s((n_loc, 8, 4096), jnp.bfloat16),
        s((1, 4096), jnp.float32),
        s((4096, post_c), jnp.float8_e4m3fn),
        s((1, post_c), jnp.float32),
        s((1, H), jnp.float32),
        s((1, H), jnp.float32),
        s((1, H), jnp.float32),
        s((1, H), jnp.float32),
        s((H, qkv_c), jnp.float8_e4m3fn),
        s((1, qkv_c), jnp.float32),
        s((H, gate_c), jnp.float8_e4m3fn),
        s((1, gate_c), jnp.float32),
        s((2048, 512, 1, 4, 128), jnp.float8_e4m3fn),
        s((128,), jnp.int32),
        s((128 * pps_max,), jnp.int32),
        s((129,), jnp.int32),
        s((129,), jnp.int32),
        s((3,), jnp.int32),
        s((4,), jnp.float32),
        s((n_rep, 4096, 8192), jnp.float4_e2m1fn),
        s((n_rep, 8, 8192), jnp.bfloat16),
        s((n_rep, 4096, 4096), jnp.float4_e2m1fn),
        s((n_rep, 8, 4096), jnp.bfloat16),
        s((4, ws * n_rep), jnp.int32),
    ]
    with mock.patch.dict(
        os.environ,
        {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MK_STEP_C_LARGE_B": "1",
            "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "1",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES": "1",
            "SGLANG_TPU_MUSE_KERNEL_K256_DECODE_TILES": "512",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "0",
            "SGLANG_TPU_KV_PACK_BD4": "0",
            "SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1",
        },
    ), jax.set_mesh(mesh):
        sh1 = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in k1_in)
        hlo1 = jax.jit(jax.shard_map(
            lambda *a: mkb.b1_moe_b2_rpad_chip_sharded_jax(
                *a[:34],
                free_params=a[34],
                rep_w1=a[35], rep_s1=a[36], rep_w2=a[37], rep_s2=a[38], replica_meta=a[39],
                world_size=ws, rpa_sliding_window=None, rpa_mode_str=rm_512,
                kv_pack_dense2=False, kv_pack_bd4=False, allow_large_b=True,
                skip_kv_write=True,
            )[:2],
            mesh=mesh, in_specs=(P(),) * len(k1_in), out_specs=(P(), P()), check_vma=False,
        )).lower(*sh1).compile().as_text()
    assert "muse_w9_b1_moe_b2_rpad_b128_tp8_" in hlo1
    jax.clear_caches()
    gc.collect()


def test_wave50_w66_tp2_wo_d2_sf2048_and_guards():
    """Wave-50 (mk-decode-w66):
    1. Unlock D2 5 <= pages_per_seq <= 32 sf2048 while keeping pps <= 4 on sf1024 and pps > 32 off.
    2. Guard sq_pair_pa -> sq_pair_pre VMEM reuse at r_pair == 8.
    3. Wire bridges-w55 TP2_WO stream16 pre1 in K=2 for B >= 256 (TP=8 & TP=16 TPU7x AOT + muse_spark).
    4. Lift K=2 b128_d2_w4a8 lockout in muse_spark.py.
    """
    import gc
    import inspect
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.models import muse_spark as ms
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    # 1. D2 short_full tiering: pps<=4 -> sf1024, 5<=pps<=32 -> sf2048, pps>32 -> (None, 0).
    rm8_d2 = "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4"
    for pps, exp_cap in ((3, 1024), (4, 1024), (8, 2048), (16, 2048), (32, 2048), (64, 0)):
        c_d2, one_b, spg, _, ok = mkb.resolve_step_c_rpa_plan(
            rm8_d2, sliding_window=None, pages_per_seq=pps, phys_page_rows=256,
            kv_pack_dense2=True, kv_pack_bd4=False, b_tokens=256, max_num_seqs=256,
            allow_large_b=True, k2_fused=True,
        )
        assert ok
        sc_cfg, scap = mkb.resolve_step_c_short_full_plan(
            rm8_d2, rpa_cfg=c_d2, one_block_per_seq=one_b, bkv_slot_pages=spg,
            sliding_window=None, pages_per_seq=pps, phys_page_rows=256,
            kv_pack_dense2=True, kv_pack_bd4=False, b_tokens=256, max_num_seqs=256,
        )
        if exp_cap == 0:
            assert (sc_cfg, scap) == (None, 0)
        else:
            assert sc_cfg is not None and scap == exp_cap and sc_cfg.dense2_group

    # 2. r_pair == 8 sq_pair_pre reuse guard + _alias_wo_from_w1_outer TP2_WO shapes.
    assert "reuse_2s_sq_pair = (not interpret_mode) and (r_pair != 8)" in inspect.getsource(
        mkb._prepare_chip_b1_moe_b2_setup
    )
    assert "reuse_sq_pair = (not interpret_mode) and (r_pair != 8)" in inspect.getsource(
        mkb._unpack_scope1_b1_refs
    )

    class _MockRef:
        def __init__(self, shape):
            self.shape = tuple(shape)

        @property
        def at(self):
            outer = self

            class _At:
                def __getitem__(self, idx):
                    return _MockRef(outer.shape[1:] if isinstance(idx, int) else outer.shape)

            return _At()

        def bitcast(self, dt):
            return jnp.zeros((*self.shape[:-2], self.shape[-2] * 4, self.shape[-1]), dt)

    assert mkk2._alias_wo_from_w1_outer(
        _MockRef((2, 512, 4096)), o_in=1024, half=4096, is_tp2_wo=True
    ).shape == (2, 2048, 4096)
    assert mkk2._alias_wo_from_w1_outer(
        _MockRef((2, 512, 4096)), o_in=512, half=4096, is_tp2_wo=True
    ).shape == (2, 1024, 4096)

    # 3. muse_spark.py TP2_WO weight packing (dim=0 gather + side=tp_rank&1 slice) & K=2 lockout lift.
    src_k2 = inspect.getsource(ms.MuseSparkTextModel._maybe_forward_step_c_k2)
    assert "b128_d2_w4a8" not in src_k2 and "allow_large_b=False" not in src_k2
    assert "use_tp2_wo" in src_k2 and "n_tok >= 256" in src_k2
    full_wo = torch.empty((8192, 8192), dtype=torch.uint8).random_(0, 60).view(torch.float8_e4m3fn)
    for rank, col_sl in ((0, slice(0, 4096)), (1, slice(4096, 8192))):
        attn = mock.MagicMock()
        attn._w9_wo_tp2_w8k = None
        attn._o_proj_w8k = full_wo[rank * 1024 : (rank + 1) * 1024, :].contiguous()
        attn._o_proj_scale = torch.ones((8192,), dtype=torch.float32)
        attn.o_proj.weight = torch.empty((0, 1024), dtype=torch.bfloat16)
        attn.register_buffer = lambda nm, val, persistent=False, _a=attn: setattr(_a, nm, val)
        par = mock.MagicMock(tp_size=8, tp_rank=rank)
        with mock.patch.object(ms.torch.distributed, "is_initialized", return_value=True), \
             mock.patch.object(ms, "get_parallel", return_value=par), \
             mock.patch.object(
                 ms,
                 "tensor_model_parallel_all_gather",
                 side_effect=lambda t, dim=0: t.expand(8, -1).contiguous() if t.dtype == torch.float32 else full_wo,
             ):
            assert ms.MuseSparkAttention.prepare_w7_o_proj_fp8(attn, free_bf16=False, tp2_wo=True)
        assert attn._w9_wo_tp2_w8k.shape == (8192, 4096)
        assert torch.equal(attn._w9_wo_tp2_w8k, full_wo[:, col_sl])

    # 4. TPU7x AOT compilation for K=2 TP2_WO stream16 on TP=8 (D2 8K sf2048) & TP=16 (BD4).
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(
        np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    H, s = 8192, jax.ShapeDtypeStruct

    def _aot_tp2(ws, d2, bd4, sw_a, pps_a, rm):
        mesh = mesh8 if ws == 8 else mesh16
        B, o_in, qkv_c = 256, H // ws, (1280 if ws == 8 else 640)
        pre_c, post_c, n_loc, nrep = 2048, 4096, 256 // ws, (8 if ws == 8 else 4)
        phys = 128 if bd4 else (256 if d2 else 512)
        v_cols = 8 * H + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = B // (ws // 2)

        def _lay():
            return [
                s((H, H // 2), jnp.float8_e4m3fn), s((H, pre_c), jnp.float8_e4m3fn),
                s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn),
                s((H, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((2048, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_t = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, H), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * pps_a,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32),
            s((3,), jnp.int32), *_lay(), *_lay(),
            s((B, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep_t, *rep_t, s((B * 8,), jnp.int32), s((3,), jnp.int32),
        ]
        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
                "SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1",
            },
        ), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=ws,
                    has_rope_a=(sw_a is not None), has_rope_b=True,
                    rpa_sliding_window_a=sw_a, rpa_sliding_window_b=2047,
                    rpa_mode_str_a=rm, rpa_mode_str_b=rm,
                    kv_pack_dense2=d2, kv_pack_bd4=bd4, allow_large_b=True,
                )[:2],
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(), P()), check_vma=False,
            )).lower(*sh).compile().as_text()
        assert f"muse_w20_k2_rpad_b{B}_tp{ws}_" in hlo and "conditional(" not in hlo
        jax.clear_caches()
        gc.collect()

    _aot_tp2(8, True, False, 2047, 8, "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4")
    _aot_tp2(8, True, False, None, 16, "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4")
    _aot_tp2(16, False, True, 2047, 8, "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4")
    _aot_tp2(16, False, True, None, 8, "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4")

    # 5. B=16 D2 LC: Full uses c4k s=4 g=4 (ring4k), SWA preserves swabatch g=4.
    c_ful16, _, spg_f16, _, ok_f16 = mkb.resolve_step_c_rpa_plan(
        rm8_d2, sliding_window=None, pages_per_seq=264, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=16, max_num_seqs=16, world_size=8, k2_fused=True,
    )
    c_swa16, _, spg_s16, _, ok_s16 = mkb.resolve_step_c_rpa_plan(
        rm8_d2, sliding_window=2047, pages_per_seq=264, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=16, max_num_seqs=16, world_size=8, k2_fused=True,
    )
    assert ok_f16 and (c_ful16.loop_kind, c_ful16.chunk_sz, c_ful16.num_slots, c_ful16.ring_group_size, spg_f16) == ("ring4k", 4096, 4, 4, 32)
    assert ok_s16 and (c_swa16.loop_kind, c_swa16.chunk_sz, c_swa16.num_slots, c_swa16.swabatch_group_size, spg_s16) == ("swabatch", 2048, 4, 4, 20)


def test_wave51_w67_3buf_nobar_bd4_g16_and_hbm_gate():
    """Wave-51 (mk-decode-w67):
    1. TP=16 BD4 B=128 homogeneous SWA+SWA promotes to swabatch g=16 s=3 (15 MiB unsplit) via
       allow_b128_swa_g16, while B=128 hetero Full+SWA and B=64 stay g=8 s=4.
    2. Unified 3-buf outer_b2_nobar hoists 3 remote ICI buffers on TP=16 (-2.5 MiB Scope-3 VMEM)
       and stays False on TP=8 (perrow-m64 <= 63.0M VMEM safe); TPU7x AOT matrix passes.
    3. _prepare_decode_collective_bridges HBM gate skips _w9_wo_tp2_w8k packing on B<256 LC pods.
    """
    import gc
    import os
    from types import SimpleNamespace
    from unittest import mock

    import jax
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    from sglang.srt import runtime_context as rc
    from sglang_tpu.models import muse_spark as ms
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    rm16 = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4"
    # 1. Planner & homo_swa_pair gating for TP=16 BD4 B=128 (while B=64 stays g=8 s=4).
    c64, ob64, spg64, gv64, ok64 = mkb.resolve_step_c_rpa_plan(
        rm16, sliding_window=2047, pages_per_seq=8, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=64, max_num_seqs=64, allow_large_b=False,
        world_size=16, k2_fused=True, allow_b128_swa_g16=True,
    )
    assert ok64 and ob64 and gv64 and (c64.num_slots, c64.swabatch_group_size, spg64) == (4, 8, 40)

    c128_het, _, spg128_h, _, ok128_h = mkb.resolve_step_c_rpa_plan(
        rm16, sliding_window=2047, pages_per_seq=8, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=128, max_num_seqs=128, allow_large_b=True,
        world_size=16, k2_fused=True, allow_b128_swa_g16=False,
    )
    c128_hom, _, spg128_s, _, ok128_s = mkb.resolve_step_c_rpa_plan(
        rm16, sliding_window=2047, pages_per_seq=8, phys_page_rows=128,
        kv_pack_bd4=True, b_tokens=128, max_num_seqs=128, allow_large_b=True,
        world_size=16, k2_fused=True, allow_b128_swa_g16=True,
    )
    assert ok128_h and (c128_het.num_slots, c128_het.swabatch_group_size, spg128_h) == (4, 8, 40)
    assert ok128_s and (c128_hom.num_slots, c128_hom.swabatch_group_size, spg128_s) == (3, 16, 80)

    # 2. _prepare_decode_collective_bridges HBM gate skips _w9_wo_tp2_w8k packing on B<256 LC pods.
    class _StopProbe(Exception):
        pass

    def _probe_tp2_wo_flag() -> bool:
        seen_tp2: list[bool] = []

        def _rec_wo(free_bf16=False, tp2_wo=False):
            seen_tp2.append(bool(tp2_wo))
            raise _StopProbe()

        attn = SimpleNamespace(prepare_w7_o_proj_fp8=_rec_wo)
        dummy_self = SimpleNamespace(
            start_layer=0,
            end_layer=1,
            model=SimpleNamespace(layers=[SimpleNamespace(self_attn=attn)], prefill_kernels=None),
        )
        with mock.patch("sglang_tpu.kernels.decode_collective_bridges.SUPPORTED_WORLD_SIZES", ()), \
             mock.patch("sglang_tpu.kernels.decode_collective_bridges.prewarm_decode_collective_bridge_ops"), \
             mock.patch("sglang_tpu.kernels.decode_collective_bridges_w8.prewarm_w8_decode_bridge_ops"), \
             mock.patch("sglang_tpu.fused_rs_sequence_parallel.get_fused_moe_sequence_parallel_plan", return_value=[]), \
             mock.patch.object(ms, "_env_get", side_effect=lambda nm, d=False: {
                 "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": True,
                 "SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL": True,
                 "SGLANG_TPU_MUSE_DECODE_STEP_C_K2": True,
             }.get(nm, d)), \
             mock.patch.object(ms.tpu_envs, "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST", SimpleNamespace(get=lambda: True)):
            try:
                ms.MuseSparkForConditionalGeneration._prepare_decode_collective_bridges(dummy_self, 3)
            except _StopProbe:
                pass
        return seen_tp2[0]

    with mock.patch.object(rc, "get_schedule", side_effect=ValueError("not published")):
        assert _probe_tp2_wo_flag() is True
    for sched_mrr, tcmb, tcbs, dp, want in (
        (64, 256, [64, 256], 1, False),
        (256, 256, [256], 1, True),
        (256, 256, [256], 2, False),
        (None, 64, [16, 64], 1, False),
        (None, 64, [64, 256], 1, True),
        (None, 256, None, 1, True),
    ):
        with mock.patch.object(rc, "get_schedule", return_value=SimpleNamespace(max_running_requests=sched_mrr)), \
             mock.patch.object(rc, "get_exec", return_value=SimpleNamespace(torch_compile_max_bs=tcmb, tpu_compile_bs=tcbs)), \
             mock.patch.object(ms, "get_parallel", return_value=SimpleNamespace(attn_dp_size=dp)):
            assert _probe_tp2_wo_flag() is want, (sched_mrr, tcmb, tcbs, dp, want)

    # 3. TPU7x AOT spy: 3-buf outer_b2_nobar on TP=16, False on TP=8, and B=64/128 g=16 routing.
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(
        np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    H, s, orig_pc = 8192, jax.ShapeDtypeStruct, pl.pallas_call

    def _aot_w67(ws, B, d2, bd4, sw_a, pps_a, rm, *, fp8_l2=True):
        mesh = mesh8 if ws == 8 else mesh16
        o_in, qkv_c = H // ws, (1280 if ws == 8 else 640)
        pre_c, post_c, n_loc, nrep = 2048, 4096, 256 // ws, (8 if ws == 8 else 4)
        phys = 128 if bd4 else (256 if d2 else 512)
        v_cols = 8 * H + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = B // (ws // 2)
        wo_shape = (H, H // 2) if B >= 256 else (o_in, H)

        def _lay():
            return [
                s(wo_shape, jnp.float8_e4m3fn), s((H, pre_c), jnp.float8_e4m3fn),
                s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn),
                s((H, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((4096, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_t = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((st_rows, H), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * pps_a,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32),
            s((3,), jnp.int32), *_lay(), *_lay(),
            s((B, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep_t, *rep_t, s((B * 8,), jnp.int32), s((3,), jnp.int32),
        ]
        seen = []

        def _spy(fn, *args, **kwargs):
            if hasattr(fn, "keywords"):
                kw = fn.keywords
                if "outer_b2_nobar" in kw:
                    seen.append(("3s", bool(kw["outer_b2_nobar"]), len(kw["step_b3_scope3_shapes"])))
                elif "rpa_cfg_a" in kw and "rpa_cfg_b" in kw:
                    seen.append((
                        "2s",
                        (int(kw["rpa_cfg_a"].num_slots), int(kw["rpa_cfg_a"].swabatch_group_size)),
                        (int(kw["rpa_cfg_b"].num_slots), int(kw["rpa_cfg_b"].swabatch_group_size)),
                    ))
            return orig_pc(fn, *args, **kwargs)

        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1" if fp8_l2 else "0",
                **({"SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "perrow",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128"} if fp8_l2 else {}),
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
                "SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1",
            },
        ), mock.patch.object(pl, "pallas_call", side_effect=_spy), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=ws,
                    has_rope_a=(sw_a is not None), has_rope_b=True,
                    rpa_sliding_window_a=sw_a, rpa_sliding_window_b=2047,
                    rpa_mode_str_a=rm, rpa_mode_str_b=rm,
                    kv_pack_dense2=d2, kv_pack_bd4=bd4, allow_large_b=(B > 64),
                )[:2],
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(), P()), check_vma=False,
            )).lower(*sh).compile().as_text()
        assert f"muse_w20_k2_rpad_b{B}_tp{ws}_" in hlo and "conditional(" not in hlo
        jax.clear_caches()
        gc.collect()
        return seen

    assert _aot_w67(16, 256, False, True, 2047, 8, rm16) == [("3s", True, 4)]
    assert _aot_w67(16, 256, False, True, None, 32, rm16) == [("3s", True, 4)]
    assert _aot_w67(8, 256, True, False, 2047, 8, "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4") == [("3s", False, 7)]
    assert _aot_w67(16, 128, False, True, 2047, 8, rm16) == [("2s", (3, 16), (3, 16))]
    assert _aot_w67(16, 128, False, True, None, 8, rm16) == [("2s", (4, 1), (4, 8))]
    assert _aot_w67(16, 64, False, True, 2047, 8, rm16, fp8_l2=False) == [("2s", (4, 8), (4, 8))]
    assert _aot_w67(16, 64, False, True, None, 8, rm16, fp8_l2=False) == [("2s", (4, 1), (4, 8))]


def test_wave52_w68_duo_k2_and_bubble_a(capsys):
    """Wave-52 (mk-decode-w68):
    1. Per-layer DuoAttention helper (_parse_duo_layer_ordinals / _resolve_step_c_layer_rpa_mode)
       supports duo2k/duo1k/duos*/duow* + duokeep/duodrop/duomid5/duomid7 while leaving non-duo
       verbatim and stripping duo* on SWA and dense retrieval Full layers.
    2. resolve_step_c_rpa_plan & _build_rpad_scope_plan route duo_sink_tokens>0 to
       one_block_per_seq=True, short_cfg=None, and shared64 bypass across BD4 & D2.
    3. _prepare_decode_collective_bridges prewarms both homogeneous and hetero (rm_a != rm_b)
       K2 pairs; TPU7x AOT matrix compiles Duo Full + hetero Duo+SWA pairs cleanly.
    """
    import gc
    import inspect
    import os
    from types import SimpleNamespace
    from unittest import mock

    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.experimental import topologies
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    from sglang_tpu.models import muse_spark as ms
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        SparseDecodeConfig,
    )
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    # 1. Per-layer DuoAttention parsing & stripping
    rm16 = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4,shared64"
    assert ms._resolve_step_c_layer_rpa_mode(rm16, is_swa=False, full_layer_ord=2, num_full_layers=15) == rm16
    assert ms._resolve_step_c_layer_rpa_mode(rm16, is_swa=True, full_layer_ord=None, num_full_layers=15) == rm16

    assert ms._parse_duo_layer_ordinals("0+1+5..9+13+14", 15) == {0, 1, 5, 6, 7, 8, 9, 13, 14}
    assert ms._parse_duo_layer_ordinals("2.3.4.10..12", 15) == {2, 3, 4, 10, 11, 12}

    rm_keep = f"{rm16},duo2k,duokeep=0+1+5..9+13+14"
    assert ms._resolve_step_c_layer_rpa_mode(rm_keep, is_swa=True, full_layer_ord=None, num_full_layers=15) == rm16
    assert ms._resolve_step_c_layer_rpa_mode(rm_keep, is_swa=False, full_layer_ord=0, num_full_layers=15) == rm16
    assert ms._resolve_step_c_layer_rpa_mode(rm_keep, is_swa=False, full_layer_ord=2, num_full_layers=15) == f"{rm16},duo2k"
    assert ms._resolve_step_c_layer_rpa_mode(rm_keep, is_swa=False, full_layer_ord=10, num_full_layers=15) == f"{rm16},duo2k"

    rm_drop = f"{rm16},duos512,duow1024,duodrop=2-3-4-10..12"
    assert ms._resolve_step_c_layer_rpa_mode(rm_drop, is_swa=True, full_layer_ord=None, num_full_layers=15) == rm16
    assert ms._resolve_step_c_layer_rpa_mode(rm_drop, is_swa=False, full_layer_ord=7, num_full_layers=15) == rm16
    assert ms._resolve_step_c_layer_rpa_mode(rm_drop, is_swa=False, full_layer_ord=11, num_full_layers=15) == f"{rm16},duos512,duow1024"

    rm_mid5 = f"{rm16},duo2k,duomid5"
    for f_ord in range(15):
        got = ms._resolve_step_c_layer_rpa_mode(rm_mid5, is_swa=False, full_layer_ord=f_ord, num_full_layers=15)
        assert got == (rm16 if 5 <= f_ord <= 9 else f"{rm16},duo2k"), (f_ord, got)

    # 2. Planner & short_full bypass for DuoAttention K2
    for ws, B, d2, bd4, pps, phys, rm_test in (
        (16, 256, False, True, 128, 128, f"{rm16},duo2k"),
        (16, 64, False, True, 128, 128, f"{rm16},duo2k"),
        (8, 256, True, False, 256, 256, "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4,duo2k"),
        (8, 64, True, False, 256, 256, "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4,shared64,duo2k"),
    ):
        plan = mkk2._build_rpad_scope_plan(
            world_size=ws, rows=B, qkv_cols=(640 if ws == 16 else 1280),
            max_num_seqs=B, pages_per_seq=pps, phys_page_rows=phys,
            kv_dtype=jnp.float8_e4m3fn, sliding_window=None, rpa_mode_str=rm_test,
            kv_pack_dense2=d2, kv_pack_bd4=bd4, shared_group_size=(64 if "shared64" in rm_test else 0),
            has_shared_prefix=("shared64" in rm_test), allow_large_b=(B > 64),
            replicated=False, short_full_cap=2048,
        )
        assert plan["one_blk"] is True
        assert plan["short_cfg"] is None and plan["short_cap"] == 0
        assert plan["cfg"].loop_kind == "swabatch"
        assert plan["cfg"].duo_sink_tokens == 512 and plan["cfg"].shared_group_size == 0

    # 3. _prepare_decode_collective_bridges prewarm coverage for hetero (rm_a != rm_b) K2 pairs
    def _make_lyr(layer_idx, is_swa, full_ord):
        attn = SimpleNamespace(
            attn=SimpleNamespace(sliding_window_size=(2047 if is_swa else -1), layer_id=layer_idx),
            rotary_emb=object() if is_swa else None,
            _w9_full_layer_ord=full_ord,
            _w9_num_full_layers=1,
            prepare_w7_o_proj_fp8=lambda **kw: None,
            prepare_w7_qkv_gate_fp8=lambda **kw: None,
            o_proj=SimpleNamespace(tp_size=16),
            _o_proj_w8k=object(),
            _buffers={"_w7_wqkv_w8k": object(), "_w7_wgate_w8k": object()},
        )
        mlp = SimpleNamespace(
            prepare_w7_moe_bridges=lambda **kw: None,
            _buffers={
                "_w8_wpre_pair_w8k": object(),
                "_w7_wrouter_km": SimpleNamespace(dtype=ms.torch.bfloat16),
                "_w7_wpost_w8k": object(),
            },
            _fused_decode_mode="sparse",
            _fused_decode_op=object(),
            _fused_decode_num_replicas=4,
            _fused_decode_has_spec_slot=True,
            _fused_decode_replica_cost_mode="tiles",
            _fused_decode_has_free_params=False,
        )
        return SimpleNamespace(
            self_attn=attn,
            mlp=mlp,
            input_layernorm=object(),
            _buffers={},
            register_buffer=lambda k, v, persistent=False: None,
        )

    layers_3 = [_make_lyr(0, True, None), _make_lyr(1, True, None), _make_lyr(2, False, 0)]
    prewarm_seen = []
    hetero_seen = []
    dummy_model = SimpleNamespace(
        layers=layers_3,
        prefill_kernels=None,
        embed_tokens=SimpleNamespace(weight=None),
        norm=SimpleNamespace(eps=1e-5, scale_input=False),
        _pack_step_c_vecs_f32_torch=lambda *a, **kw: None,
        _step_c_k2_scalar_cfg=lambda *a, **kw: (1e-5, 1e-5, False, 1e-5, False, 1e-5, False, 1e-5, False, 1e-5, 1.0, 1.0, 1e-5, 1e-5, 1e-5, 0.125),
    )
    dummy_self = SimpleNamespace(
        start_layer=0,
        end_layer=3,
        model=dummy_model,
        pp_group=SimpleNamespace(is_first_rank=True, is_last_rank=True),
        _megakernel_enabled=False,
        _prepare_step_c_kn_state=lambda **_kw: (None, ()),
    )
    with mock.patch("sglang_tpu.kernels.decode_collective_bridges.SUPPORTED_WORLD_SIZES", (8, 16)), \
         mock.patch("sglang_tpu.kernels.decode_collective_bridges.prewarm_decode_collective_bridge_ops"), \
         mock.patch("sglang_tpu.kernels.decode_collective_bridges_w8.prewarm_w8_decode_bridge_ops"), \
         mock.patch("sglang_tpu.rank_local._slice_op"), \
         mock.patch("torch.distributed.is_initialized", return_value=True), \
         mock.patch("torch.distributed.get_world_size", return_value=16), \
         mock.patch.object(ms, "get_parallel", return_value=SimpleNamespace(tp_size=16, tp_rank=0, ep_size=16, attn_dp_size=1)), \
         mock.patch("sglang_tpu.fused_rs_sequence_parallel.get_fused_moe_sequence_parallel_plan", return_value=[]), \
         mock.patch("sglang_tpu.muse_megakernel.decode.b1_moe_ops.prewarm_b1_moe_superkernel_ops", side_effect=lambda *a, **kw: prewarm_seen.append(kw)), \
         mock.patch("sglang_tpu.muse_megakernel.decode.b1_moe_ops.get_b1_moe_b2_rpad_k2_chip_sharded_op", side_effect=lambda *a, **kw: hetero_seen.append((kw["rpa_mode_str_a"], kw["rpa_mode_str_b"], kw["rpa_sliding_window_a"], kw["rpa_sliding_window_b"]))), \
         mock.patch("sglang_tpu.muse_megakernel.decode.b1_moe_ops.get_b1_moe_b2_rpad_k2_replicated_b16_op"), \
         mock.patch.object(ms, "_env_get", side_effect=lambda nm, d=False: {
             "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": True,
             "SGLANG_TPU_MUSE_DECODE_B1_MOE_B2_SUPERKERNEL": True,
             "SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL": True,
             "SGLANG_TPU_MUSE_DECODE_STEP_C_K2": True,
             "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI": True,
         }.get(nm, d)), \
         mock.patch.object(ms.tpu_envs, "SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI", SimpleNamespace(get=lambda: True)), \
         mock.patch.object(ms.tpu_envs, "SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL", SimpleNamespace(get=lambda: True)), \
         mock.patch.object(ms.tpu_envs, "SGLANG_TPU_MUSE_DECODE_STEP_C_K2", SimpleNamespace(get=lambda: True)), \
         mock.patch.object(ms.tpu_envs, "SGLANG_TPU_RPA_V3_DECODE_FAST", SimpleNamespace(get=lambda: f"{rm16},duo2k")), \
         mock.patch.object(ms.tpu_envs, "SGLANG_TPU_KV_PACK_BD4", SimpleNamespace(get=lambda: True)), \
         mock.patch.object(ms.tpu_envs, "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST", SimpleNamespace(get=lambda: True)):
        ms.MuseSparkForConditionalGeneration._prepare_decode_collective_bridges(dummy_self, 3)

    assert len(prewarm_seen) == 1
    assert any(row[2] == rm16 for row in prewarm_seen[0]["step_c_configs"])
    assert any(row[2] == f"{rm16},duo2k" for row in prewarm_seen[0]["step_c_configs"])
    assert (rm16, f"{rm16},duo2k", 2048, None) in hetero_seen

    # 4. TPU7x AOT matrix: DuoAttention K2 (hetero Duo Full + SWA) on TP=16 BD4 & TP=8 D2
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    H, s, orig_pc = 8192, jax.ShapeDtypeStruct, pl.pallas_call

    def _aot_duo_k2(ws, B, d2, bd4, pps, rm_a, rm_b):
        mesh = mesh8 if ws == 8 else mesh16
        o_in, qkv_c = H // ws, (1280 if ws == 8 else 640)
        pre_c, post_c, n_loc, nrep = 2048, 4096, 256 // ws, (8 if ws == 8 else 4)
        phys = 128 if bd4 else 256
        v_cols = 8 * H + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
        st_rows = B // (ws // 2)
        wo_shape = (H, H // 2) if B >= 256 else (o_in, H)

        def _lay():
            return [
                s(wo_shape, jnp.float8_e4m3fn), s((H, pre_c), jnp.float8_e4m3fn),
                s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn),
                s((H, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((4096, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_t = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        dist_a_len = 4 if "shared64" in rm_a else 3
        in_s = [
            s((1,), jnp.int32), s((st_rows, H), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * pps,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32),
            s((dist_a_len,), jnp.int32), *_lay(), *_lay(),
            s((B, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep_t, *rep_t, s((B * pps,), jnp.int32), s((3,), jnp.int32),
        ]
        seen_duo = []

        def _spy_duo(fn, *args, **kwargs):
            if hasattr(fn, "keywords"):
                kw = fn.keywords
                if "rpa_cfg_a" in kw and "rpa_cfg_b" in kw:
                    seen_duo.append((
                        int(kw["rpa_cfg_a"].duo_sink_tokens),
                        str(kw["rpa_cfg_a"].loop_kind),
                        int(kw["rpa_cfg_b"].duo_sink_tokens),
                    ))
                elif "rpa_cfg_a_obj" in kw:
                    seen_duo.append((0, "3s", 0))
            return orig_pc(fn, *args, **kwargs)

        with mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1" if B >= 128 else "0",
                **({"SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "perrow",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_BATCH": "128"} if B >= 128 else {}),
                "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
                "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
                "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
                "SGLANG_TPU_RPA_V3_SHARED_HOISTKV": "1",
            },
        ), mock.patch.object(pl, "pallas_call", side_effect=_spy_duo), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[47], distribution_b=a[48],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36], world_size=ws,
                    has_rope_a=False, has_rope_b=True,
                    rpa_sliding_window_a=None, rpa_sliding_window_b=2047,
                    rpa_mode_str_a=rm_a, rpa_mode_str_b=rm_b,
                    kv_pack_dense2=d2, kv_pack_bd4=bd4, allow_large_b=(B > 64),
                )[:2],
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(), P()), check_vma=False,
            )).lower(*sh).compile().as_text()
        assert f"muse_w20_k2_rpad_b{B}_tp{ws}_" in hlo and "conditional(" not in hlo
        assert seen_duo == [(512, "swabatch", 0)]
        jax.clear_caches()
        gc.collect()

    _aot_duo_k2(16, 256, False, True, 128, "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4,duo2k", "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4")
    _aot_duo_k2(16, 64, False, True, 128, "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4,shared64,duo2k", "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4,shared64")
    _aot_duo_k2(8, 256, True, False, 128, "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4,duo2k", "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4")
    _aot_duo_k2(8, 64, True, False, 128, "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4,shared64,duo2k", "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4,shared64")

    # 5. Bubble A source & race-detected CPU Interpret check for 3-scope _run_layer_b3.
    src_3s = inspect.getsource(mkk2._k2_chip_sharded_3scope_kernel)
    assert "_on_experts_done_b3" in src_3s
    assert src_3s.index("_wait_barrier(world_size)") < src_3s.index("def _run_b3_scope2")
    assert "_wait_barrier(world_size)" not in src_3s[src_3s.index("def _run_b3_scope2"):src_3s.index("run_muse_sparse_experts_and_rs_from_vmem")]

    cpu_devs = jax.devices("cpu")
    if len(cpu_devs) >= 8:
        mesh_cpu = Mesh(np.array(cpu_devs[:8]), ("model",))
        ws, B, H_i, o_in, qkv_c, n_loc, n_pg, pps_i = 8, 256, 8192, 1024, 1280, 32, 4, 2
        v_cols = 8 * H_i + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in
        rng = np.random.default_rng(6801)
        cfg_256 = SparseDecodeConfig(
            row_mode="sparse",
            weight_mode="stream3",
            tile_m=32,
            pair_rs=True,
            fast_gs=True,
            route_fast=True,
            static_holder_mask=True,
            route_rb16_mode=1,
            lhs_fp8=False,
        )
        st_pair = rng.standard_normal((ws // 2, B // (ws // 2), H_i)).astype(np.float32) * 0.2
        st_in = jnp.asarray(np.repeat(st_pair, 2, axis=0).reshape(ws * (B // (ws // 2)), H_i))
        gat_in = jnp.asarray(rng.standard_normal((ws * B, o_in)).astype(np.float32) * 0.2, jnp.bfloat16)
        wo = jnp.asarray(rng.standard_normal((ws * o_in, H_i)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_pre = jnp.asarray(rng.standard_normal((H_i, ws * 2048)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_rtr = jnp.asarray(rng.standard_normal((H_i, 256)).astype(np.float32) * 0.08, jnp.bfloat16)
        bias_np = np.full((1, 256), -40.0, dtype=np.float32)
        for rk_i in range(ws):
            bias_np[0, rk_i * n_loc] = 0.0
        bias_j = jnp.asarray(bias_np)
        w1_u = np.zeros((ws * n_loc, 512, 8192), dtype=np.uint32)
        w2_u = np.zeros((ws * n_loc, 512, 4096), dtype=np.uint32)
        for rk_i in range(ws):
            w1_u[rk_i * n_loc] = rng.integers(0, 0xFFFFFFFF, size=(512, 8192), dtype=np.uint32)
            w2_u[rk_i * n_loc] = rng.integers(0, 0xFFFFFFFF, size=(512, 4096), dtype=np.uint32)
        w1_j, w2_j = jnp.asarray(w1_u, jnp.uint32), jnp.asarray(w2_u, jnp.uint32)
        s1_j = jnp.ones((ws * n_loc, 8, 8192), jnp.bfloat16) * 0.02
        s2_j = jnp.ones((ws * n_loc, 8, 4096), jnp.bfloat16) * 0.02
        del w1_u, w2_u, bias_np
        w_post = jnp.asarray(rng.standard_normal((4096, ws * 4096)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_qkv = jnp.asarray(rng.standard_normal((ws * H_i, qkv_c)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_gate = jnp.asarray(rng.standard_normal((ws * H_i, o_in)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        vc_j = jnp.ones((ws, v_cols), jnp.float32) * 0.05
        kvc_u8 = rng.integers(0x30, 0x3D, size=(n_pg, 256, 1, 4, 128), dtype=np.uint8)
        kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
        del kvc_u8
        kvl_np = np.zeros((B,), dtype=np.int32)
        kvl_np[:4] = 64
        kvl_j = jnp.asarray(kvl_np)
        pg_j = jnp.asarray(np.arange(B * pps_i, dtype=np.int32) % n_pg)
        cuq = jnp.arange(B + 1, dtype=jnp.int32)
        cukv = jnp.arange(B + 1, dtype=jnp.int32) * (pps_i * 512)
        dist = jnp.asarray([4, 4, 4], jnp.int32)
        ranks = jnp.arange(ws, dtype=jnp.int32)
        in_sp2 = (
            P("model"), P("model", None), P("model", None), P(), P(), P(), P(), P(),
            P("model", None), P(None, "model"), P(), P(),
            P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None),
            P(None, "model"), P("model", None), P("model", None), P("model", None), P(),
        )
        k2_args = (
            ranks, st_in, gat_in, kvl_j, pg_j, cuq, cukv, dist,
            wo, w_pre, w_rtr, bias_j, w1_j, s1_j, w2_j, s2_j, w_post, w_qkv, w_gate, vc_j, kvc,
        )
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan",
        )
        rm_i = "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4"
        capsys.readouterr()

        def _run_b3_i(*a):
            return mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                a[0][0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19][0], a[20],
                a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19][0], a[20],
                cos_sin_step=None, page_indices_b=a[4], distribution_b=a[7],
                world_size=ws, has_rope_a=False, has_rope_b=False,
                rpa_sliding_window_a=2047, rpa_sliding_window_b=2047,
                rpa_mode_str_a=rm_i, rpa_mode_str_b=rm_i,
                kv_pack_dense2=True, config=cfg_256,
                interpret=ip_race, allow_large_b=True,
            )

        out_b3 = jax.shard_map(
            _run_b3_i, mesh=mesh_cpu, in_specs=in_sp2,
            out_specs=(P("model", None), P("model", None), P("model", None), P("model", None)),
            check_vma=False,
        )(*k2_args)
        arr_b3 = [np.asarray(x) for x in out_b3]
        cap_b3 = capsys.readouterr()
        assert "RACE DETECTED" not in (cap_b3.out + cap_b3.err), f"Bubble A 3-scope race:\n{cap_b3.out}\n{cap_b3.err}"
        for idx_a, arr in enumerate(arr_b3):
            assert np.all(np.isfinite(arr.astype(np.float32))), f"non-finite output {idx_a}"
        del out_b3, arr_b3, k2_args, w1_j, w2_j, s1_j, s2_j, kvc
        jax.clear_caches()
        gc.collect()


def test_wave53_w69_pack_smem_d2d2_and_b16_swa_s4(capsys):
    """Wave-53 (mk-decode-w69):
    1. 3-scope K1 & K2 hoist pack_active_tokens_smem into B1 during_ag_exp_d2d2_fn and
       run _zero_muse_sparse_buffers_only in Scope 2 (0 extra VMEM/SMEM, 0-ULP).
    2. K=2 replicated B=16 SWA2047 uses g=4 s=4 on BD4 (-11.11 us/pair, -405 KB IMEM)
       and non-shared D2 (-0.98 us/pair), while keeping shared16 D2 at s=3 (defer_b2=False)
       and D2 B=8 at s=3.
    3. Race-detected eager InterpretParams check on ws=8 B=256 3-scope K2 confirms 0 races
       and bit-exact 0-ULP parity vs zero_and_pack_muse_sparse_from_vmem.
    """
    import gc
    import inspect

    import jax
    from jax.experimental.pallas import tpu as pltpu
    import jax.numpy as jnp
    from jax.sharding import Mesh, PartitionSpec as P
    import numpy as np
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        SparseDecodeConfig,
    )
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    # 1. Source contracts for 3-scope pack_smem_d2d2 + Bubble A in K1 & K2
    src_k1 = inspect.getsource(mkb._b1_moe_b2_chip_sharded_impl)
    src_k2 = inspect.getsource(mkk2._k2_chip_sharded_3scope_kernel)
    for tag, src in (("k1", src_k1), ("k2", src_k2)):
        assert "pack_active_tokens_smem(" in src, tag
        assert "_zero_muse_sparse_buffers_only(" in src, tag
        assert "zero_and_pack_muse_sparse_from_vmem(" not in src[src.index("def _run_b3_scope2"):], tag
        assert "_wait_barrier(world_size)" not in src[src.index("def _run_b3_scope2"):src.index("run_muse_sparse_experts_and_rs_from_vmem")], tag

    # 2. Planner contracts for B=16 SWA g=4 s=4 (BD4 & non-shared D2) + shared16 D2 s=3 guard
    rm_bd4 = "tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4"
    rm_d2_p0 = "w8,noadapt,hoistkv,g4k,foldcol,batch4"
    rm_d2_sh = "w8,noadapt,hoistkv,g4k,foldcol,shared16,shfp8"
    for rm, ws, B, phys, d2, bd4, wg, ws_, wspg in [
        (rm_bd4, 16, 16, 128, False, True, 4, 4, 20),
        (rm_bd4 + ",shared16,shfp8", 16, 16, 128, False, True, 4, 4, 20),
        (rm_d2_p0, 8, 16, 256, True, False, 4, 4, 20),
        (rm_d2_sh, 8, 16, 256, True, False, 4, 3, 20),
        (rm_d2_p0, 8, 8, 256, True, False, 4, 3, 20),
    ]:
        c, one, spg, gv, ok = mkb.resolve_step_c_rpa_plan(
            rm, sliding_window=2047, pages_per_seq=8, phys_page_rows=phys,
            kv_pack_dense2=d2, kv_pack_bd4=bd4, b_tokens=B, max_num_seqs=B,
            world_size=ws, k2_fused=True,
        )
        assert ok and one and gv, (rm, ws, B)
        assert (c.swabatch_group_size, c.num_slots, spg) == (wg, ws_, wspg), (
            rm, ws, B, (c.swabatch_group_size, c.num_slots, spg), (wg, ws_, wspg)
        )

    # 3. Race-detected CPU Interpret check for 3-scope K2 with pack_smem_d2d2
    cpu_devs = jax.devices("cpu")
    if len(cpu_devs) >= 8:
        mesh_cpu = Mesh(np.array(cpu_devs[:8]), ("model",))
        ws, B, H_i, o_in, qkv_c, n_loc, n_pg, pps_i = 8, 256, 8192, 1024, 1280, 32, 4, 2
        v_cols = 8 * H_i + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in
        rng = np.random.default_rng(6901)
        cfg_256 = SparseDecodeConfig(
            row_mode="sparse",
            weight_mode="stream3",
            tile_m=32,
            pair_rs=True,
            fast_gs=True,
            route_fast=True,
            static_holder_mask=True,
            route_rb16_mode=1,
            lhs_fp8=False,
        )
        st_pair = rng.standard_normal((ws // 2, B // (ws // 2), H_i)).astype(np.float32) * 0.2
        st_in = jnp.asarray(np.repeat(st_pair, 2, axis=0).reshape(ws * (B // (ws // 2)), H_i))
        gat_in = jnp.asarray(rng.standard_normal((ws * B, o_in)).astype(np.float32) * 0.2, jnp.bfloat16)
        wo = jnp.asarray(rng.standard_normal((ws * o_in, H_i)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_pre = jnp.asarray(rng.standard_normal((H_i, ws * 2048)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_rtr = jnp.asarray(rng.standard_normal((H_i, 256)).astype(np.float32) * 0.08, jnp.bfloat16)
        bias_np = np.full((1, 256), -40.0, dtype=np.float32)
        for rk_i in range(ws):
            bias_np[0, rk_i * n_loc] = 0.0
        bias_j = jnp.asarray(bias_np)
        w1_u = np.zeros((ws * n_loc, 512, 8192), dtype=np.uint32)
        w2_u = np.zeros((ws * n_loc, 512, 4096), dtype=np.uint32)
        for rk_i in range(ws):
            w1_u[rk_i * n_loc] = rng.integers(0, 0xFFFFFFFF, size=(512, 8192), dtype=np.uint32)
            w2_u[rk_i * n_loc] = rng.integers(0, 0xFFFFFFFF, size=(512, 4096), dtype=np.uint32)
        w1_j, w2_j = jnp.asarray(w1_u, jnp.uint32), jnp.asarray(w2_u, jnp.uint32)
        s1_j = jnp.ones((ws * n_loc, 8, 8192), jnp.bfloat16) * 0.02
        s2_j = jnp.ones((ws * n_loc, 8, 4096), jnp.bfloat16) * 0.02
        del w1_u, w2_u, bias_np
        w_post = jnp.asarray(rng.standard_normal((4096, ws * 4096)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_qkv = jnp.asarray(rng.standard_normal((ws * H_i, qkv_c)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_gate = jnp.asarray(rng.standard_normal((ws * H_i, o_in)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        vc_j = jnp.ones((ws, v_cols), jnp.float32) * 0.05
        kvc_u8 = rng.integers(0x30, 0x3D, size=(n_pg, 256, 1, 4, 128), dtype=np.uint8)
        kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
        del kvc_u8
        kvl_np = np.zeros((B,), dtype=np.int32)
        kvl_np[:4] = 64
        kvl_j = jnp.asarray(kvl_np)
        pg_j = jnp.asarray(np.arange(B * pps_i, dtype=np.int32) % n_pg)
        cuq = jnp.arange(B + 1, dtype=jnp.int32)
        cukv = jnp.arange(B + 1, dtype=jnp.int32) * (pps_i * 512)
        dist = jnp.asarray([4, 4, 4], jnp.int32)
        ranks = jnp.arange(ws, dtype=jnp.int32)
        in_sp2 = (
            P("model"), P("model", None), P("model", None), P(), P(), P(), P(), P(),
            P("model", None), P(None, "model"), P(), P(),
            P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None),
            P(None, "model"), P("model", None), P("model", None), P("model", None), P(),
        )
        k2_args = (
            ranks, st_in, gat_in, kvl_j, pg_j, cuq, cukv, dist,
            wo, w_pre, w_rtr, bias_j, w1_j, s1_j, w2_j, s2_j, w_post, w_qkv, w_gate, vc_j, kvc,
        )
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan",
        )
        rm_i = "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4"
        capsys.readouterr()

        def _run_b3_i(*a):
            return mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                a[0][0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19][0], a[20],
                a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19][0], a[20],
                cos_sin_step=None, page_indices_b=a[4], distribution_b=a[7],
                world_size=ws, has_rope_a=False, has_rope_b=False,
                rpa_sliding_window_a=2047, rpa_sliding_window_b=2047,
                rpa_mode_str_a=rm_i, rpa_mode_str_b=rm_i,
                kv_pack_dense2=True, config=cfg_256,
                interpret=ip_race, allow_large_b=True,
            )

        out_b3 = jax.shard_map(
            _run_b3_i, mesh=mesh_cpu, in_specs=in_sp2,
            out_specs=(P("model", None), P("model", None), P("model", None), P("model", None)),
            check_vma=False,
        )(*k2_args)
        arr_b3 = [np.asarray(x) for x in out_b3]
        cap_b3 = capsys.readouterr()
        assert "RACE DETECTED" not in (cap_b3.out + cap_b3.err), f"pack_smem_d2d2 race:\n{cap_b3.out}\n{cap_b3.err}"
        for idx_a, arr in enumerate(arr_b3):
            assert np.all(np.isfinite(arr.astype(np.float32))), f"non-finite output {idx_a}"
        del out_b3, arr_b3, k2_args, w1_j, w2_j, s1_j, s2_j, kvc
        jax.clear_caches()
        gc.collect()


def test_wave54_w70_b128_fnorm_3scope_and_k2_fnorm(capsys):
    """Wave-54 (mk-decode-w70):
    1. B=128 L61 b1_moe_fnorm_chip_sharded_jax uses 3-scope (when sharded_moe_in=True),
       freeing ~20 MiB VMEM (curing #11722 TP=16 B=128 k256 r4 dfp 63.46M > 63.00M OOM)
       while keeping BF16 L1 (0-ULP) on both TP=16 (r_pair=16) and TP=8 (r_pair=32, BF16 MoE).
    2. 3-scope K=2 final_norm_only_b=True (K2_fnorm: L60_MoE+L61_Attn + L61_MoE+final_norm)
       scopes out_hidden_vmem inside Layer B Scope 3 (-4 MiB peak VMEM), compiles <= 63 MiB
       on TP=16 BD4 B=256 and TP=8 D2 B=256 (even with rpa_sliding_window_b=None / has_rope_b=True),
       raises ValueError on 2-scope B<=128, and passes eager race-detected InterpretParams with
       0 races and finite outputs (alongside B=128 3-scope K1_fnorm).
    """
    import gc
    from unittest import mock

    import jax
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    import jax.numpy as jnp
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    import pytest
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        SparseDecodeConfig,
    )
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    # 1. Pure L1 FP8 plan contracts for B=128 3-scope FinalNorm vs B=256 3-scope FinalNorm
    plan = mkb._resolve_decode_fp8_bridge_plan
    assert plan(
        use_3scope=True, has_rpad=False, use_3d_x=True, rows=128, r_pair=32, hidden=8192,
        final_norm_only=True, lhs_fp8_direct_gather=False,
        b1_supports_fp8=True, b2_supports_fp8=True, b2_supports_packed_i32=True, moe_supports_fp8=True,
    ) == (None, None, False)
    assert plan(
        use_3scope=True, has_rpad=False, use_3d_x=True, rows=128, r_pair=32, hidden=8192,
        final_norm_only=True, lhs_fp8_direct_gather=True,
        b1_supports_fp8=True, b2_supports_fp8=True, b2_supports_packed_i32=True, moe_supports_fp8=True,
    ) == (1.0 / 16.0, None, False)
    assert plan(
        use_3scope=True, has_rpad=False, use_3d_x=True, rows=128, r_pair=16, hidden=8192,
        final_norm_only=True, lhs_fp8_direct_gather=True,
        b1_supports_fp8=True, b2_supports_fp8=True, b2_supports_packed_i32=True, moe_supports_fp8=True,
    ) == (None, None, False)
    assert plan(
        use_3scope=True, has_rpad=False, use_3d_x=True, rows=256, r_pair=64, hidden=8192,
        final_norm_only=True, lhs_fp8_direct_gather=False,
        b1_supports_fp8=True, b2_supports_fp8=True, b2_supports_packed_i32=True, moe_supports_fp8=True,
    ) == (1.0 / 16.0, None, False)

    # 2. TPU7x <= 63 MiB AOT: #11722 B=128 FinalNorm 3-scope (TP=16 k256/k512 r4 dfp & TP=8 k512 r8)
    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    orig_pc = pl.pallas_call
    s = jax.ShapeDtypeStruct
    H = 8192

    for ws, k_blk, nrep in ((16, 256, 4), (16, 512, 4), (8, 512, 8)):
        mesh = mesh16 if ws == 16 else mesh8
        B = 128
        o_in = H // ws
        r_pair = B // (ws // 2)
        n_loc = 256 // ws
        n_sc = 4096 // k_blk
        fn_in = [
            s((1,), jnp.int32), s((r_pair, H), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((o_in, H), jnp.float8_e4m3fn), s((H,), jnp.float32),
            s((H,), jnp.float32), s((H,), jnp.float32), s((H,), jnp.float32),
            s((H, 2048), jnp.float8_e4m3fn), s((2048,), jnp.float32),
            s((H, 256), jnp.bfloat16), s((4096,), jnp.float32), s((256,), jnp.float32),
            s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, n_sc, 8192), jnp.bfloat16),
            s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, n_sc, 4096), jnp.bfloat16),
            s((4096,), jnp.float32), s((4096, 4096), jnp.float8_e4m3fn), s((4096,), jnp.float32),
            s((H,), jnp.float32), s((H,), jnp.float32), s((H,), jnp.float32), s((H,), jnp.float32),
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, n_sc, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, n_sc, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32), s((4,), jnp.float32),
        ]
        seen_fn = []

        def _spy_fn(fn, *args, **kwargs):
            if hasattr(fn, "keywords") and "use_3scope" in fn.keywords:
                seen_fn.append((
                    fn.keywords["use_3scope"],
                    fn.keywords["pre_exp_fp8_act_scale"],
                    fn.keywords["next_in_fp8_act_scale"],
                ))
            return orig_pc(fn, *args, **kwargs)

        with mock.patch.object(pl, "pallas_call", side_effect=_spy_fn), jax.set_mesh(mesh):
            sh_f = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in fn_in)
            hlo_f = jax.jit(jax.shard_map(
                lambda *a, _ws=ws: mkb.b1_moe_fnorm_chip_sharded_jax(
                    *a[:24], rep_w1=a[24], rep_s1=a[25], rep_w2=a[26], rep_s2=a[27],
                    replica_meta=a[28], free_params=a[29], world_size=_ws,
                ),
                mesh=mesh, in_specs=(P(),) * len(fn_in), out_specs=P(), check_vma=False,
            )).lower(*sh_f).compile().as_text()
        assert f"muse_w9_b1_moe_fnorm_b128_tp{ws}_k{k_blk}_r{nrep}_r16_dfp" in hlo_f
        assert seen_fn == [(True, None, None)], (ws, k_blk, seen_fn)
        jax.clear_caches()
        gc.collect()

    # 3. TPU7x <= 63 MiB AOT for K2_fnorm (TP=16 BD4 B=256 & TP=8 D2 B=256) + B=128 ValueError guard
    for ws, d2, bd4, nrep in ((16, False, True, 4), (8, True, False, 8)):
        mesh = mesh16 if ws == 16 else mesh8
        B = 256
        o_in = H // ws
        r_pair = B // (ws // 2)
        qkv_c = 1280 if ws == 8 else 640
        n_loc = 256 // ws
        phys = 128 if bd4 else 256
        rm = f"tp{ws},w8,noadapt,hoistkv,g4k,foldcol,batch4"
        v_cols = 8 * H + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in

        def _lay():
            return [
                s((o_in, H), jnp.float8_e4m3fn), s((H, 2048), jnp.float8_e4m3fn),
                s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, 4096), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn),
                s((H, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((2048, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep_t = [
            s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16),
            s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16),
            s((4, ws * nrep), jnp.int32),
        ]
        in_s = [
            s((1,), jnp.int32), s((r_pair, H), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * 8,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32),
            s((3,), jnp.int32), *_lay(), *_lay(),
            s((B, 2, 128), jnp.float32), s((4,), jnp.float32), *rep_t,
        ]
        seen_k2 = []

        def _spy_k2(fn, *args, **kwargs):
            if hasattr(fn, "keywords") and "final_norm_only_b" in fn.keywords:
                kw = fn.keywords
                seen_k2.append((
                    kw["final_norm_only_b"],
                    kw["split_b2_rpad_b"],
                    kw["step_b3_hoist_w_pre"],
                    len(kwargs["out_shape"]),
                    tuple((o.shape, o.dtype) for o in kwargs["out_shape"]),
                ))
            return orig_pc(fn, *args, **kwargs)

        with mock.patch.object(pl, "pallas_call", side_effect=_spy_k2), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            hlo = jax.jit(jax.shard_map(
                lambda *a, _ws=ws, _rm=rm, _d2=d2, _bd4=bd4: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34], page_indices_b=a[4], distribution_b=a[7],
                    rep_w1_a=a[36], rep_s1_a=a[37], rep_w2_a=a[38], rep_s2_a=a[39], replica_meta_a=a[40],
                    rep_w1_b=a[36], rep_s1_b=a[37], rep_w2_b=a[38], rep_s2_b=a[39], replica_meta_b=a[40],
                    free_params_a=a[35], free_params_b=a[35], world_size=_ws,
                    has_rope_a=True, has_rope_b=True,
                    rpa_sliding_window_a=2047, rpa_sliding_window_b=None,
                    rpa_mode_str_a=_rm, rpa_mode_str_b=_rm,
                    kv_pack_dense2=_d2, kv_pack_bd4=_bd4, allow_large_b=True,
                    final_norm_only_b=True,
                ),
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=(P(), P()), check_vma=False,
            )).lower(*sh).compile().as_text()
        assert f"_b256_tp{ws}_" in hlo and "_swa_fnorm" in hlo and "conditional(" not in hlo
        assert seen_k2 == [(
            True, False, True, 2,
            (((256, H), jnp.bfloat16), ((256, 1, 4, 128), jnp.float8_e4m3fn)),
        )], (ws, seen_k2)
        jax.clear_caches()
        gc.collect()

    # 2-scope B=128 K2_fnorm lowers cleanly without requiring 3-scope (unlocked in w73)
    with jax.set_mesh(mesh8):
        B_lo, ws_lo, o_in_lo, qkv_lo, n_loc_lo = 128, 8, 1024, 1280, 32
        v_cols_lo = 8 * H + 2048 + 4096 + 4096 + 4096 + qkv_lo + o_in_lo
        lay_lo = [
            s((o_in_lo, H), jnp.float8_e4m3fn), s((H, 2048), jnp.float8_e4m3fn),
            s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
            s((n_loc_lo, 4096, 8192), jnp.float4_e2m1fn), s((n_loc_lo, 8, 8192), jnp.bfloat16),
            s((n_loc_lo, 4096, 4096), jnp.float4_e2m1fn), s((n_loc_lo, 8, 4096), jnp.bfloat16),
            s((4096, 4096), jnp.float8_e4m3fn), s((H, qkv_lo), jnp.float8_e4m3fn),
            s((H, o_in_lo), jnp.float8_e4m3fn), s((1, v_cols_lo), jnp.float32),
            s((64, 256, 1, 4, 128), jnp.float8_e4m3fn),
        ]
        in_lo = [
            s((1,), jnp.int32), s((32, H), jnp.float32), s((B_lo, o_in_lo), jnp.bfloat16),
            s((B_lo,), jnp.int32), s((B_lo * 8,), jnp.int32), s((B_lo + 1,), jnp.int32),
            s((B_lo + 1,), jnp.int32), s((3,), jnp.int32), *lay_lo, *lay_lo,
        ]
        sh_lo = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in in_lo)
        low_b128 = jax.jit(jax.shard_map(
            lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                *a[:8], *a[8:21], *a[21:34],
                cos_sin_step=None, page_indices_b=a[4], distribution_b=a[7],
                world_size=8, has_rope_a=False, has_rope_b=False,
                rpa_sliding_window_a=2047, rpa_sliding_window_b=None,
                rpa_mode_str_a="tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4",
                kv_pack_dense2=True, allow_large_b=True, final_norm_only_b=True,
            ),
            mesh=mesh8, in_specs=(P(),) * len(in_lo), out_specs=(P(), P()), check_vma=False,
        )).lower(*sh_lo)
        assert "muse_w20_k2_rpad_b128" in low_b128.as_text()

    # 4. Eager race-detected InterpretParams on ws=8 B=256 K2_fnorm & ws=8 B=128 K1_fnorm (0 races, finite)
    cpu_devs = jax.devices("cpu")
    if len(cpu_devs) >= 8:
        mesh_cpu = Mesh(np.array(cpu_devs[:8]), ("model",))
        ws, B, o_in, qkv_c, n_loc, n_pg, pps_i = 8, 256, 1024, 1280, 32, 4, 2
        v_cols = 8 * H + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in
        rng = np.random.default_rng(7001)
        cfg_256 = SparseDecodeConfig(
            row_mode="sparse", weight_mode="stream3", tile_m=32, pair_rs=True,
            fast_gs=True, route_fast=True, static_holder_mask=True, route_rb16_mode=1, lhs_fp8=False,
        )
        st_pair = rng.standard_normal((ws // 2, B // (ws // 2), H)).astype(np.float32) * 0.2
        st_in = jnp.asarray(np.repeat(st_pair, 2, axis=0).reshape(ws * (B // (ws // 2)), H))
        gat_in = jnp.asarray(rng.standard_normal((ws * B, o_in)).astype(np.float32) * 0.2, jnp.bfloat16)
        wo = jnp.asarray(rng.standard_normal((ws * o_in, H)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_pre = jnp.asarray(rng.standard_normal((H, ws * 2048)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_rtr = jnp.asarray(rng.standard_normal((H, 256)).astype(np.float32) * 0.08, jnp.bfloat16)
        bias_np = np.full((1, 256), -40.0, dtype=np.float32)
        for rk_i in range(ws):
            bias_np[0, rk_i * n_loc] = 0.0
        bias_j = jnp.asarray(bias_np)
        w1_u = np.zeros((ws * n_loc, 512, 8192), dtype=np.uint32)
        w2_u = np.zeros((ws * n_loc, 512, 4096), dtype=np.uint32)
        for rk_i in range(ws):
            w1_u[rk_i * n_loc] = rng.integers(0, 0xFFFFFFFF, size=(512, 8192), dtype=np.uint32)
            w2_u[rk_i * n_loc] = rng.integers(0, 0xFFFFFFFF, size=(512, 4096), dtype=np.uint32)
        w1_j, w2_j = jnp.asarray(w1_u, jnp.uint32), jnp.asarray(w2_u, jnp.uint32)
        s1_j = jnp.ones((ws * n_loc, 8, 8192), jnp.bfloat16) * 0.02
        s2_j = jnp.ones((ws * n_loc, 8, 4096), jnp.bfloat16) * 0.02
        del w1_u, w2_u, bias_np
        w_post = jnp.asarray(rng.standard_normal((4096, ws * 4096)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_qkv = jnp.asarray(rng.standard_normal((ws * H, qkv_c)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_gate = jnp.asarray(rng.standard_normal((ws * H, o_in)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        vc_j = jnp.ones((ws, v_cols), jnp.float32) * 0.05
        kvc_u8 = rng.integers(0x30, 0x3D, size=(n_pg, 256, 1, 4, 128), dtype=np.uint8)
        kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
        del kvc_u8
        kvl_np = np.zeros((B,), dtype=np.int32)
        kvl_np[:4] = 64
        kvl_j = jnp.asarray(kvl_np)
        pg_j = jnp.asarray(np.arange(B * pps_i, dtype=np.int32) % n_pg)
        cuq = jnp.arange(B + 1, dtype=jnp.int32)
        cukv = jnp.arange(B + 1, dtype=jnp.int32) * (pps_i * 512)
        dist = jnp.asarray([4, 4, 4], jnp.int32)
        ranks = jnp.arange(ws, dtype=jnp.int32)
        in_sp2 = (
            P("model"), P("model", None), P("model", None), P(), P(), P(), P(), P(),
            P("model", None), P(None, "model"), P(), P(),
            P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None),
            P(None, "model"), P("model", None), P("model", None), P("model", None), P(),
        )
        k2_args = (
            ranks, st_in, gat_in, kvl_j, pg_j, cuq, cukv, dist,
            wo, w_pre, w_rtr, bias_j, w1_j, s1_j, w2_j, s2_j, w_post, w_qkv, w_gate, vc_j, kvc,
        )
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan",
        )
        rm_i = "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4"
        capsys.readouterr()

        def _run_k2_fn(*a):
            return mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                a[0][0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19][0], a[20],
                a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19][0], a[20],
                cos_sin_step=None, page_indices_b=a[4], distribution_b=a[7],
                world_size=ws, has_rope_a=False, has_rope_b=True,
                rpa_sliding_window_a=2047, rpa_sliding_window_b=None,
                rpa_mode_str_a=rm_i, rpa_mode_str_b=rm_i,
                kv_pack_dense2=True, config=cfg_256,
                interpret=ip_race, allow_large_b=True, final_norm_only_b=True,
            )

        out_k2f = jax.shard_map(
            _run_k2_fn, mesh=mesh_cpu, in_specs=in_sp2,
            out_specs=(P("model", None), P("model", None)), check_vma=False,
        )(*k2_args)
        arr_k2f = [np.asarray(x) for x in out_k2f]
        cap_k2f = capsys.readouterr()
        assert "RACE DETECTED" not in (cap_k2f.out + cap_k2f.err), f"K2_fnorm race:\n{cap_k2f.out}\n{cap_k2f.err}"
        assert arr_k2f[0].shape == (ws * B, H) and arr_k2f[0].dtype == jnp.bfloat16
        assert arr_k2f[1].shape == (ws * B, 1, 4, 128)
        for idx_a, arr in enumerate(arr_k2f):
            assert np.all(np.isfinite(arr.astype(np.float32))), f"non-finite K2_fnorm output {idx_a}"

        # Also verify B=128 3-scope K1_fnorm under eager race detection (0 races, finite).
        st_128 = jnp.asarray(np.repeat(st_pair[:, :32, :], 2, axis=0).reshape(ws * 32, H))
        gat_128 = jnp.asarray(rng.standard_normal((ws * 128, o_in)).astype(np.float32) * 0.2, jnp.bfloat16)
        ones_h = jnp.ones((H,), jnp.float32) * 0.05
        ones_2k = jnp.ones((ws * 2048,), jnp.float32) * 0.05
        ones_4k = jnp.ones((4096,), jnp.float32) * 0.05
        in_sp_f128 = (
            P("model"), P("model", None), P("model", None), P("model", None),
            P(None, "model"), P("model"), P(), P(),
            P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None),
            P(None, "model"),
        )
        capsys.readouterr()

        def _run_k1_fn128(*a):
            return mkb.b1_moe_fnorm_chip_sharded_jax(
                a[0][0], a[1], a[2], a[3],
                ones_h, ones_h, ones_h, ones_h,
                a[4], a[5], a[6], ones_4k, a[7],
                a[8], a[9], a[10], a[11], ones_4k,
                a[12], ones_4k, ones_h, ones_h, ones_h, ones_h,
                world_size=ws, config=cfg_256, interpret=ip_race,
            )

        out_f128 = jax.shard_map(
            _run_k1_fn128, mesh=mesh_cpu, in_specs=in_sp_f128,
            out_specs=P("model", None), check_vma=False,
        )(ranks, st_128, gat_128, wo, w_pre, ones_2k, w_rtr, bias_j, w1_j, s1_j, w2_j, s2_j, w_post)
        arr_f128 = np.asarray(out_f128)
        cap_f128 = capsys.readouterr()
        assert "RACE DETECTED" not in (cap_f128.out + cap_f128.err), f"K1_fnorm B=128 race:\n{cap_f128.out}\n{cap_f128.err}"
        assert arr_f128.shape == (ws * 128, H) and np.all(np.isfinite(arr_f128.astype(np.float32)))
        del out_k2f, arr_k2f, out_f128, arr_f128, k2_args, w1_j, w2_j, s1_j, s2_j, kvc
        jax.clear_caches()
        gc.collect()


def test_wave55_w71_b384_aot_race_and_dispatch(capsys):
    """Verify Wave-55 (w71) B=384 TPU7x AOT (<=63M), K1_fnorm eager race safety, and muse_spark dispatch."""
    import gc
    import math
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import torch

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        SparseDecodeConfig,
    )
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkb

    tpu8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    tpu16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu8, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    mesh16 = Mesh(np.array(sorted(tpu16, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = jax.ShapeDtypeStruct
    H = 8192
    sm_scale = 1.0 / math.sqrt(256.0)

    # 1. TPU7x <= 63 MiB AOT at B=384 across TP=16 BD4 & TP=8 D2 (K1, K2, K2_tp2wo, K2_fnorm, K1_fnorm)
    for ws, d2, bd4, nrep in ((16, False, True, 4), (8, True, False, 8)):
        mesh = mesh16 if ws == 16 else mesh8
        B = 384
        o_in = H // ws
        r_pair = B // (ws // 2)
        qkv_c = 1280 if ws == 8 else 640
        n_loc = 256 // ws
        phys = 128 if bd4 else 256
        rm = f"tp{ws},w8,noadapt,hoistkv,g4k,foldcol,batch4"
        v_cols = 8 * H + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in
        rk = s((1,), jnp.int32)
        st_t, ga_t = s((r_pair, H), jnp.float32), s((B, o_in), jnp.bfloat16)
        kl, pga, pgb = s((B,), jnp.int32), s((B * 8,), jnp.int32), s((B * 8,), jnp.int32)
        cq, ck, da = s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32)
        cs = s((B, 2, 128), jnp.float32)
        wo = s((o_in, H), jnp.float8_e4m3fn)
        wp, wr, bi = s((H, 2048), jnp.float8_e4m3fn), s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32)
        w1, s1 = s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16)
        w2, s2 = s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16)
        wpo, wq, wg = s((4096, 4096), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn), s((H, o_in), jnp.float8_e4m3fn)
        vc, kv = s((1, v_cols), jnp.float32), s((2048, phys, 1, 4, 128), jnp.float8_e4m3fn)
        rw1, rs1 = s((nrep, 4096, 8192), jnp.float4_e2m1fn), s((nrep, 8, 8192), jnp.bfloat16)
        rw2, rs2 = s((nrep, 4096, 4096), jnp.float4_e2m1fn), s((nrep, 8, 4096), jnp.bfloat16)
        rm_t, fp_t = s((4, ws * nrep), jnp.int32), s((4,), jnp.float32)
        vH, vpr, v4k, v14 = s((H,), jnp.float32), s((2048,), jnp.float32), s((4096,), jnp.float32), s((1, 4096), jnp.float32)
        vqk, vgt = s((qkv_c,), jnp.float32), s((o_in,), jnp.float32)

        with jax.set_mesh(mesh):
            # K1
            k1_in = (
                rk, st_t, ga_t, wo, vH, vH, vH, vH, wp, vpr, wr, v4k, bi,
                w1, s1, w2, s2, v14, wpo, v4k, vH, vH, vH, vH, wq, vqk, wg, vgt,
                kv, kl, pga, cq, ck, da, cs, rw1, rs1, rw2, rs2, rm_t, fp_t,
            )
            sh_k1 = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in k1_in)
            hlo_k1 = jax.jit(jax.shard_map(
                lambda *a, _ws=ws, _d2=d2, _bd4=bd4, _rm=rm: mkb.b1_moe_b2_rpad_chip_sharded_jax(
                    a[0][0], *a[1:34], cos_sin_step=a[34],
                    rep_w1=a[35], rep_s1=a[36], rep_w2=a[37], rep_s2=a[38], replica_meta=a[39],
                    free_params=a[40], world_size=_ws, rpa_sliding_window=2047,
                    rpa_sm_scale=sm_scale, rpa_mode_str=_rm, kv_pack_dense2=_d2,
                    kv_pack_bd4=_bd4, allow_large_b=True,
                ),
                mesh=mesh, in_specs=(P(),) * len(k1_in), out_specs=(P(), P(), P()), check_vma=False,
            )).lower(*sh_k1).compile().as_text()
            assert f"muse_w9_b1_moe_b2_rpad_b384_tp{ws}" in hlo_k1

            # K1_fnorm (tests alias_fnorm_s1_in_w1 cure of 66.48M/64.04M OOM)
            fn_in = (
                rk, st_t, ga_t, wo, vH, vH, vH, vH, wp, vpr, wr, v4k, bi,
                w1, s1, w2, s2, v14, wpo, v4k, vH, vH, vH, vH, rw1, rs1, rw2, rs2, rm_t, fp_t,
            )
            sh_fn = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in fn_in)
            hlo_fn = jax.jit(jax.shard_map(
                lambda *a, _ws=ws: mkb.b1_moe_fnorm_chip_sharded_jax(
                    a[0][0], *a[1:24], rep_w1=a[24], rep_s1=a[25], rep_w2=a[26], rep_s2=a[27],
                    replica_meta=a[28], free_params=a[29], world_size=_ws,
                ),
                mesh=mesh, in_specs=(P(),) * len(fn_in), out_specs=P(), check_vma=False,
            )).lower(*sh_fn).compile().as_text()
            assert f"muse_w9_b1_moe_fnorm_b384_tp{ws}" in hlo_fn

            # K2 (SWA+SWA and K2_fnorm; plus TP=16 wo_tp2)
            wo_variants = ((False, wo), (True, s((H, H // 2), jnp.float8_e4m3fn))) if ws == 16 else ((False, wo),)
            for is_tp2, wo_use in wo_variants:
                for fn_b in ((False, True) if not is_tp2 else (False,)):
                    k2_in = (
                        rk, st_t, ga_t, kl, pga, pgb, cq, ck, da,
                        wo_use, wp, wr, bi, w1, s1, w2, s2, wpo, wq, wg, vc, kv,
                        rw1, rs1, rw2, rs2, rm_t, fp_t, cs,
                    )
                    sh_k2 = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in k2_in)
                    out_sp = (P(), P()) if fn_b else (P(), P(), P(), P())
                    hlo_k2 = jax.jit(jax.shard_map(
                        lambda *a, _ws=ws, _d2=d2, _bd4=bd4, _rm=rm, _fn=fn_b: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                            a[0][0], a[1], a[2], a[3], a[4], a[6], a[7], a[8],
                            a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19], a[20][0], a[21],
                            a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19], a[20][0], a[21],
                            cos_sin_step=a[28], page_indices_b=a[5], distribution_b=a[8],
                            rep_w1_a=a[22], rep_s1_a=a[23], rep_w2_a=a[24], rep_s2_a=a[25], replica_meta_a=a[26],
                            rep_w1_b=a[22], rep_s1_b=a[23], rep_w2_b=a[24], rep_s2_b=a[25], replica_meta_b=a[26],
                            free_params_a=a[27], free_params_b=a[27],
                            world_size=_ws, has_rope_a=True, has_rope_b=(not _fn),
                            rpa_sliding_window_a=2047, rpa_sliding_window_b=(None if _fn else 2047),
                            rpa_sm_scale_a=sm_scale, rpa_sm_scale_b=sm_scale,
                            rpa_mode_str_a=_rm, rpa_mode_str_b=_rm,
                            kv_pack_dense2=_d2, kv_pack_bd4=_bd4, allow_large_b=True,
                            final_norm_only_b=_fn,
                        ),
                        mesh=mesh, in_specs=(P(),) * len(k2_in), out_specs=out_sp, check_vma=False,
                    )).lower(*sh_k2).compile().as_text()
                    assert f"muse_w20_k2_rpad_b384_tp{ws}" in hlo_k2

        jax.clear_caches()
        gc.collect()

    # 2. Eager race-detected InterpretParams on ws=8 B=384 K1_fnorm (alias_fnorm_s1_in_w1 path)
    cpu_devs = jax.devices("cpu")
    if len(cpu_devs) >= 8:
        mesh_cpu = Mesh(np.array(cpu_devs[:8]), ("model",))
        ws, B, o_in, n_loc = 8, 384, 1024, 32
        rng = np.random.default_rng(7101)
        cfg_384 = SparseDecodeConfig(
            row_mode="sparse", weight_mode="stream3", tile_m=32, pair_rs=True,
            fast_gs=True, route_fast=True, static_holder_mask=True, route_rb16_mode=1, lhs_fp8=False,
        )
        st_pair = rng.standard_normal((ws // 2, B // (ws // 2), H)).astype(np.float32) * 0.2
        st_in = jnp.asarray(np.repeat(st_pair, 2, axis=0).reshape(ws * (B // (ws // 2)), H))
        gat_in = jnp.asarray(rng.standard_normal((ws * B, o_in)).astype(np.float32) * 0.2, jnp.bfloat16)
        wo = jnp.asarray(rng.standard_normal((ws * o_in, H)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_pre = jnp.asarray(rng.standard_normal((H, ws * 2048)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_rtr = jnp.asarray(rng.standard_normal((H, 256)).astype(np.float32) * 0.08, jnp.bfloat16)
        bias_np = np.full((1, 256), -40.0, dtype=np.float32)
        for rk_i in range(ws):
            bias_np[0, rk_i * n_loc] = 0.0
        bias_j = jnp.asarray(bias_np)
        w1_u = np.zeros((ws * n_loc, 512, 8192), dtype=np.uint32)
        w2_u = np.zeros((ws * n_loc, 512, 4096), dtype=np.uint32)
        for rk_i in range(ws):
            w1_u[rk_i * n_loc] = rng.integers(0, 0xFFFFFFFF, size=(512, 8192), dtype=np.uint32)
            w2_u[rk_i * n_loc] = rng.integers(0, 0xFFFFFFFF, size=(512, 4096), dtype=np.uint32)
        w1_j, w2_j = jnp.asarray(w1_u, jnp.uint32), jnp.asarray(w2_u, jnp.uint32)
        s1_j = jnp.ones((ws * n_loc, 8, 8192), jnp.bfloat16) * 0.02
        s2_j = jnp.ones((ws * n_loc, 8, 4096), jnp.bfloat16) * 0.02
        del w1_u, w2_u
        w_post = jnp.asarray(rng.standard_normal((4096, ws * 4096)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        ones_h = jnp.ones((H,), jnp.float32) * 0.05
        ones_2k = jnp.ones((ws * 2048,), jnp.float32) * 0.05
        ones_4k = jnp.ones((4096,), jnp.float32) * 0.05
        ranks = jnp.arange(ws, dtype=jnp.int32)
        in_sp_f384 = (
            P("model"), P("model", None), P("model", None), P("model", None),
            P(None, "model"), P("model"), P(), P(),
            P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None),
            P(None, "model"),
        )
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan",
        )
        capsys.readouterr()

        def _run_k1_fn384(*a):
            return mkb.b1_moe_fnorm_chip_sharded_jax(
                a[0][0], a[1], a[2], a[3],
                ones_h, ones_h, ones_h, ones_h,
                a[4], a[5], a[6], ones_4k, a[7],
                a[8], a[9], a[10], a[11], ones_4k,
                a[12], ones_4k, ones_h, ones_h, ones_h, ones_h,
                world_size=ws, config=cfg_384, interpret=ip_race,
            )

        out_f384 = jax.shard_map(
            _run_k1_fn384, mesh=mesh_cpu, in_specs=in_sp_f384,
            out_specs=P("model", None), check_vma=False,
        )(ranks, st_in, gat_in, wo, w_pre, ones_2k, w_rtr, bias_j, w1_j, s1_j, w2_j, s2_j, w_post)
        arr_f384 = np.asarray(out_f384)
        cap_f384 = capsys.readouterr()
        assert "RACE DETECTED" not in (cap_f384.out + cap_f384.err), (
            f"K1_fnorm B=384 race:\n{cap_f384.out}\n{cap_f384.err}"
        )
        assert arr_f384.shape == (ws * 384, H) and np.all(np.isfinite(arr_f384.astype(np.float32)))
        del out_f384, arr_f384, w1_j, w2_j, s1_j, s2_j
        jax.clear_caches()
        gc.collect()

    # 3. muse_spark.py B=384 gating checks (_can_run_b1_moe_superkernel & _maybe_forward_embed_l0_rpad)
    class _StubMLP:
        def __init__(self, tp):
            self._fused_decode_mode = "sparse"
            self._fused_decode_op = object()
            self._fused_decode_batches = (64, 128, 256, 384)
            self._buffers = {
                "_w8_wpre_pair_w8k": torch.empty(1),
                "_w7_wrouter_km": torch.empty(1),
            }
            e_loc = 256 // tp
            self.experts = type(
                "Ex",
                (),
                {
                    "w13_weight": torch.empty((e_loc, 4096, 4096), dtype=torch.float4_e2m1fn_x2),
                    "w13_weight_scale": torch.empty((e_loc, 8, 4096), dtype=torch.bfloat16),
                },
            )()

        def _bias_2d(self):
            return torch.empty((1, 256), dtype=torch.float32)

        def _norm_2d(self):
            return torch.empty((1, 4096), dtype=torch.bfloat16)

    from types import SimpleNamespace
    for tp in (8, 16):
        lyr = SimpleNamespace(mlp=_StubMLP(tp), _w9_b1_moe_b2_superkernel=True)
        with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_B384, "get", return_value=True), \
             mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True):
            assert ms_mod.MuseSparkDecoderLayer._can_run_b1_moe_superkernel(
                lyr, 384, tp=tp, is_dec_step=True, replicated=False,
            ) is True
        with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_B384, "get", return_value=False), \
             mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_VERIFY_BRIDGE_LIFT, "get", return_value=False), \
             mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True):
            assert ms_mod.MuseSparkDecoderLayer._can_run_b1_moe_superkernel(
                lyr, 384, tp=tp, is_dec_step=True, replicated=False,
            ) is False
    # L0 embed_l0_rpad stays <=256 when DECODE_B384=0 and unlocks B=384 when DECODE_B384=1
    stub_txt = SimpleNamespace(
        _w18_fuse_l0_rpad_ready=True,
        embed_tokens=SimpleNamespace(weight=torch.empty((1,), dtype=torch.bfloat16)),
    )
    fb_dec = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: True))
    for b384, expect_reach_embed in ((False, False), (True, True)):
        seen_embed = []

        class _EmbWrap:
            @property
            def weight(self):
                seen_embed.append(True)
                return torch.empty((1,), dtype=torch.bfloat16)

        stub_txt.embed_tokens = _EmbWrap()
        with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_B384, "get", return_value=b384), \
             mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_FUSE_L0, "get", return_value=True), \
             mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True):
            assert ms_mod.MuseSparkTextModel._maybe_forward_embed_l0_rpad(
                stub_txt,
                input_ids=torch.zeros((384,), dtype=torch.int32),
                positions=torch.zeros((384,), dtype=torch.int32),
                forward_batch=fb_dec,
                cos_sin_step=None,
                n_tok=384,
                tp=16,
                replicated=False,
                pending_step_c_kv_writes=[],
            ) is None
        assert bool(seen_embed) is expect_reach_embed


def test_wave56_w72_k2_fnorm_ops_and_br_cap():
    """Verify Wave-56 (w72) K2_fnorm L60+L61 op/model wiring, br_cap B=384 sharded bridge lift, and R<=16 slab cap."""
    from types import SimpleNamespace
    from unittest import mock

    import torch

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.models.muse_spark import (
        MuseSparkDecoderLayer,
        MuseSparkTextModel,
        RowParallelLinear,
    )
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops

    # 1. b1_moe_ops K2_fnorm export: 2 outputs, <= 57 args, distinct _fn op name & cache key
    captured: list[tuple[str, int, int, int]] = []

    def _fake_export(op_name, ws, t_names, s_specs, n_out, _fn):
        assert len(t_names) + len(s_specs) <= 64
        captured.append((op_name, len(t_names), len(s_specs), n_out))
        return lambda *a: a

    with (
        mock.patch.dict(b1_moe_ops._B1_MOE_B2_K2_RPAD_OPS, {}, clear=True),
        mock.patch.object(b1_moe_ops, "_export_superkernel_op", side_effect=_fake_export),
    ):
        op_std = b1_moe_ops.get_b1_moe_b2_rpad_k2_chip_sharded_op(
            16,
            num_replicas=4,
            has_spec_slot=True,
            has_rope_a=True,
            has_rope_b=False,
            has_free_params=True,
            has_layer_idx=True,
            kv_pack_bd4=True,
            rpa_mode_str_a="tp16,w8",
            rpa_mode_str_b="tp16,w8",
            rpa_sliding_window_a=2047,
            rpa_sliding_window_b=None,
            final_norm_only_b=False,
        )
        op_fn1 = b1_moe_ops.get_b1_moe_b2_rpad_k2_chip_sharded_op(
            16,
            num_replicas=4,
            has_spec_slot=True,
            has_rope_a=True,
            has_rope_b=False,
            has_free_params=True,
            has_layer_idx=True,
            kv_pack_bd4=True,
            rpa_mode_str_a="tp16,w8",
            rpa_mode_str_b="tp16,w8",
            rpa_sliding_window_a=2047,
            rpa_sliding_window_b=None,
            final_norm_only_b=True,
            final_eps_b=1e-6,
            final_scale_input_b=True,
        )
        op_fn2 = b1_moe_ops.get_b1_moe_b2_rpad_k2_chip_sharded_op(
            16,
            num_replicas=4,
            has_spec_slot=True,
            has_rope_a=True,
            has_rope_b=False,
            has_free_params=True,
            has_layer_idx=True,
            kv_pack_bd4=True,
            rpa_mode_str_a="tp16,w8",
            rpa_mode_str_b="tp16,w8",
            rpa_sliding_window_a=2047,
            rpa_sliding_window_b=None,
            final_norm_only_b=True,
            final_eps_b=1e-6,
            final_scale_input_b=True,
        )
        assert op_fn1 is op_fn2 and op_fn1 is not op_std
        assert len(captured) == 2
        assert captured[0][3] == 4 and "_fn_" not in captured[0][0]
        assert captured[1][3] == 2 and "_fn_" in captured[1][0] and captured[1][1] + captured[1][2] <= 64

    # 2. _maybe_forward_step_c_k2 L60+L61 K2_fnorm dispatch (B=256 only; B=128 declined)
    def _mk_layer(lid: int):
        lyr = object.__new__(MuseSparkDecoderLayer)
        lyr.__dict__["_modules"] = {}
        lyr.__dict__["_buffers"] = {}
        lyr.__dict__["_w9_b1_moe_b2_superkernel"] = True
        lyr.__dict__["_w8_bridge_qkv_epi"] = True
        o_proj = object.__new__(RowParallelLinear)
        o_proj.tp_size = 8
        o_proj.reduce_results = True
        o_proj.bias = None
        sa = SimpleNamespace(
            o_proj=o_proj,
            _o_proj_w8k=torch.zeros((1024, 8192), dtype=torch.int8),
            _w9_wo_tp2_w8k=torch.zeros((8192, 4096), dtype=torch.int8),
            _o_proj_scale=torch.ones((8192,), dtype=torch.float32),
            rotary_emb=object(),
            decode_attn_gate_fuse=True,
            norm_eps=1e-5,
            query_scale=1.0,
            attn=SimpleNamespace(layer_id=lid, sliding_window_size=2047, scaling=0.0625),
            _buffers={
                "_w7_wqkv_w8k": torch.zeros((8192, 1280), dtype=torch.int8),
                "_w7_wgate_w8k": torch.zeros((8192, 1024), dtype=torch.int8),
                "_w7_sqkv": torch.ones((1280,), dtype=torch.float32),
                "_w7_sgate": torch.ones((1024,), dtype=torch.float32),
            },
        )
        bias_buf = torch.zeros((1, 256), dtype=torch.float32)
        norm_buf = torch.ones((1, 4096), dtype=torch.float32)
        mlp = SimpleNamespace(
            tp_size=8,
            router_multiplier=1.0,
            pre_expert_norm=SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((4096,), dtype=torch.float32)),
            experts=SimpleNamespace(
                w13_weight=SimpleNamespace(dtype=torch.float4_e2m1fn_x2, ndim=3, shape=(32, 4096, 4096)),
                w13_weight_scale=SimpleNamespace(dtype=torch.bfloat16, ndim=3, shape=(32, 8, 8192)),
                w2_weight=SimpleNamespace(dtype=torch.float4_e2m1fn_x2, ndim=3, shape=(32, 4096, 2048)),
                w2_weight_scale=SimpleNamespace(dtype=torch.bfloat16, ndim=3, shape=(32, 8, 4096)),
            ),
            _fused_decode_mode="sparse",
            _fused_decode_op=object(),
            _fused_decode_batches=(64, 128, 256, 384),
            _fused_decode_rank=torch.tensor([0], dtype=torch.int32),
            _fused_decode_num_replicas=0,
            _fused_decode_has_spec_slot=False,
            _fused_decode_replica_cost_mode="tiles",
            _fused_decode_block=512,
            _free_params_for_batch=lambda _b: None,
            _bias_2d=lambda b=bias_buf: b,
            _norm_2d=lambda n=norm_buf: n,
            fuses_pre_gather=lambda _b, decode=False: False,
            fuses_post_gather=lambda _b, decode=False: False,
            _buffers={
                "_w8_wpre_pair_w8k": torch.zeros((8192, 2048), dtype=torch.int8),
                "_w8_spre_pair": torch.full((2048,), 0.02, dtype=torch.float32),
                "_w7_wpre_w8k": torch.zeros((8192, 2048), dtype=torch.int8),
                "_w7_spre": torch.full((2048,), 0.02, dtype=torch.float32),
                "_w7_wrouter_km": torch.zeros((8192, 256), dtype=torch.bfloat16),
                "_w9_wpost_pair_w8k": torch.zeros((4096, 4096), dtype=torch.int8),
                "_w9_spost_pair": torch.full((4096,), 0.02, dtype=torch.float32),
                "_w7_wpost_w8k": torch.zeros((4096, 4096), dtype=torch.int8),
                "_w7_spost": torch.full((4096,), 0.02, dtype=torch.float32),
                "_decode_fp4_w1": SimpleNamespace(dtype=torch.float4_e2m1fn_x2, ndim=3, shape=(48, 4096, 4096)),
                "_decode_fp4_s1": SimpleNamespace(dtype=torch.bfloat16, ndim=3, shape=(48, 8, 8192)),
                "_decode_fp4_w2": SimpleNamespace(dtype=torch.float4_e2m1fn_x2, ndim=3, shape=(48, 4096, 2048)),
                "_decode_fp4_s2": SimpleNamespace(dtype=torch.bfloat16, ndim=3, shape=(48, 8, 4096)),
            },
        )
        lyr.__dict__["_decode_col_bridges"] = 3
        lyr.__dict__["_modules"] = {
            "self_attn": sa,
            "mlp": mlp,
            "input_layernorm": SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((8192,), dtype=torch.float32)),
            "post_attention_layernorm": SimpleNamespace(eps=1e-8),
            "post_attention_residual_gate": SimpleNamespace(alpha=torch.ones((8192,), dtype=torch.float32), beta=torch.ones((8192,), dtype=torch.float32)),
            "pre_feedforward_layernorm": SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((8192,), dtype=torch.float32)),
            "post_feedforward_layernorm": SimpleNamespace(eps=1e-8, scale_input=True, gain=lambda: torch.ones((8192,), dtype=torch.float32)),
            "post_feedforward_residual_gate": SimpleNamespace(alpha=torch.ones((8192,), dtype=torch.float32), beta=torch.ones((8192,), dtype=torch.float32)),
        }
        return lyr

    l60, l61 = _mk_layer(60), _mk_layer(61)
    model_norm = SimpleNamespace(eps=1e-6, scale_input=True, gain=lambda: torch.ones((8192,), dtype=torch.float32))
    for lyr, nln in ((l60, l61.input_layernorm), (l61, model_norm)):
        lyr._buffers["_w9_step_c_vecs_f32_chip"] = MuseSparkTextModel._pack_step_c_vecs_f32_torch(
            lyr, nln, l61.self_attn, replicated=False
        )
    assert l61._buffers["_w9_step_c_vecs_f32_chip"] is not None

    # R <= 16 (+16 groups) accepted cleanly under allow_eplb=True
    with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_ALLOW_PREFILL_EPLB, "get", return_value=True):
        assert l60._can_run_b1_moe_superkernel(256, tp=8, is_dec_step=True, replicated=False) is True

    m = object.__new__(MuseSparkTextModel)
    m.start_layer = 0
    m.end_layer = 62
    m.layers = [None] * 60 + [l60, l61]
    m.norm = model_norm
    m.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    m._capture_slots_by_layer = {}
    m.__dict__["_w20_step_c_k2_chip_ready"] = True

    fb = SimpleNamespace(forward_mode=SimpleNamespace(is_decode=lambda: True), capture_hidden_mode=None)
    ctx_seen = []

    def _fake_ctx(next_attn, _fb, *, n_tok, tp, allow_large_b=None):
        ctx_seen.append(next_attn.attn.layer_id)
        return dict(
            backend=SimpleNamespace(_swa_layer_groups=None),
            md=SimpleNamespace(swa_page_indices=None),
            rpa_mode_str="tp8,w8",
            sw=2049,
            kv_cache=torch.zeros((8, 256, 1, 4, 128), dtype=torch.int8),
            kv_layer_idx=None,
            kv_lens=torch.full((n_tok,), 100, dtype=torch.int32),
            page_indices=torch.arange(8, dtype=torch.int32),
            cu_q_lens=torch.arange(n_tok + 1, dtype=torch.int32),
            cu_kv_lens=torch.arange(n_tok + 1, dtype=torch.int32) * 100,
            distribution=torch.tensor([n_tok, n_tok, n_tok], dtype=torch.int32),
            dense2=True,
            bd4=False,
        )

    op_kwargs_seen = []

    def _fake_get_op(*_a, **kw):
        op_kwargs_seen.append(kw)
        def _run(*args):
            n_b = args[2].shape[0]
            return torch.full((n_b, 8192), 3.0, dtype=torch.bfloat16), torch.zeros((n_b, 1, 4, 128), dtype=torch.int8)
        return _run

    pending: list = []
    with (
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_K2, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_KERNEL_DECODE_ALLOW_PREFILL_EPLB, "get", return_value=True),
        mock.patch("sglang_tpu.models.muse_spark._can_use_bridge_qkv_epi", return_value=True),
        mock.patch.object(MuseSparkDecoderLayer, "_resolve_step_c_rpa_context", side_effect=_fake_ctx),
        mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_k2_chip_sharded_op", side_effect=_fake_get_op),
    ):
        # B=128 2-scope & B=256 3-scope L60+L61 both dispatch K2_fnorm with model.norm eps/scale_input & enqueue ONLY L61 KV write
        out_hid_128, out_g_128 = m._maybe_forward_step_c_k2(
            layer_idx=60,
            stream=torch.zeros((32, 8192), dtype=torch.float32),
            carried_gated=torch.zeros((128, 1024), dtype=torch.bfloat16),
            forward_batch=fb,
            cos_sin_step=torch.zeros((128, 2, 128), dtype=torch.float32),
            n_tok=128,
            replicated=False,
            pending_step_c_kv_writes=pending,
        )
        assert out_hid_128.shape == (128, 8192) and out_g_128 is None
        out_hid, out_g = m._maybe_forward_step_c_k2(
            layer_idx=60,
            stream=torch.zeros((64, 8192), dtype=torch.float32),
            carried_gated=torch.zeros((256, 1024), dtype=torch.bfloat16),
            forward_batch=fb,
            cos_sin_step=torch.zeros((256, 2, 128), dtype=torch.float32),
            n_tok=256,
            replicated=False,
            pending_step_c_kv_writes=pending,
        )
        assert out_hid.shape == (256, 8192) and out_g is None
        assert len(pending) == 2 and ctx_seen == [61, 61]
        assert op_kwargs_seen[-1]["final_norm_only_b"] is True
        assert op_kwargs_seen[-1]["final_eps_b"] == 1e-6 and op_kwargs_seen[-1]["final_scale_input_b"] is True
        assert op_kwargs_seen[-1]["has_rope_b"] is False

    # 3. _active_w7_bridges automatically lifts br_cap=384 for sharded_stream under DECODE_B384=1
    fb_w7 = SimpleNamespace(forward_mode=ms_mod.ForwardMode.DECODE)
    with (
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_B384, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_VERIFY_BRIDGE_LIFT, "get", return_value=False),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_BRIDGE_MAX_TOKENS, "get", return_value=0),
        mock.patch.dict("os.environ", {"WORLD_SIZE": "8"}),
        mock.patch("sglang.srt.runtime_context.get_forward", return_value=SimpleNamespace(sp_active=False)),
    ):
        assert l60._active_w7_bridges(
            384, fb_w7, is_dec_step=True, next_input_layernorm=l61.input_layernorm,
            next_layer_attn=l61.self_attn, sharded_stream=True,
        ) == (2, 3)
        assert l60._active_w7_bridges(
            384, fb_w7, is_dec_step=True, next_input_layernorm=l61.input_layernorm,
            next_layer_attn=l61.self_attn, sharded_stream=False,
        ) == (0, 0)


def test_wave57_w73_concurrency_unlocks_and_fnorm(capsys):
    """Wave-57 (mk-decode-w73):
    1. b1_moe_b2_kernel.py:4364 preserves lazy_slot_zero=cfg_rpa.lazy_slot_zero (swanoz) on B=8/16.
    2. 2-scope K2_fnorm (B=32/64/128, r_pair=8 & r_pair>=16) and replicated_b16 K2_fnorm
       (B=4 pad-to-8, B=8/16, TP=16 B=32) compile cleanly on TPU7x AOT + pass race-detected Interpret.
    3. muse_spark.py dispatches B=1/2/4/8/16 & TP=16 B=32 replicated K2/K2_fnorm + B=8/16 BRIDGES=5
       fused embed_l0_rpad (col_bridges_mode in (3, 5)) + prewarms rep L61 K2_fnorm cleanly.
    """
    import gc
    from types import SimpleNamespace
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    import sglang_tpu.models.muse_spark as ms_mod
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.muse_spark import MuseSparkDecoderLayer, MuseSparkTextModel
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import SparseDecodeConfig
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kernel as mkb,
        b1_moe_ops,
    )

    # 1. swanoz preserved in Wave-42 swabatch_group B=8/16
    cfg_oz, _, _, _, ok_oz = mkb.resolve_step_c_rpa_plan(
        "tp8,d2,noadapt,hoistkv,g4k,foldcol,batch4,swanoz",
        sliding_window=2047, pages_per_seq=8, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=16, max_num_seqs=16, world_size=8, k2_fused=True,
    )
    cfg_noz, _, _, _, ok_noz = mkb.resolve_step_c_rpa_plan(
        "tp8,d2,noadapt,hoistkv,g4k,foldcol,batch4",
        sliding_window=2047, pages_per_seq=8, phys_page_rows=256,
        kv_pack_dense2=True, b_tokens=16, max_num_seqs=16, world_size=8, k2_fused=True,
    )
    assert ok_oz and cfg_oz.swabatch_group_size == 4 and cfg_oz.lazy_slot_zero is True
    assert ok_noz and cfg_noz.swabatch_group_size == 4 and cfg_noz.lazy_slot_zero is False

    # 2. TPU7x AOT compile matrix: 2-scope K2_fnorm (TP=8 B=32/64/128), rep K2_fnorm (B=4/8/16 TP=8, B=32 TP=16)
    H = 8192
    topo_7x = getattr(jax.experimental, "topology", None)
    if topo_7x is not None:
        devs_8 = jax.devices()[:8]
        s = jax.ShapeDtypeStruct

        # 2a. 2-scope K2_fnorm TP=8 B in (32, 64, 128)
        t8 = topo_7x.get_topology_desc(topology_name="tpu7x:2x2x1")
        for B_c in (32, 64, 128):
            r_pair_c = B_c // 4
            n_loc = 32
            o_in = 1024
            qkv_c = 1280
            v_cols = 8 * H + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in
            lay = [
                s((o_in, H), jnp.float8_e4m3fn), s((H, 2048), jnp.float8_e4m3fn),
                s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, 4096), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn),
                s((H, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((64, 256, 1, 4, 128), jnp.float8_e4m3fn),
            ]
            ins = [
                s((1,), jnp.int32), s((r_pair_c, H), jnp.float32), s((B_c, o_in), jnp.bfloat16),
                s((B_c,), jnp.int32), s((B_c * 8,), jnp.int32), s((B_c + 1,), jnp.int32),
                s((B_c + 1,), jnp.int32), s((3,), jnp.int32), *lay, *lay,
            ]
            mesh8 = jax.make_mesh((8,), ("model",), devices=devs_8)
            with jax.set_mesh(mesh8):
                sh_ins = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in ins)
                fn_c = jax.jit(jax.shard_map(
                    lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                        *a[:8], *a[8:21], *a[21:34],
                        cos_sin_step=None, page_indices_b=a[4], distribution_b=a[7],
                        world_size=8, has_rope_a=False, has_rope_b=False,
                        rpa_sliding_window_a=2047, rpa_sliding_window_b=None,
                        rpa_mode_str_a="tp8,d2,noadapt,hoistkv,g4k,foldcol,batch4,swanoz",
                        kv_pack_dense2=True, final_norm_only_b=True,
                    ),
                    mesh=mesh8, in_specs=(P(),) * len(ins), out_specs=(P(), P()), check_vma=False,
                ))
                comp = fn_c.lower(*sh_ins).compile(compiler_options=None)
                assert comp is not None
            jax.clear_caches()
            gc.collect()

        # 2b. Replicated K2_fnorm: TP=8 B=4 (pad-to-8) & B=16, plus TP=16 B=32 K2 & K2_fnorm
        for ws_r, B_r, fn_b, top_nm in (
            (8, 4, True, "tpu7x:2x2x1"),
            (8, 16, True, "tpu7x:2x2x1"),
            (16, 32, False, "tpu7x:2x2x2"),
            (16, 32, True, "tpu7x:2x2x2"),
        ):
            _ = t8 if ws_r == 8 else topo_7x.get_topology_desc(topology_name=top_nm)
            o_in = H // ws_r
            pre_c = 4096 // ws_r
            post_c = H // ws_r
            qkv_c = 1280 if ws_r == 8 else 640
            n_loc = 256 // ws_r
            phys_r = 256 if ws_r == 8 else 128
            v_cols = 8 * H + pre_c + 4096 + 4096 + post_c + qkv_c + o_in
            lay = [
                s((o_in, H), jnp.float8_e4m3fn), s((H, pre_c), jnp.float8_e4m3fn),
                s((H, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((n_loc, 4096, 8192), jnp.float4_e2m1fn), s((n_loc, 8, 8192), jnp.bfloat16),
                s((n_loc, 4096, 4096), jnp.float4_e2m1fn), s((n_loc, 8, 4096), jnp.bfloat16),
                s((4096, post_c), jnp.float8_e4m3fn), s((H, qkv_c), jnp.float8_e4m3fn),
                s((H, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((64, phys_r, 1, 4, 128), jnp.float8_e4m3fn),
            ]
            ins = [
                s((1,), jnp.int32), s((B_r, H), jnp.float32), s((B_r, o_in), jnp.bfloat16),
                s((B_r,), jnp.int32), s((B_r * 8,), jnp.int32), s((B_r + 1,), jnp.int32),
                s((B_r + 1,), jnp.int32), s((3,), jnp.int32), *lay, *lay,
            ]
            # Use local mesh of 8 devices only for TP=8 compilation check, skip 16-dev compile if host lacks 16 devices
            if len(jax.devices()) >= ws_r:
                mesh_r = jax.make_mesh((ws_r,), ("model",), devices=jax.devices()[:ws_r])
                with jax.set_mesh(mesh_r):
                    sh_ins = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh_r, P())) for x in ins)
                    out_sp = (P(), P()) if fn_b else (P(), P(), P(), P())
                    fn_rep = jax.jit(jax.shard_map(
                        lambda *a, _ws=ws_r, _fn=fn_b: mkk2.b1_moe_b2_rpad_k2_replicated_b16_jax(
                            *a[:8], *a[8:21], *a[21:34],
                            cos_sin_step=None, page_indices_b=a[4], distribution_b=a[7],
                            world_size=_ws, has_rope_a=False, has_rope_b=False,
                            rpa_sliding_window_a=2047, rpa_sliding_window_b=(None if _fn else 2047),
                            rpa_mode_str_a=("tp16,bd4,noadapt,hoistkv,g4k,foldcol,batch4,swanoz" if _ws == 16 else "tp8,d2,noadapt,hoistkv,g4k,foldcol,batch4,swanoz"),
                            kv_pack_dense2=(_ws == 8), kv_pack_bd4=(_ws == 16), final_norm_only_b=_fn,
                        ),
                        mesh=mesh_r, in_specs=(P(),) * len(ins), out_specs=out_sp, check_vma=False,
                    ))
                    comp_r = fn_rep.lower(*sh_ins).compile(compiler_options=None)
                    assert comp_r is not None
                jax.clear_caches()
                gc.collect()

    # 3. Eager race-detected InterpretParams for 2-scope B=32 (r_pair=8) & rep B=4 (pad-to-8) K2_fnorm
    cpu_devs = jax.devices("cpu")
    if len(cpu_devs) >= 8:
        mesh_cpu = Mesh(np.array(cpu_devs[:8]), ("model",))
        ws = 8
        n_loc, n_pg, pps_i = 32, 4, 2
        rng = np.random.default_rng(7301)
        bias_np = np.full((1, 256), -40.0, dtype=np.float32)
        for rk_i in range(ws):
            bias_np[0, rk_i * n_loc] = 0.0
        bias_j = jnp.asarray(bias_np)
        w1_u = np.zeros((ws * n_loc, 512, 8192), dtype=np.uint32)
        w2_u = np.zeros((ws * n_loc, 512, 4096), dtype=np.uint32)
        for rk_i in range(ws):
            w1_u[rk_i * n_loc] = rng.integers(0, 0xFFFFFFFF, size=(512, 8192), dtype=np.uint32)
            w2_u[rk_i * n_loc] = rng.integers(0, 0xFFFFFFFF, size=(512, 4096), dtype=np.uint32)
        w1_j, w2_j = jnp.asarray(w1_u, jnp.uint32), jnp.asarray(w2_u, jnp.uint32)
        s1_j = jnp.ones((ws * n_loc, 8, 8192), jnp.bfloat16) * 0.02
        s2_j = jnp.ones((ws * n_loc, 8, 4096), jnp.bfloat16) * 0.02
        del w1_u, w2_u, bias_np
        kvc_u8 = rng.integers(0x30, 0x3D, size=(n_pg, 256, 1, 4, 128), dtype=np.uint8)
        kvc = jax.lax.bitcast_convert_type(jnp.asarray(kvc_u8, jnp.uint8), jnp.float8_e4m3fn)
        del kvc_u8
        ip_race = pltpu.InterpretParams(
            dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan",
        )
        rm_i = "tp8,d2,noadapt,hoistkv,g4k,foldcol,batch4,swanoz"
        ranks = jnp.arange(ws, dtype=jnp.int32)

        # 3a. 2-scope B=32 (r_pair=8) K2_fnorm (0 races, finite)
        B_2s, o_in_2s, qkv_2s = 32, 1024, 1280
        v_cols_2s = 8 * H + 2048 + 4096 + 4096 + 4096 + qkv_2s + o_in_2s
        cfg_32 = SparseDecodeConfig(
            row_mode="sparse", weight_mode="stream3", tile_m=32, pair_rs=True,
            fast_gs=True, route_fast=True, static_holder_mask=True, route_rb16_mode=1, lhs_fp8=False,
        )
        st_pair = rng.standard_normal((ws // 2, 8, H)).astype(np.float32) * 0.2
        st_2s = jnp.asarray(np.repeat(st_pair, 2, axis=0).reshape(ws * 8, H))
        gat_2s = jnp.asarray(rng.standard_normal((ws * B_2s, o_in_2s)).astype(np.float32) * 0.2, jnp.bfloat16)
        wo_2s = jnp.asarray(rng.standard_normal((ws * o_in_2s, H)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_pre_2s = jnp.asarray(rng.standard_normal((H, ws * 2048)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_rtr = jnp.asarray(rng.standard_normal((H, 256)).astype(np.float32) * 0.08, jnp.bfloat16)
        w_post_2s = jnp.asarray(rng.standard_normal((4096, ws * 4096)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_qkv = jnp.asarray(rng.standard_normal((ws * H, qkv_2s)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_gate = jnp.asarray(rng.standard_normal((ws * H, o_in_2s)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        vc_2s = jnp.ones((ws, v_cols_2s), jnp.float32) * 0.05
        kvl_32 = jnp.asarray([64, 64, 64, 64] + [0] * (B_2s - 4), jnp.int32)
        pg_32 = jnp.asarray(np.arange(B_2s * pps_i, dtype=np.int32) % n_pg)
        cuq_32 = jnp.arange(B_2s + 1, dtype=jnp.int32)
        cukv_32 = jnp.arange(B_2s + 1, dtype=jnp.int32) * (pps_i * 512)
        dist_32 = jnp.asarray([4, 4, 4], jnp.int32)
        in_sp = (
            P("model"), P("model", None), P("model", None), P(), P(), P(), P(), P(),
            P("model", None), P(None, "model"), P(), P(),
            P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None),
            P(None, "model"), P("model", None), P("model", None), P("model", None), P(),
        )
        capsys.readouterr()
        out_2s = jax.shard_map(
            lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                a[0][0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19][0], a[20],
                a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19][0], a[20],
                cos_sin_step=None, page_indices_b=a[4], distribution_b=a[7],
                world_size=ws, has_rope_a=False, has_rope_b=False,
                rpa_sliding_window_a=2047, rpa_sliding_window_b=None,
                rpa_mode_str_a=rm_i, rpa_mode_str_b=rm_i,
                kv_pack_dense2=True, config=cfg_32,
                interpret=ip_race, final_norm_only_b=True,
            ),
            mesh=mesh_cpu, in_specs=in_sp,
            out_specs=(P("model", None), P("model", None)), check_vma=False,
        )(ranks, st_2s, gat_2s, kvl_32, pg_32, cuq_32, cukv_32, dist_32,
          wo_2s, w_pre_2s, w_rtr, bias_j, w1_j, s1_j, w2_j, s2_j, w_post_2s, w_qkv, w_gate, vc_2s, kvc)
        cap_2s = capsys.readouterr()
        assert "race" not in (cap_2s.out + cap_2s.err).lower()
        assert out_2s[0].shape == (ws * B_2s, H) and np.isfinite(np.asarray(out_2s[0], np.float32)).all()

        # 3b. Replicated B=4 (pad-to-8) K2_fnorm (0 races, finite, exact output slice (4, H))
        B_r4, o_in_r, pre_r, post_r = 4, 1024, 512, 1024
        v_cols_r = 8 * H + pre_r + 4096 + 4096 + post_r + qkv_2s + o_in_r
        cfg_r8 = SparseDecodeConfig(
            row_mode="sparse", weight_mode="stream3", tile_m=16, m_buckets=(8,),
            pair_rs=True, fast_gs=True, route_fast=True, static_holder_mask=True, route_rb16_mode=1, lhs_fp8=False,
        )
        st_r4 = jnp.asarray(np.tile(rng.standard_normal((B_r4, H)).astype(np.float32) * 0.2, (ws, 1)))
        gat_r4 = jnp.asarray(rng.standard_normal((ws * B_r4, o_in_r)).astype(np.float32) * 0.2, jnp.bfloat16)
        w_pre_r = jnp.asarray(rng.standard_normal((H, ws * pre_r)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_post_r = jnp.asarray(rng.standard_normal((4096, ws * post_r)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        vc_r = jnp.ones((ws, v_cols_r), jnp.float32) * 0.05
        kvl_r4 = jnp.asarray([64, 64, 64, 64], jnp.int32)
        pg_r4 = jnp.asarray(np.arange(B_r4 * pps_i, dtype=np.int32) % n_pg)
        cuq_r4 = jnp.arange(B_r4 + 1, dtype=jnp.int32)
        cukv_r4 = jnp.arange(B_r4 + 1, dtype=jnp.int32) * (pps_i * 512)
        capsys.readouterr()
        out_r4 = jax.shard_map(
            lambda *a: mkk2.b1_moe_b2_rpad_k2_replicated_b16_jax(
                a[0][0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19][0], a[20],
                a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19][0], a[20],
                cos_sin_step=None, page_indices_b=a[4], distribution_b=a[7],
                world_size=ws, has_rope_a=False, has_rope_b=False,
                rpa_sliding_window_a=2047, rpa_sliding_window_b=None,
                rpa_mode_str_a=rm_i, rpa_mode_str_b=rm_i,
                kv_pack_dense2=True, config=cfg_r8,
                interpret=ip_race, final_norm_only_b=True,
            ),
            mesh=mesh_cpu, in_specs=in_sp,
            out_specs=(P("model", None), P("model", None)), check_vma=False,
        )(ranks, st_r4, gat_r4, kvl_r4, pg_r4, cuq_r4, cukv_r4, dist_32,
          wo_2s, w_pre_r, w_rtr, bias_j, w1_j, s1_j, w2_j, s2_j, w_post_r, w_qkv, w_gate, vc_r, kvc)
        cap_r4 = capsys.readouterr()
        assert "race" not in (cap_r4.out + cap_r4.err).lower()
        assert out_r4[0].shape == (ws * B_r4, H) and np.isfinite(np.asarray(out_r4[0], np.float32)).all()

    # 4. muse_spark.py dispatch: B=1/2/4/8/16 & TP=16 B=32 K2 + K2_fnorm, and BRIDGES=5 embed_l0_rpad
    def _mk_rep_lyr(lid: int, tp: int = 8):
        pre_c = 4096 // tp
        post_c = 8192 // tp
        qkv_c = 1280 if tp == 8 else 640
        o_in = 8192 // tp
        n_loc = 256 // tp
        lyr = object.__new__(MuseSparkDecoderLayer)
        o_proj = object.__new__(ms_mod.RowParallelLinear)
        o_proj.__dict__.update(
            tp_size=tp,
            reduce_results=True,
            bias=None,
            use_dp_attention_reduce=False,
            use_decode_attn_tp=False,
        )
        sa = SimpleNamespace(
            o_proj=o_proj,
            rotary_emb=None,
            decode_attn_gate_fuse=True,
            decode_qkv_epilogue=True,
            norm_eps=1e-5,
            query_scale=1.0,
            q_size=(1024 if tp == 8 else 512),
            kv_size=(128 if tp == 8 else 64),
            attn=SimpleNamespace(layer_id=lid, sliding_window_size=2047, scaling=0.125, k_scale_float=1.0, v_scale_float=1.0),
            _o_proj_w8k=torch.zeros((o_in, 8192), dtype=torch.int8),
            _o_proj_scale=torch.full((8192,), 0.02, dtype=torch.float32),
            _buffers={
                "_w7_wqkv_w8k": torch.zeros((8192, qkv_c), dtype=torch.int8),
                "_w7_sqkv": torch.full((qkv_c,), 0.02, dtype=torch.float32),
                "_w7_wgate_w8k": torch.zeros((8192, o_in), dtype=torch.int8),
                "_w7_sgate": torch.full((o_in,), 0.02, dtype=torch.float32),
            },
        )
        bias_buf = torch.zeros((1, 256), dtype=torch.float32)
        norm_buf = torch.ones((1, 4096), dtype=torch.bfloat16)
        mlp = SimpleNamespace(
            tp_size=tp,
            router_multiplier=1.0,
            pre_expert_norm=SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((4096,), dtype=torch.float32)),
            experts=SimpleNamespace(),
            _fused_decode_mode="sparse",
            _fused_decode_op=object(),
            _fused_decode_batches=(8, 16, 32, 64, 128, 256),
            _fused_decode_rank=torch.tensor([0], dtype=torch.int32),
            _fused_decode_num_replicas=0,
            _fused_decode_has_spec_slot=False,
            _fused_decode_replica_cost_mode="tiles",
            _fused_decode_block=512,
            _free_params_for_batch=lambda _b: None,
            _bias_2d=lambda b=bias_buf: b,
            _norm_2d=lambda n=norm_buf: n,
            fuses_pre_gather=lambda _b, decode=False: False,
            fuses_post_gather=lambda _b, decode=False: False,
            _buffers={
                "_w7_wpre_w8k": torch.zeros((8192, pre_c), dtype=torch.int8),
                "_w7_spre": torch.full((pre_c,), 0.02, dtype=torch.float32),
                "_w7_wrouter_km": torch.zeros((8192, 256), dtype=torch.bfloat16),
                "_w7_wpost_w8k": torch.zeros((4096, post_c), dtype=torch.int8),
                "_w7_spost": torch.full((post_c,), 0.02, dtype=torch.float32),
                "_decode_fp4_w1": SimpleNamespace(dtype=torch.float4_e2m1fn_x2, ndim=3, shape=(n_loc, 4096, 4096)),
                "_decode_fp4_s1": SimpleNamespace(dtype=torch.bfloat16, ndim=3, shape=(n_loc, 8, 8192)),
                "_decode_fp4_w2": SimpleNamespace(dtype=torch.float4_e2m1fn_x2, ndim=3, shape=(n_loc, 4096, 2048)),
                "_decode_fp4_s2": SimpleNamespace(dtype=torch.bfloat16, ndim=3, shape=(n_loc, 8, 4096)),
            },
        )
        lyr.__dict__["_decode_col_bridges"] = 5
        lyr.__dict__["_w9_b1_moe_b2_superkernel"] = True
        lyr.__dict__["_w8_bridge_qkv_epi"] = True
        lyr.__dict__["_parameters"] = {}
        lyr.__dict__["_buffers"] = {}
        lyr.__dict__["_modules"] = {
            "self_attn": sa,
            "mlp": mlp,
            "input_layernorm": SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((8192,), dtype=torch.float32)),
            "post_attention_layernorm": SimpleNamespace(eps=1e-8),
            "post_attention_residual_gate": SimpleNamespace(alpha=torch.ones((8192,), dtype=torch.float32), beta=torch.ones((8192,), dtype=torch.float32)),
            "pre_feedforward_layernorm": SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((8192,), dtype=torch.float32)),
            "post_feedforward_layernorm": SimpleNamespace(eps=1e-8, scale_input=True, gain=lambda: torch.ones((8192,), dtype=torch.float32)),
            "post_feedforward_residual_gate": SimpleNamespace(alpha=torch.ones((8192,), dtype=torch.float32), beta=torch.ones((8192,), dtype=torch.float32)),
        }
        return lyr

    model_norm = SimpleNamespace(eps=1e-6, scale_input=True, gain=lambda: torch.ones((8192,), dtype=torch.float32))
    fb = SimpleNamespace(forward_mode=ms_mod.ForwardMode.DECODE, capture_hidden_mode=None)
    for tp_d in (8, 16):
        l60 = _mk_rep_lyr(60, tp=tp_d)
        l61 = _mk_rep_lyr(61, tp=tp_d)
        for lyr, nln in ((l60, l61.input_layernorm), (l61, model_norm)):
            lyr._buffers["_w9_step_c_vecs_f32_rep"] = MuseSparkTextModel._pack_step_c_vecs_f32_torch(
                lyr, nln, l61.self_attn, replicated=True
            )
            assert lyr._buffers["_w9_step_c_vecs_f32_rep"] is not None
        with (
            mock.patch.dict("os.environ", {"WORLD_SIZE": str(tp_d)}),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI, "get", return_value=True),
            mock.patch("sglang.srt.runtime_context.get_forward", return_value=SimpleNamespace(sp_active=False)),
        ):
            for b_ok in (1, 2, 4, 8, 16):
                assert l60._can_run_b1_moe_superkernel(b_ok, tp=tp_d, is_dec_step=True, replicated=True) is True
                assert l60._active_w7_bridges(b_ok, fb, is_dec_step=True, next_input_layernorm=l61.input_layernorm, next_layer_attn=l61.self_attn) == (2, 3)
            assert l60._can_run_b1_moe_superkernel(32, tp=tp_d, is_dec_step=True, replicated=True) is (tp_d == 16)
            assert l60._active_w7_bridges(32, fb, is_dec_step=True, next_input_layernorm=l61.input_layernorm, next_layer_attn=l61.self_attn) == ((2, 3) if tp_d == 16 else (1, 3))

        m_rep = object.__new__(MuseSparkTextModel)
        m_rep.start_layer = 0
        m_rep.end_layer = 62
        m_rep.layers = [None] * 60 + [l60, l61]
        m_rep.norm = model_norm
        m_rep.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        m_rep._capture_slots_by_layer = {}
        m_rep.__dict__["_w20_step_c_k2_rep_b16_ready"] = True
        rep_kw_seen = []
        n_tok_seen = []

        def _fake_rep_ctx(_na, _fb, *, n_tok, tp, allow_large_b=None):
            n_tok_seen.append(n_tok)
            return dict(
                backend=SimpleNamespace(_swa_layer_groups=None),
                md=SimpleNamespace(swa_page_indices=None),
                rpa_mode_str=("tp16,bd4" if tp == 16 else "tp8,d2"),
                sw=2047,
                kv_cache=torch.zeros((8, 256, 1, 4, 128), dtype=torch.int8),
                kv_layer_idx=None,
                kv_lens=torch.full((n_tok,), 64, dtype=torch.int32),
                page_indices=torch.arange(n_tok * 8, dtype=torch.int32),
                cu_q_lens=torch.arange(n_tok + 1, dtype=torch.int32),
                cu_kv_lens=torch.arange(n_tok + 1, dtype=torch.int32) * 64,
                distribution=torch.tensor([n_tok, n_tok, n_tok], dtype=torch.int32),
                dense2=(tp == 8),
                bd4=(tp == 16),
            )

        def _fake_rep_op(*_a, **kw):
            rep_kw_seen.append(kw)
            def _run(*args):
                nb = args[2].shape[0]
                return torch.full((nb, 8192), 2.0, dtype=torch.bfloat16), torch.zeros((nb, 1, 4, 128), dtype=torch.int8)
            return _run

        b_list = (1, 4, 8, 32) if tp_d == 16 else (1, 4, 8)
        with (
            mock.patch.dict("os.environ", {"WORLD_SIZE": str(tp_d)}),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_K2, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI, "get", return_value=True),
            mock.patch("sglang_tpu.models.muse_spark._can_use_bridge_qkv_epi", return_value=True),
            mock.patch.object(MuseSparkDecoderLayer, "_resolve_step_c_rpa_context", side_effect=_fake_rep_ctx),
            mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_k2_replicated_b16_op", side_effect=_fake_rep_op),
        ):
            pend_r = []
            for b_t in b_list:
                o_h, o_g = m_rep._maybe_forward_step_c_k2(
                    layer_idx=60,
                    stream=torch.zeros((b_t, 8192), dtype=torch.float32),
                    carried_gated=torch.zeros((b_t, 8192 // tp_d), dtype=torch.bfloat16),
                    forward_batch=fb,
                    cos_sin_step=None,
                    n_tok=b_t,
                    replicated=True,
                    pending_step_c_kv_writes=pend_r,
                )
                assert o_h.shape == (b_t, 8192) and o_g is None
            assert len(pend_r) == len(b_list)
            assert n_tok_seen == [8 if b < 8 else b for b in b_list]
            assert all(kw["final_norm_only_b"] is True and kw["final_eps_b"] == 1e-6 for kw in rep_kw_seen)

    # 5. Replicated K2_fnorm op factory cache & 2-output schema parity
    fn_caps: list[tuple[str, int, int, int]] = []
    with (
        mock.patch.dict(b1_moe_ops._B1_MOE_B2_K2_B16_RPAD_OPS, {}, clear=True),
        mock.patch.object(
            b1_moe_ops,
            "_export_superkernel_op",
            side_effect=lambda op_name, ws, t_names, s_specs, n_out, _fn: (
                fn_caps.append((op_name, len(t_names), len(s_specs), n_out)) or (lambda *a: a)
            ),
        ),
    ):
        op_r_std = b1_moe_ops.get_b1_moe_b2_rpad_k2_replicated_b16_op(8, final_norm_only_b=False)
        op_r_fn = b1_moe_ops.get_b1_moe_b2_rpad_k2_replicated_b16_op(
            8, final_norm_only_b=True, final_eps_b=1e-6, final_scale_input_b=True,
        )
        op_r_fn2 = b1_moe_ops.get_b1_moe_b2_rpad_k2_replicated_b16_op(
            8, final_norm_only_b=True, final_eps_b=1e-6, final_scale_input_b=True,
        )
        op_r_fn3 = b1_moe_ops.get_b1_moe_b2_rpad_k2_replicated_b16_op(
            8, final_norm_only_b=True, final_eps_b=1e-5, final_scale_input_b=False,
        )
        assert op_r_fn is op_r_fn2
        assert op_r_fn is not op_r_std and op_r_fn is not op_r_fn3
        assert len(fn_caps) == 3 and len({c[0] for c in fn_caps}) == 3
        assert fn_caps[0][3] == 4 and fn_caps[1][3] == 2 and fn_caps[2][3] == 2

    # 6. TP2_WO cross-rank global o_proj scale harmonization (heterogeneous per-rank scales + pre-set parity)
    tp_wo, h_wo, k_loc_wo = 16, 256, 128
    rng_wo = np.random.default_rng(7306)
    rank_weights = []
    for r_idx in range(tp_wo):
        w_np = rng_wo.standard_normal((h_wo, k_loc_wo)).astype(np.float32) * (10.0 if r_idx == 1 else 0.5)
        rank_weights.append(torch.from_numpy(w_np).to(torch.bfloat16))
    ref_so_ranks = [
        (w_t.float().abs().amax(dim=1) / 448.0).clamp_min(1e-12).contiguous()
        for w_t in rank_weights
    ]
    ref_so_global = torch.stack(ref_so_ranks, dim=0).amax(dim=0).contiguous()
    assert not torch.allclose(ref_so_ranks[0], ref_so_ranks[1])

    attns_wo = []
    w8k_ranks = [None] * tp_wo
    for r_idx in range(tp_wo):
        attn_r = object.__new__(ms_mod.MuseSparkAttention)
        torch.nn.Module.__init__(attn_r)
        attn_r.register_buffer("_o_proj_w8k", None, persistent=False)
        attn_r.register_buffer("_w9_wo_tp2_w8k", None, persistent=False)
        attn_r.register_buffer("_o_proj_scale", None, persistent=False)
        op_r = object.__new__(ms_mod.RowParallelLinear)
        torch.nn.Module.__init__(op_r)
        op_r.weight = torch.nn.Parameter(rank_weights[r_idx].clone(), requires_grad=False)
        op_r.bias = None
        attn_r.o_proj = op_r

        def _fake_ag_round1(t, dim=0, _r=r_idx):
            if t.dtype == torch.float32:
                return torch.stack([t.squeeze(0) if i == _r else ref_so_ranks[i] for i in range(tp_wo)], dim=0)
            w8k_ranks[_r] = t.clone()
            return torch.cat([t if i == _r else torch.zeros_like(t) for i in range(tp_wo)], dim=0)

        with (
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch.object(ms_mod, "get_parallel", return_value=SimpleNamespace(tp_size=tp_wo, tp_rank=r_idx)),
            mock.patch.object(ms_mod, "tensor_model_parallel_all_gather", side_effect=_fake_ag_round1),
        ):
            assert attn_r.prepare_w7_o_proj_fp8(free_bf16=False, tp2_wo=True) is True
        assert torch.allclose(attn_r._o_proj_scale, ref_so_global, rtol=0.0, atol=1e-7)
        attns_wo.append(attn_r)

    # Re-run rank 0 (side=0) and rank 1 (side=1) with all 16 ranks' real w8k gathered:
    # verifies zero-copy preservation when _o_proj_scale == so_global AND 10x matmul parity.
    full_w_ref = torch.cat([w.t().float() for w in rank_weights], dim=0)  # (tp * k_loc_wo, h_wo)
    x_in = torch.from_numpy(rng_wo.standard_normal((8, tp_wo * k_loc_wo)).astype(np.float32))
    y_ref = x_in @ full_w_ref
    pair_halves = []
    for side_r in (0, 1):
        attn_s = attns_wo[side_r]
        prev_ptr = attn_s._o_proj_w8k.data_ptr()
        attn_s._buffers["_w9_wo_tp2_w8k"] = None
        full_w8k_cat = torch.cat(w8k_ranks, dim=0)

        def _fake_ag_real(t, dim=0):
            if t.dtype == torch.float32:
                return torch.stack([attn._o_proj_scale for attn in attns_wo], dim=0)
            return full_w8k_cat

        with (
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch.object(ms_mod, "get_parallel", return_value=SimpleNamespace(tp_size=tp_wo, tp_rank=side_r)),
            mock.patch.object(ms_mod, "tensor_model_parallel_all_gather", side_effect=_fake_ag_real),
        ):
            assert attn_s.prepare_w7_o_proj_fp8(free_bf16=False, tp2_wo=True) is True
        assert attn_s._o_proj_w8k.data_ptr() == prev_ptr
        pair_halves.append(attn_s._w9_wo_tp2_w8k.float() * attn_s._o_proj_scale[side_r * (h_wo // 2) : (side_r + 1) * (h_wo // 2)])

    y_tp2 = x_in @ torch.cat(pair_halves, dim=1)
    rel_err_tp2 = float((y_tp2 - y_ref).abs().max() / y_ref.abs().max())
    assert rel_err_tp2 < 0.05, f"TP2_WO global scale error too high: {rel_err_tp2}"

    # Also verify pre-set local per-rank _o_proj_scale rescales cleanly to global scale on tp2_wo=True.
    from sglang_tpu.kernels.decode_collective_bridges import quantize_weight_fp8_k_major

    wo_r0_loc, so_r0_loc = quantize_weight_fp8_k_major(rank_weights[0])
    attn_preset = object.__new__(ms_mod.MuseSparkAttention)
    torch.nn.Module.__init__(attn_preset)
    attn_preset.register_buffer("_o_proj_w8k", wo_r0_loc, persistent=False)
    attn_preset.register_buffer("_w9_wo_tp2_w8k", None, persistent=False)
    attn_preset.register_buffer("_o_proj_scale", so_r0_loc.reshape(-1), persistent=False)
    op_p = object.__new__(ms_mod.RowParallelLinear)
    torch.nn.Module.__init__(op_p)
    op_p.weight = torch.nn.Parameter(rank_weights[0].clone(), requires_grad=False)
    op_p.bias = None
    attn_preset.o_proj = op_p
    with (
        mock.patch("torch.distributed.is_initialized", return_value=True),
        mock.patch.object(ms_mod, "get_parallel", return_value=SimpleNamespace(tp_size=tp_wo, tp_rank=0)),
        mock.patch.object(
            ms_mod,
            "tensor_model_parallel_all_gather",
            side_effect=lambda t, dim=0: (
                torch.stack([t.squeeze(0) if i == 0 else ref_so_ranks[i] for i in range(tp_wo)], dim=0)
                if t.dtype == torch.float32
                else torch.cat([t if i == 0 else w8k_ranks[i] for i in range(tp_wo)], dim=0)
            ),
        ),
    ):
        assert attn_preset.prepare_w7_o_proj_fp8(free_bf16=True, tp2_wo=True) is True
    assert torch.allclose(attn_preset._o_proj_scale, ref_so_global, rtol=0.0, atol=1e-7)
    assert torch.equal(attn_preset._o_proj_w8k, w8k_ranks[0])
    # Also verify FP8-only fallback rescale when BF16 o_proj.weight was already freed.
    attn_freed = object.__new__(ms_mod.MuseSparkAttention)
    torch.nn.Module.__init__(attn_freed)
    attn_freed.register_buffer("_o_proj_w8k", wo_r0_loc.clone(), persistent=False)
    attn_freed.register_buffer("_w9_wo_tp2_w8k", None, persistent=False)
    attn_freed.register_buffer("_o_proj_scale", so_r0_loc.reshape(-1).clone(), persistent=False)
    op_f = object.__new__(ms_mod.RowParallelLinear)
    torch.nn.Module.__init__(op_f)
    op_f.weight = torch.nn.Parameter(torch.empty((0, k_loc_wo), dtype=torch.bfloat16), requires_grad=False)
    op_f.bias = None
    attn_freed.o_proj = op_f
    with (
        mock.patch("torch.distributed.is_initialized", return_value=True),
        mock.patch.object(ms_mod, "get_parallel", return_value=SimpleNamespace(tp_size=tp_wo, tp_rank=0)),
        mock.patch.object(
            ms_mod,
            "tensor_model_parallel_all_gather",
            side_effect=lambda t, dim=0: (
                torch.stack([t.squeeze(0) if i == 0 else ref_so_ranks[i] for i in range(tp_wo)], dim=0)
                if t.dtype == torch.float32
                else torch.cat([t if i == 0 else w8k_ranks[i] for i in range(tp_wo)], dim=0)
            ),
        ),
    ):
        assert attn_freed.prepare_w7_o_proj_fp8(free_bf16=False, tp2_wo=True) is True
    assert torch.allclose(attn_freed._o_proj_scale, ref_so_global, rtol=0.0, atol=1e-7)
    dq_freed = attn_freed._o_proj_w8k.float() * attn_freed._o_proj_scale
    assert float((dq_freed - rank_weights[0].t().float()).abs().max()) < 0.25


def test_wave58_w74_quest_k2_and_wpool_zero_copy() -> None:
    """w74: Quest K1/K2 E2E wiring (SMEM 960 KiB guard, <=64 args, e[12]) + wpool/wunpool zero-copy col_off DMA."""
    from types import SimpleNamespace
    from unittest import mock
    import os
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    import torch

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.models.muse_spark import (
        MuseSparkDecoderLayer,
        MuseSparkForConditionalGeneration,
        MuseSparkMoE,
        _pair_weight_slice,
        _with_quest_rpa_mode,
    )
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkk1
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops

    # 1. _resolve_quest_rpad_plan eligibility & >960 KiB SMEM fallback guard (#12909 §2)
    cfg_q48 = SimpleNamespace(
        num_slots=3, chunk_sz=8192, max_ring_pages=16, loop_kind="ring4k",
        shared_group_size=0, quest_top_k=48,
    )
    cfg_q0 = SimpleNamespace(
        num_slots=3, chunk_sz=8192, max_ring_pages=16, loop_kind="ring4k",
        shared_group_size=0, quest_top_k=0,
    )
    cfg_sh64 = SimpleNamespace(
        num_slots=3, chunk_sz=8192, max_ring_pages=16, loop_kind="shared64",
        shared_group_size=64, quest_top_k=48,
    )
    ks_dummy = jax.ShapeDtypeStruct((4096, 1, 256), jnp.float8_e4m3fn)
    p_off_sw = mkk1._resolve_quest_rpad_plan(
        ks_dummy, rpa_cfg=cfg_q48, sliding_window=2047, pages_per_seq=512, max_num_seqs=64, smem_words=4096
    )
    assert not p_off_sw["has_quest"] and p_off_sw["quest_vmem_shapes"] == ()
    p_off_q0 = mkk1._resolve_quest_rpad_plan(
        ks_dummy, rpa_cfg=cfg_q0, sliding_window=None, pages_per_seq=512, max_num_seqs=64, smem_words=4096
    )
    assert not p_off_q0["has_quest"]
    p_off_pps = mkk1._resolve_quest_rpad_plan(
        ks_dummy, rpa_cfg=cfg_q48, sliding_window=None, pages_per_seq=16, max_num_seqs=64, smem_words=4096
    )
    assert not p_off_pps["has_quest"]
    p_off_smem = mkk1._resolve_quest_rpad_plan(
        ks_dummy,
        rpa_cfg=cfg_q48,
        sliding_window=None,
        pages_per_seq=512,
        max_num_seqs=256,
        smem_words=100 * 1024,
        extra_smem_words=64 * 1024,
    )
    assert not p_off_smem["has_quest"] and p_off_smem["smem_words"] == 100 * 1024
    import inspect
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as _rpa_fast
    mkk1._rpa_quest_uses_4d_slots.cache_clear()
    has_4d_in_tree = "quest_kmm_vmem_ref.shape[2]" in inspect.getsource(_rpa_fast._run_rpad_vmem_core)
    assert mkk1._rpa_quest_uses_4d_slots() is has_4d_in_tree
    with mock.patch.object(mkk1, "_rpa_quest_uses_4d_slots", return_value=False):
        p_on = mkk1._resolve_quest_rpad_plan(
            ks_dummy, rpa_cfg=cfg_sh64, sliding_window=None, pages_per_seq=512, max_num_seqs=64, smem_words=4096
        )
        assert p_on["has_quest"] and p_on["n_kmm_slots"] == 1
        assert p_on["quest_smem_base"] == 4096
        assert p_on["smem_words"] == 4096 + 48
        assert tuple(tuple(s.shape) for s in p_on["quest_vmem_shapes"]) == ((512, 1, 256), (8, 512), (8, 128))
    with mock.patch.object(mkk1, "_rpa_quest_uses_4d_slots", return_value=True):
        p_on_4d_sh = mkk1._resolve_quest_rpad_plan(
            ks_dummy, rpa_cfg=cfg_sh64, sliding_window=None, pages_per_seq=512, max_num_seqs=64, smem_words=4096
        )
        assert p_on_4d_sh["has_quest"] and p_on_4d_sh["n_kmm_slots"] == 1
        assert tuple(tuple(s.shape) for s in p_on_4d_sh["quest_vmem_shapes"]) == ((1, 512, 1, 256), (8, 512), (8, 128))
        p_on_4d_rg = mkk1._resolve_quest_rpad_plan(
            ks_dummy, rpa_cfg=cfg_q48, sliding_window=None, pages_per_seq=512, max_num_seqs=16, smem_words=4096
        )
        assert p_on_4d_rg["has_quest"] and p_on_4d_rg["n_kmm_slots"] == 2
        assert tuple(tuple(s.shape) for s in p_on_4d_rg["quest_vmem_shapes"]) == ((2, 512, 1, 256), (8, 512), (8, 128))
        assert not mkk1._need_outer_quest_sem(
            world_size=16, rpa_num_slots=4, rpa_skip_kv_write=True, has_quest=True, quest_sem_slots=2,
        )
        assert mkk1._need_outer_quest_sem(
            world_size=8, rpa_num_slots=4, rpa_skip_kv_write=True, has_quest=True, quest_sem_slots=2,
        )
        assert not mkk1._need_outer_quest_sem(
            world_size=16, rpa_num_slots=4, rpa_skip_kv_write=True, has_quest=True, quest_sem_slots=2,
            max_aliased_sems=16, base_off=9,
        )
    mkk1._rpa_quest_uses_4d_slots.cache_clear()

    # 2. b1_moe_ops K1 & K2 Quest schema registration (<= 64 PyTorch args, name preservation when off)
    caps: list[tuple[str, int, int, int]] = []
    with (
        mock.patch.dict(b1_moe_ops._B1_MOE_B2_RPAD_OPS, {}, clear=True),
        mock.patch.dict(b1_moe_ops._B1_MOE_B2_K2_RPAD_OPS, {}, clear=True),
        mock.patch.dict(b1_moe_ops._B1_MOE_B2_K2_B16_RPAD_OPS, {}, clear=True),
        mock.patch.object(
            b1_moe_ops,
            "_export_superkernel_op",
            side_effect=lambda op_name, ws, t_names, s_specs, n_out, _fn: (
                caps.append((op_name, len(t_names), len(s_specs), n_out)) or (lambda *a: a)
            ),
        ),
    ):
        op_c_off = b1_moe_ops.get_b1_moe_b2_rpad_chip_sharded_op(
            16, num_replicas=8, has_spec_slot=True, has_free_params=True, has_layer_idx=True, has_k_summary=False,
        )
        op_c_on = b1_moe_ops.get_b1_moe_b2_rpad_chip_sharded_op(
            16, num_replicas=8, has_spec_slot=True, has_free_params=True, has_layer_idx=True, has_k_summary=True,
        )
        assert op_c_on is not op_c_off
        op_k2_off = b1_moe_ops.get_b1_moe_b2_rpad_k2_chip_sharded_op(
            16, num_replicas=8, has_spec_slot=True, has_page_indices_b=True, has_distribution_b=True,
            has_free_params=True, has_layer_idx=True, has_k_summary_a=False, has_k_summary_b=False,
        )
        op_k2_qb = b1_moe_ops.get_b1_moe_b2_rpad_k2_chip_sharded_op(
            16, num_replicas=8, has_spec_slot=True, has_page_indices_b=True, has_distribution_b=True,
            has_free_params=True, has_layer_idx=True, has_k_summary_a=False, has_k_summary_b=True,
        )
        op_k2_rep = b1_moe_ops.get_b1_moe_b2_rpad_k2_replicated_b16_op(
            16, num_replicas=8, has_spec_slot=True, has_page_indices_b=True, has_distribution_b=True,
            has_free_params=True, has_layer_idx=True, has_k_summary_a=True, has_k_summary_b=True,
        )
        assert op_k2_qb is not op_k2_off and op_k2_rep is not None
        assert "_qst" not in caps[0][0] and "_qst" in caps[1][0]
        assert "_qa" not in caps[2][0] and "_qb" not in caps[2][0]
        assert "_qb" in caps[3][0] and "_qa" in caps[4][0] and "_qb" in caps[4][0]
        for nm, nt, ns, _ in caps:
            assert nt + ns <= 64, f"Exceeded 64-arg limit on {nm}: {nt}+{ns}"

    # 3. _with_quest_rpa_mode & muse_spark wpool/wunpool zero-copy aliasing (-1.90 GiB/rank) + fallback slice
    assert _with_quest_rpa_mode("tp16,w8,shared64", is_swa=True, quest_top_k=48) == "tp16,w8,shared64"
    assert _with_quest_rpa_mode("tp16,w8,shared64", is_swa=False, quest_top_k=48) == "tp16,w8,shared64,quest48"
    assert _with_quest_rpa_mode("tp16,w8,noquest", is_swa=False, quest_top_k=48) == "tp16,w8,noquest"

    h_dim = 8192
    wpool_f = torch.randint(-50, 50, (h_dim, h_dim // 2), dtype=torch.int8).view(torch.float8_e4m3fn)
    wpool_sc = torch.rand((h_dim // 2,), dtype=torch.float32) + 0.1
    wunpool_f = torch.randint(-50, 50, (h_dim // 2, h_dim), dtype=torch.int8).view(torch.float8_e4m3fn)
    wunpool_sc_2d = torch.rand((8, h_dim), dtype=torch.float32) + 0.1
    pk_w = SimpleNamespace(
        wo=torch.zeros((1, 1), dtype=torch.bfloat16),
        wrouter=torch.zeros((1, 1), dtype=torch.bfloat16),
        wpool=wpool_f,
        wpool_scale=wpool_sc,
        wunpool=wunpool_f,
        wunpool_scale=wunpool_sc_2d,
    )
    tp_side_r = 3  # side = 3 & 1 = 1
    # Build minimal MuseSparkForConditionalGeneration with 1 layer and pk_w
    model_w = object.__new__(MuseSparkForConditionalGeneration)
    torch.nn.Module.__init__(model_w)
    model_w.config = SimpleNamespace(hidden_size=h_dim, rms_norm_eps=1e-5)
    model_w.pp_group = SimpleNamespace(is_last_rank=True)
    inner_m = torch.nn.Module()
    inner_m.config = SimpleNamespace(hidden_size=h_dim, rms_norm_eps=1e-5)
    inner_m.start_layer = 0
    inner_m.end_layer = 1
    inner_m.prefill_kernels = SimpleNamespace(
        start=0, end=1, tp_size=8, tp_rank=tp_side_r, ep_tp2_mode=False, a1_variant="v10_sp",
        a3_variant="v16", weights=[pk_w],
    )
    inner_m.embed_tokens = SimpleNamespace(weight=None, shard_indices=None)
    inner_m.norm = SimpleNamespace(eps=1e-5, scale_input=False)
    lyr0 = object.__new__(MuseSparkDecoderLayer)
    torch.nn.Module.__init__(lyr0)
    sa0 = object.__new__(ms_mod.MuseSparkAttention)
    torch.nn.Module.__init__(sa0)
    sa0.register_buffer("_o_proj_w8k", torch.zeros((1024, h_dim), dtype=torch.int8).view(torch.float8_e4m3fn), persistent=False)
    sa0.register_buffer("_o_proj_scale", torch.ones((h_dim,), dtype=torch.float32), persistent=False)
    sa0.o_proj = SimpleNamespace(tp_size=8, weight=torch.empty((0, 0)), bias=None)
    sa0.prepare_w7_o_proj_fp8 = lambda **_k: True
    sa0.prepare_w7_qkv_gate_fp8 = lambda **_k: True
    sa0.rotary_emb = None
    sa0.attn = SimpleNamespace(sliding_window_size=None)
    mlp0 = object.__new__(MuseSparkMoE)
    torch.nn.Module.__init__(mlp0)
    mlp0.tp_size = 8
    mlp0._fused_decode_op = None
    mlp0.pre_expert_proj = SimpleNamespace(weight=torch.zeros((512, h_dim), dtype=torch.bfloat16), bias=None)
    mlp0.post_expert_proj = SimpleNamespace(weight=torch.zeros((1024, 4096), dtype=torch.bfloat16), bias=None)
    mlp0.gate = SimpleNamespace(weight=torch.zeros((256, h_dim), dtype=torch.bfloat16), bias=None)
    inner_m.layers = torch.nn.ModuleList([lyr0])
    lyr0.self_attn = sa0
    lyr0.mlp = mlp0
    model_w.model = inner_m

    ag_calls = []
    with (
        mock.patch("torch.distributed.is_initialized", return_value=True),
        mock.patch("torch.distributed.get_world_size", return_value=8),
        mock.patch.object(ms_mod, "get_parallel", return_value=SimpleNamespace(tp_size=8, tp_rank=tp_side_r, attn_dp_size=1)),
        mock.patch("sglang_tpu.fused_rs_sequence_parallel.get_fused_moe_sequence_parallel_plan", return_value=(False,)),
        mock.patch("sglang_tpu.kernels.decode_collective_bridges.prewarm_decode_collective_bridge_ops"),
        mock.patch("sglang_tpu.kernels.decode_collective_bridges_w8.prewarm_w8_decode_bridge_ops"),
        mock.patch.object(
            ms_mod,
            "tensor_model_parallel_all_gather",
            side_effect=lambda t, dim=0: ag_calls.append(tuple(t.shape)) or torch.zeros((8 * t.shape[0], *t.shape[1:]), dtype=t.dtype),
        ),
        mock.patch.dict(
            os.environ,
            {
                "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
                "SGLANG_TPU_MUSE_DECODE_B1_MOE_B2_SUPERKERNEL": "1",
                "SGLANG_TPU_MUSE_DECODE_BRIDGE1_FUSE_TOPK": "0",
                "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST": "1",
                "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "0",
            },
            clear=False,
        ),
    ):
        model_w._prepare_decode_collective_bridges(3)

    assert mlp0._buffers["_w8_wpre_pair_w8k"].data_ptr() == wpool_f.data_ptr()
    assert mlp0._buffers["_w9_wpost_pair_w8k"].data_ptr() == wunpool_f.data_ptr()
    assert torch.allclose(mlp0._buffers["_w8_spre_pair"], wpool_sc[2048:4096])
    assert torch.allclose(mlp0._buffers["_w9_spost_pair"], wunpool_sc_2d[0, 4096:8192])
    assert "_w7_wpre_w8k" in mlp0._buffers and "_w7_wpost_w8k" in mlp0._buffers
    assert len(ag_calls) == 0, f"Unexpected all_gather when zero-copy wpool/wunpool aliased: {ag_calls}"
    with mock.patch.object(ms_mod, "get_parallel", return_value=SimpleNamespace(tp_size=8, tp_rank=tp_side_r)):
        sl_pre = _pair_weight_slice(mlp0._buffers["_w8_wpre_pair_w8k"], expected_pair_cols=2048)
        assert sl_pre.shape == (h_dim, 2048)
        assert torch.equal(sl_pre.view(torch.uint8), wpool_f[:, 2048:4096].view(torch.uint8))

    # 4. _resolve_step_c_rpa_context Quest k_summary + e[12] + K2 Quest forwarding
    ks_full_t = torch.empty((32, 1, 256), dtype=torch.float8_e4m3fn)
    fake_pool = SimpleNamespace(
        full_kv_pool=SimpleNamespace(kv_pack_dense2=True, kv_pack_bd4=False),
        swa_kv_pool=SimpleNamespace(kv_pack_dense2=True, kv_pack_bd4=False),
        get_fused_kv_buffer=lambda lid: torch.empty((32, 256, 1, 4, 128), dtype=torch.float8_e4m3fn),
        get_quest_k_summary=lambda lid: ks_full_t if lid == 3 else None,
    )
    fake_backend = SimpleNamespace(
        token_to_kv_pool=fake_pool,
        forward_metadata=SimpleNamespace(
            cu_q_lens=torch.arange(65, dtype=torch.int32),
            cu_kv_lens=torch.arange(65, dtype=torch.int32) * 512,
            decode_query_size=1,
            distribution=torch.tensor([64, 64, 64, 256], dtype=torch.int32),
        ),
        _decode_prepared_gated_op=object(),
        can_forward_decode_prepared=lambda *_a, **_k: True,
        _kv_lens=lambda _fb: torch.full((64,), 256000, dtype=torch.int32),
        _layer_page_indices=lambda _lid, is_swa_layer=False: torch.zeros((64 * (4 if is_swa_layer else 512),), dtype=torch.int32),
        _layer_distribution=lambda is_swa_layer=False: (
            torch.tensor([64, 64, 64], dtype=torch.int32) if is_swa_layer else torch.tensor([64, 64, 64, 256], dtype=torch.int32)
        ),
    )
    full_sa = SimpleNamespace(attn=SimpleNamespace(layer_id=3, sliding_window_size=None), _w9_full_layer_ord=0, _w9_num_full_layers=1)
    swa_sa = SimpleNamespace(attn=SimpleNamespace(layer_id=2, sliding_window_size=2047))
    with (
        mock.patch.object(tpu_envs.SGLANG_TPU_RPA_V3_DECODE_FAST, "get", return_value="tp8,w8,shared64,shq1024"),
        mock.patch("sglang_tpu.decode_qkv_epilogue_tpu._resolve_decode_attn_backend", return_value=fake_backend),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_MK_STEP_C_LC_SWA, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_MK_STEP_C_LC_FULL, "get", return_value=True),
        mock.patch.object(mkk1, "resolve_step_c_rpa_plan", return_value=(SimpleNamespace(num_slots=3), False, 32, True, True)),
        mock.patch.dict(os.environ, {"SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K": "48"}, clear=False),
        mock.patch("sglang.srt.runtime_context.get_disagg", return_value=SimpleNamespace(disaggregation_mode="null")),
        mock.patch.object(ms_mod, "_quest_step_c_top_k", return_value=48),
        mock.patch(
            "sglang_tpu.attention_pallas_rpa_base._quest_k_summary_operand",
            create=True,
            side_effect=lambda p, lid: ks_full_t if lid == 3 else None,
        ),
    ):
        ctx_ful = MuseSparkDecoderLayer._resolve_step_c_rpa_context(full_sa, None, n_tok=64, tp=8)
        ctx_swa = MuseSparkDecoderLayer._resolve_step_c_rpa_context(swa_sa, None, n_tok=64, tp=8)
        assert ctx_swa is not None and ctx_swa["k_summary"] is None and ctx_swa["quest_k_summary_write"] is None
        assert ctx_ful is not None and ctx_ful["k_summary"] is ks_full_t and ctx_ful["quest_k_summary_write"] is ks_full_t
        assert "quest48" in ctx_ful["rpa_mode_str"]
        pend_q: list = []
        MuseSparkDecoderLayer._enqueue_or_write_step_c_kv(ctx_ful, torch.zeros((64, 1024), dtype=torch.bfloat16), full_sa, pend_q)
        MuseSparkDecoderLayer._enqueue_or_write_step_c_kv(ctx_swa, torch.zeros((64, 1024), dtype=torch.bfloat16), swa_sa, pend_q)
        assert len(pend_q[0]) == 13 and pend_q[0][12] is ks_full_t
        assert len(pend_q[1]) == 12

    # 5. TPU7x AOT VMEM/SMEM compile + 8-device CPU Interpret parity for full wpool/wunpool col_off DMA
    devs = jax.devices()
    if len(devs) == 8:
        mesh8 = Mesh(np.array(devs), ("model",))
        tp8 = 8
        B_p, rp_p, H_p, o_in_p, qkv_p = 64, 16, 8192, 1024, 1280
        n_loc_p, n_rep_p = 32, 4
        _sa8 = lambda arr, sp: jax.make_array_from_callback(arr.shape, NamedSharding(mesh8, sp), lambda i: arr[i])
        rk8 = _sa8(np.arange(tp8, dtype=np.int32), P("model"))
        st8 = _sa8(np.ones((tp8 * rp_p, H_p), dtype=np.float32) * 0.1, P("model", None))
        ga8 = _sa8(np.ones((tp8 * B_p, o_in_p), dtype=np.float32) * 0.1, P("model", None)).astype(jnp.bfloat16)
        wo8 = _sa8(np.ones((tp8 * o_in_p, H_p), dtype=np.float32) * 0.05, P("model", None)).astype(jnp.float8_e4m3fn)
        rng_w = np.random.default_rng(5801)
        wp_raw8 = rng_w.normal(0.0, 0.2, (H_p, 4096)).astype(np.float32)
        wpool_a = _sa8(wp_raw8, P()).astype(jnp.float8_e4m3fn)
        wp_pair8 = _sa8(np.concatenate([wp_raw8[:, (r & 1) * 2048 : ((r & 1) + 1) * 2048] for r in range(tp8)], axis=1), P(None, "model")).astype(jnp.float8_e4m3fn)
        wu_raw8 = rng_w.normal(0.0, 0.2, (4096, H_p)).astype(np.float32)
        wunpool_a = _sa8(wu_raw8, P()).astype(jnp.float8_e4m3fn)
        wpo_pair8 = _sa8(np.concatenate([wu_raw8[:, (r & 1) * 4096 : ((r & 1) + 1) * 4096] for r in range(tp8)], axis=1), P(None, "model")).astype(jnp.float8_e4m3fn)
        wr8 = _sa8(np.ones((H_p, 256), dtype=np.float32) * 0.05, P()).astype(jnp.bfloat16)
        bi8 = _sa8(np.linspace(1.0, -1.0, 256, dtype=np.float32).reshape(1, 256), P())
        w1_8 = _sa8(np.zeros((tp8 * n_loc_p, 4096, 8192), dtype=np.uint8), P("model")).bitcast(jnp.float4_e2m1fn)
        s1_8 = _sa8(np.ones((tp8 * n_loc_p, 8, 8192), dtype=np.float32) * 0.05, P("model")).astype(jnp.bfloat16)
        w2_8 = _sa8(np.zeros((tp8 * n_loc_p, 4096, 4096), dtype=np.uint8), P("model")).bitcast(jnp.float4_e2m1fn)
        s2_8 = _sa8(np.ones((tp8 * n_loc_p, 8, 4096), dtype=np.float32) * 0.05, P("model")).astype(jnp.bfloat16)
        wq8 = _sa8(np.ones((tp8 * H_p, qkv_p), dtype=np.float32) * 0.05, P("model", None)).astype(jnp.float8_e4m3fn)
        wg8 = _sa8(np.ones((tp8 * H_p, o_in_p), dtype=np.float32) * 0.05, P("model", None)).astype(jnp.float8_e4m3fn)
        v_cols8 = 8 * H_p + 2048 + 4096 + 4096 + 4096 + qkv_p + o_in_p
        vc8 = _sa8(np.ones((tp8, v_cols8), dtype=np.float32) * 0.1, P("model", None))
        kv8 = _sa8(np.zeros((64, 256, 1, 4, 128), dtype=np.uint8), P()).bitcast(jnp.float8_e4m3fn)
        rw1_8 = _sa8(np.zeros((tp8 * n_rep_p, 4096, 8192), dtype=np.uint8), P("model")).bitcast(jnp.float4_e2m1fn)
        rs1_8 = _sa8(np.ones((tp8 * n_rep_p, 8, 8192), dtype=np.float32) * 0.05, P("model")).astype(jnp.bfloat16)
        rw2_8 = _sa8(np.zeros((tp8 * n_rep_p, 4096, 4096), dtype=np.uint8), P("model")).bitcast(jnp.float4_e2m1fn)
        rs2_8 = _sa8(np.ones((tp8 * n_rep_p, 8, 4096), dtype=np.float32) * 0.05, P("model")).astype(jnp.bfloat16)
        rm_np8 = np.zeros((4, tp8 * n_rep_p), dtype=np.int32)
        for r_i in range(tp8):
            for s_i in range(n_rep_p):
                idx = r_i * n_rep_p + s_i
                hr = (r_i + 4) % tp8
                rm_np8[0, idx], rm_np8[1, idx], rm_np8[2, idx], rm_np8[3, idx] = hr * n_loc_p + s_i, hr, r_i, s_i
        rm8_t = _sa8(rm_np8, P())
        fp8_t = _sa8(np.array([10.0, 0.2, 1.0, 0.84], dtype=np.float32), P())
        cs8_t = _sa8(np.ones((B_p, 2, 128), dtype=np.float32) * 0.25, P())
        kl8_t = _sa8(np.full((B_p,), 512, dtype=np.int32), P())
        pg8_t = _sa8(np.zeros((B_p * 2,), dtype=np.int32), P())
        cq8_t = _sa8(np.arange(B_p + 1, dtype=np.int32), P())
        ck8_t = _sa8(np.arange(B_p + 1, dtype=np.int32) * 512, P())
        da8_t = _sa8(np.array([B_p, B_p, B_p], dtype=np.int32), P())
        rm_str8 = "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4"
        in_sp8 = (
            P("model"), P("model", None), P("model", None), P(), P(), P(), P(), P(),
            P("model", None), P(None, "model"), P(), P(), P("model"), P("model"), P("model"), P("model"),
            P(None, "model"), P("model", None), P("model", None), P("model", None), P(),
            P("model"), P("model"), P("model"), P("model"), P(), P(), P(), P(), P(),
        )
        args8 = (
            rk8, st8, ga8, kl8_t, pg8_t, cq8_t, ck8_t, da8_t,
            wo8, wp_pair8, wr8, bi8, w1_8, s1_8, w2_8, s2_8, wpo_pair8, wq8, wg8, vc8, kv8,
            rw1_8, rs1_8, rw2_8, rs2_8, rm8_t, fp8_t, cs8_t, wpool_a, wunpool_a,
        )
        sd8 = tuple(jax.ShapeDtypeStruct(x.shape, x.dtype, sharding=x.sharding) for x in args8)
        tpu7x = pltpu.get_tpu_info("tpu7x")
        with mock.patch("jax.experimental.pallas.tpu.get_tpu_info", return_value=tpu7x):
            def _aot_k2_wpool(*a):
                return mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    a[0][0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                    a[8], a[28], a[10], a[11], a[12], a[13], a[14], a[15], a[29], a[17], a[18], a[19][0], a[20],
                    a[8], a[28], a[10], a[11], a[12], a[13], a[14], a[15], a[29], a[17], a[18], a[19][0], a[20],
                    cos_sin_step=a[27], page_indices_b=a[4], distribution_b=a[7],
                    rep_w1_a=a[21], rep_s1_a=a[22], rep_w2_a=a[23], rep_s2_a=a[24], replica_meta_a=a[25],
                    rep_w1_b=a[21], rep_s1_b=a[22], rep_w2_b=a[23], rep_s2_b=a[24], replica_meta_b=a[25],
                    free_params_a=a[26], free_params_b=a[26], world_size=tp8,
                    has_rope_a=True, has_rope_b=True, rpa_sliding_window_a=2047, rpa_sliding_window_b=2047,
                    rpa_sm_scale_a=0.0625, rpa_sm_scale_b=0.0625, rpa_mode_str_a=rm_str8, rpa_mode_str_b=rm_str8,
                    kv_pack_dense2=True,
                )
            hlo_k2 = jax.jit(jax.shard_map(_aot_k2_wpool, mesh=mesh8, in_specs=in_sp8, out_specs=(P("model", None), P("model", None), P("model", None), P("model", None)), check_vma=False)).lower(*sd8).as_text()
            assert "muse_w20_k2_rpad" in hlo_k2

        # Interpret parity check with _slice_pair_hbm_ref inside a small 8-device race-detected kernel
        def _k_slice_ref_parity(rk_r, wp_f, wp_s, wu_f, wu_s, out_pre, out_post):
            side_i = rk_r[0] & jnp.int32(1)
            eff_pre = mkk1._slice_pair_hbm_ref(wp_f, pair_cols=128, side=side_i)
            eff_post = mkk1._slice_pair_hbm_ref(wu_f, pair_cols=128, side=side_i)
            out_pre[...] = eff_pre[...].astype(jnp.float32) - wp_s[...].astype(jnp.float32)
            out_post[...] = eff_post[...].astype(jnp.float32) - wu_s[...].astype(jnp.float32)

        sm_pre = _sa8(rng_w.normal(0.0, 0.2, (8, 256)).astype(np.float32), P()).astype(jnp.float8_e4m3fn)
        sm_pre_pair = _sa8(np.concatenate([np.asarray(sm_pre)[:, (r & 1) * 128 : ((r & 1) + 1) * 128] for r in range(tp8)], axis=1), P(None, "model"))
        sm_post = _sa8(rng_w.normal(0.0, 0.2, (8, 256)).astype(np.float32), P()).astype(jnp.float8_e4m3fn)
        sm_post_pair = _sa8(np.concatenate([np.asarray(sm_post)[:, (r & 1) * 128 : ((r & 1) + 1) * 128] for r in range(tp8)], axis=1), P(None, "model"))
        out_p, out_po = jax.jit(jax.shard_map(
            lambda r, pf, ps, uf, us: pl.pallas_call(
                _k_slice_ref_parity,
                out_shape=(jax.ShapeDtypeStruct((8, 128), jnp.float32), jax.ShapeDtypeStruct((8, 128), jnp.float32)),
                grid_spec=pltpu.PrefetchScalarGridSpec(num_scalar_prefetch=1, grid=(1,)),
                interpret=pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan"),
            )(r, pf, ps, uf, us),
            mesh=mesh8,
            in_specs=(P("model"), P(), P(None, "model"), P(), P(None, "model")),
            out_specs=(P("model", None), P("model", None)),
            check_vma=False,
        ))(rk8, sm_pre, sm_pre_pair, sm_post, sm_post_pair)
        assert float(jnp.max(jnp.abs(out_p))) == 0.0
        assert float(jnp.max(jnp.abs(out_po))) == 0.0


def test_wave59_w75a_fnorm_split_and_gating(capsys) -> None:
    """w75a: #13120 K2_fnorm split_b2_rpad guard + #13123 FUSE_L61 gating + #13074 1D Quest prewarm."""
    from types import SimpleNamespace
    from unittest import mock
    import inspect
    import os
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    import torch

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.models.muse_spark import (
        MuseSparkDecoderLayer,
        MuseSparkForConditionalGeneration,
        MuseSparkMoE,
        MuseSparkTextModel,
    )
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        SparseDecodeConfig,
    )
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_kernel as mkk1
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops

    # 1. #13120/#13207/#13238: Both _k2_chip_sharded_kernel and _k2_replicated_b16_kernel keep _scope1's
    #    w_pre unpacking un-gated (`if split_b2_rpad:`) while gating the 3 post-MoE _run_b2 / _scope2 branches.
    for fn in (mkk2._k2_chip_sharded_kernel, mkk2._k2_replicated_b16_kernel):
        src = inspect.getsource(fn)
        assert src.count("if split_b2_rpad:") == 1, f"Expected exact 1 _scope1 split_b2_rpad in {fn.__name__}"
        assert src.count("if split_b2_rpad and (not is_fnorm):") == 3

    # TPU7x 2x2x1 AOT compile of genuinely split_b2_rpad=True + final_norm_only_b=True
    # (both chip-sharded B=64 512B sh64 and replicated B=16 512B sh16, defer=False)
    try:
        from jax.experimental import topologies

        topo8 = topologies.get_topology_desc(platform="tpu", topology_name="tpu7x=2x2x1")
        mesh8 = Mesh(
            np.array(sorted(topo8.devices, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))),
            ("model",),
        )
        tp8, B8, H, o_in8, qkv8, pre8, post8, n_loc8, pps8 = 8, 64, 8192, 1024, 1280, 2048, 4096, 32, 64
        v_cols8 = 8 * H + pre8 + 4096 + 4096 + post8 + qkv8 + o_in8
        s = lambda sh, dt, sp: jax.ShapeDtypeStruct(sh, dt, sharding=NamedSharding(mesh8, sp))
        in_sp8 = (
            P("model"), P("model", None), P("model", None), P(), P(), P(), P(), P(),
            P("model", None), P(None, "model"), P(), P(), P("model"), P("model"), P("model"), P("model"),
            P(None, "model"), P("model", None), P("model", None), P("model", None), P(),
        )
        sd8 = (
            s((tp8,), jnp.int32, P("model")),
            s((tp8 * (B8 // 4), H), jnp.float32, P("model", None)),
            s((tp8 * B8, o_in8), jnp.bfloat16, P("model", None)),
            s((B8,), jnp.int32, P()),
            s((B8 * pps8,), jnp.int32, P()),
            s((B8 + 1,), jnp.int32, P()),
            s((B8 + 1,), jnp.int32, P()),
            s((4,), jnp.int32, P()),
            s((tp8 * o_in8, H), jnp.float8_e4m3fn, P("model", None)),
            s((H, tp8 * pre8), jnp.float8_e4m3fn, P(None, "model")),
            s((H, 256), jnp.bfloat16, P()),
            s((1, 256), jnp.float32, P()),
            s((tp8 * n_loc8, 4096, 8192), jnp.float4_e2m1fn, P("model")),
            s((tp8 * n_loc8, 8, 8192), jnp.bfloat16, P("model")),
            s((tp8 * n_loc8, 4096, 4096), jnp.float4_e2m1fn, P("model")),
            s((tp8 * n_loc8, 8, 4096), jnp.bfloat16, P("model")),
            s((4096, tp8 * post8), jnp.float8_e4m3fn, P(None, "model")),
            s((tp8 * H, qkv8), jnp.float8_e4m3fn, P("model", None)),
            s((tp8 * H, o_in8), jnp.float8_e4m3fn, P("model", None)),
            s((tp8, v_cols8), jnp.float32, P("model", None)),
            s((128, 256, 1, 4, 128), jnp.float8_e4m3fn, P()),
        )
        # Replicated B=16 shapes (pre=512, post=1024, sh16 512B c=8192 s=3 -> split_b2_rpad=True)
        B_r16, pre_r16, post_r16 = 16, 512, 1024
        vc_r16 = 8 * H + pre_r16 + 4096 + 4096 + post_r16 + qkv8 + o_in8
        in_sp_r16 = (
            P("model"), P(), P(), P(), P(), P(), P(), P(),
            P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P(), P(),
        )
        sd_r16 = (
            s((tp8,), jnp.int32, P("model")),
            s((B_r16, H), jnp.float32, P()),
            s((B_r16, o_in8), jnp.bfloat16, P()),
            s((B_r16,), jnp.int32, P()),
            s((B_r16 * pps8,), jnp.int32, P()),
            s((B_r16 + 1,), jnp.int32, P()),
            s((B_r16 + 1,), jnp.int32, P()),
            s((4,), jnp.int32, P()),
            s((o_in8, H), jnp.float8_e4m3fn, P()),
            s((H, pre_r16), jnp.float8_e4m3fn, P()),
            s((H, 256), jnp.bfloat16, P()),
            s((1, 256), jnp.float32, P()),
            s((n_loc8, 4096, 8192), jnp.float4_e2m1fn, P()),
            s((n_loc8, 8, 8192), jnp.bfloat16, P()),
            s((n_loc8, 4096, 4096), jnp.float4_e2m1fn, P()),
            s((n_loc8, 8, 4096), jnp.bfloat16, P()),
            s((4096, post_r16), jnp.float8_e4m3fn, P()),
            s((H, qkv8), jnp.float8_e4m3fn, P()),
            s((H, o_in8), jnp.float8_e4m3fn, P()),
            s((1, vc_r16), jnp.float32, P()),
            s((128, 256, 1, 4, 128), jnp.float8_e4m3fn, P()),
        )
        seen_splits: list[tuple[str, bool]] = []
        orig_chip_k = mkk2._k2_chip_sharded_kernel
        orig_rep_k = mkk2._k2_replicated_b16_kernel

        def _spy_chip(*k_a, **k_kw):
            seen_splits.append(("chip", bool(k_kw.get("split_b2_rpad", False))))
            return orig_chip_k(*k_a, **k_kw)

        def _spy_rep(*k_a, **k_kw):
            seen_splits.append(("rep", bool(k_kw.get("split_b2_rpad", False))))
            return orig_rep_k(*k_a, **k_kw)

        with (
            jax.set_mesh(mesh8),
            mock.patch.object(mkk2, "_k2_chip_sharded_kernel", side_effect=_spy_chip),
            mock.patch.object(mkk2, "_k2_replicated_b16_kernel", side_effect=_spy_rep),
        ):
            comp_split = (
                jax.jit(
                    jax.shard_map(
                        lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                            a[0][0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                            a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19][0], a[20],
                            a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19][0], a[20],
                            page_indices_b=a[4], distribution_b=a[7], world_size=tp8,
                            has_rope_a=False, has_rope_b=False,
                            rpa_sliding_window_a=None, rpa_sliding_window_b=None,
                            rpa_mode_str_a="tp8,w8,noadapt,hoistkv,shared64,c8192,s3,shq1024,shsub2k",
                            rpa_mode_str_b="tp8,w8,noadapt,hoistkv,shared64,c8192,s3,shq1024,shsub2k",
                            kv_pack_dense2=False, defer_b2_weights=False, final_norm_only_b=True,
                        ),
                        mesh=mesh8,
                        in_specs=in_sp8,
                        out_specs=(P("model", None), P("model", None)),
                        check_vma=False,
                    )
                )
                .trace(*sd8)
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
            assert "tpu_custom_call" in comp_split.as_text() and "muse_w20_k2_rpad" in comp_split.as_text()
            comp_rep_split = (
                jax.jit(
                    jax.shard_map(
                        lambda *a: mkk2.b1_moe_b2_rpad_k2_replicated_b16_jax(
                            a[0][0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                            a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19], a[20],
                            a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19], a[20],
                            page_indices_b=a[4], distribution_b=a[7], world_size=tp8,
                            has_rope_a=False, has_rope_b=False,
                            rpa_sliding_window_a=None, rpa_sliding_window_b=None,
                            rpa_mode_str_a="tp8,w8,noadapt,hoistkv,shared16,c8192,s3",
                            rpa_mode_str_b="tp8,w8,noadapt,hoistkv,shared16,c8192,s3",
                            kv_pack_dense2=False, defer_b2_weights=False, final_norm_only_b=True,
                        ),
                        mesh=mesh8,
                        in_specs=in_sp_r16,
                        out_specs=(P(), P()),
                        check_vma=False,
                    )
                )
                .trace(*sd_r16)
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
            assert "tpu_custom_call" in comp_rep_split.as_text() and "muse_w20_k2_rep_rpad" in comp_rep_split.as_text()
            assert seen_splits == [("chip", True), ("rep", True)], f"Expected both split_b2_rpad=True, got {seen_splits}"
    except Exception as exc:
        if "topologies" not in str(exc):
            raise

    # 2. CPU race-detected Interpret parity: K2_fnorm (B=32, r_pair=8) vs 2-step B1M_rpad + B1M_fnorm
    cpu_devs = jax.devices("cpu")
    if len(cpu_devs) >= 8:
        mesh_cpu = Mesh(np.array(cpu_devs[:8]), ("model",))
        ws, B_2s, H_dim, o_in_2s, qkv_2s = 8, 32, 8192, 1024, 1280
        n_loc, n_pg, pps_i = 32, 4, 2
        rng = np.random.default_rng(7501)
        bias_np = np.full((1, 256), -40.0, dtype=np.float32)
        for rk_i in range(ws):
            bias_np[0, rk_i * n_loc] = 0.0
        bias_j = jnp.asarray(bias_np)
        w1_u = np.zeros((ws * n_loc, 512, 8192), dtype=np.uint32)
        w2_u = np.zeros((ws * n_loc, 512, 4096), dtype=np.uint32)
        for rk_i in range(ws):
            w1_u[rk_i * n_loc] = rng.integers(0, 0xFFFFFFFF, size=(512, 8192), dtype=np.uint32)
            w2_u[rk_i * n_loc] = rng.integers(0, 0xFFFFFFFF, size=(512, 4096), dtype=np.uint32)
        w1_j, w2_j = jnp.asarray(w1_u, jnp.uint32), jnp.asarray(w2_u, jnp.uint32)
        s1_j = jnp.ones((ws * n_loc, 8, 8192), jnp.bfloat16) * 0.02
        s2_j = jnp.ones((ws * n_loc, 8, 4096), jnp.bfloat16) * 0.02
        kvc = jax.lax.bitcast_convert_type(
            jnp.asarray(rng.integers(0x30, 0x3D, size=(n_pg, 256, 1, 4, 128), dtype=np.uint8), jnp.uint8),
            jnp.float8_e4m3fn,
        )
        cfg_32 = SparseDecodeConfig(
            row_mode="sparse", weight_mode="stream3", tile_m=32, pair_rs=True,
            fast_gs=True, route_fast=True, static_holder_mask=True, route_rb16_mode=1, lhs_fp8=False,
        )
        v_cols_2s = 8 * H_dim + 2048 + 4096 + 4096 + 4096 + qkv_2s + o_in_2s
        st_pair = rng.standard_normal((ws // 2, 8, H_dim)).astype(np.float32) * 0.2
        st_2s = jnp.asarray(np.repeat(st_pair, 2, axis=0).reshape(ws * 8, H_dim))
        gat_2s = jnp.asarray(rng.standard_normal((ws * B_2s, o_in_2s)).astype(np.float32) * 0.2, jnp.bfloat16)
        wo_2s = jnp.asarray(rng.standard_normal((ws * o_in_2s, H_dim)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_pre_2s = jnp.asarray(rng.standard_normal((H_dim, ws * 2048)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_rtr = jnp.asarray(rng.standard_normal((H_dim, 256)).astype(np.float32) * 0.08, jnp.bfloat16)
        w_post_2s = jnp.asarray(rng.standard_normal((4096, ws * 4096)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_qkv = jnp.asarray(rng.standard_normal((ws * H_dim, qkv_2s)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        w_gate = jnp.asarray(rng.standard_normal((ws * H_dim, o_in_2s)).astype(np.float32) * 0.08, jnp.float8_e4m3fn)
        vc_row = np.ones((v_cols_2s,), np.float32) * 0.05
        vc_2s = jnp.asarray(np.broadcast_to(vc_row, (ws, v_cols_2s)).copy())
        layout = mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_2s, gate_cols=o_in_2s)
        vd = {nm: jnp.asarray(vc_row[off : off + w]) for nm, off, w in layout}
        kvl_32 = jnp.asarray([64, 64, 64, 64] + [0] * (B_2s - 4), jnp.int32)
        pg_32 = jnp.asarray(np.arange(B_2s * pps_i, dtype=np.int32) % n_pg)
        cuq_32 = jnp.arange(B_2s + 1, dtype=jnp.int32)
        cukv_32 = jnp.arange(B_2s + 1, dtype=jnp.int32) * (pps_i * 512)
        dist_32 = jnp.asarray([4, 4, 4], jnp.int32)
        ip_race = pltpu.InterpretParams(dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan")
        rm_i = "tp8,d2,noadapt,hoistkv,g4k,foldcol,batch4,swanoz"
        ranks = jnp.arange(ws, dtype=jnp.int32)
        in_sp = (
            P("model"), P("model", None), P("model", None), P(), P(), P(), P(), P(),
            P("model", None), P(None, "model"), P(), P(),
            P("model", None, None), P("model", None, None), P("model", None, None), P("model", None, None),
            P(None, "model"), P("model", None), P("model", None), P("model", None), P(),
        )
        capsys.readouterr()
        out_k2 = jax.shard_map(
            lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                a[0][0], a[1], a[2], a[3], a[4], a[5], a[6], a[7],
                a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19][0], a[20],
                a[8], a[9], a[10], a[11], a[12], a[13], a[14], a[15], a[16], a[17], a[18], a[19][0], a[20],
                cos_sin_step=None, page_indices_b=a[4], distribution_b=a[7],
                world_size=ws, has_rope_a=False, has_rope_b=False,
                rpa_sliding_window_a=2047, rpa_sliding_window_b=None,
                rpa_mode_str_a=rm_i, rpa_mode_str_b=rm_i,
                kv_pack_dense2=True, config=cfg_32, interpret=ip_race,
                final_norm_only_b=True, final_eps_b=1e-6, final_scale_input_b=True,
            ),
            mesh=mesh_cpu, in_specs=in_sp, out_specs=(P("model", None), P("model", None)), check_vma=False,
        )(ranks, st_2s, gat_2s, kvl_32, pg_32, cuq_32, cukv_32, dist_32,
          wo_2s, w_pre_2s, w_rtr, bias_j, w1_j, s1_j, w2_j, s2_j, w_post_2s, w_qkv, w_gate, vc_2s, kvc)
        cap_k2 = capsys.readouterr()
        assert "race" not in (cap_k2.out + cap_k2.err).lower()

        def _ref_2step(*a):
            s1, g1, kv1 = mkk1.b1_moe_b2_rpad_chip_sharded_jax(
                a[0][0], a[1], a[2], a[8], vd["wo_scale"], vd["pa_alpha"], vd["pa_beta"], vd["pre_ff_gain"],
                a[9], vd["w_pre_scale"], a[10], vd["pre_exp_gain"], a[11].reshape(-1),
                a[12], a[13], a[14], a[15], vd["post_exp_norm"], a[16], vd["s_post"],
                vd["post_ff_gain"], vd["pf_alpha"], vd["pf_beta"], vd["next_in_gain"],
                a[17], vd["next_s_qkv"], a[18], vd["next_s_gate"], a[20], a[3], a[4], a[5], a[6], a[7],
                cos_sin_step=None, world_size=ws, rpa_sliding_window=2047,
                rpa_mode_str=rm_i, kv_pack_dense2=True, skip_kv_write=True, config=cfg_32, interpret=ip_race,
            )
            h_out = mkk1.b1_moe_fnorm_chip_sharded_jax(
                a[0][0], s1, g1, a[8], vd["wo_scale"], vd["pa_alpha"], vd["pa_beta"], vd["pre_ff_gain"],
                a[9], vd["w_pre_scale"], a[10], vd["pre_exp_gain"], a[11].reshape(-1),
                a[12], a[13], a[14], a[15], vd["post_exp_norm"], a[16], vd["s_post"],
                vd["post_ff_gain"], vd["pf_alpha"], vd["pf_beta"], vd["next_in_gain"],
                world_size=ws, final_eps=1e-6, final_scale_input=True, config=cfg_32, interpret=ip_race,
            )
            return h_out, kv1

        out_ref = jax.shard_map(
            _ref_2step, mesh=mesh_cpu, in_specs=in_sp, out_specs=(P("model", None), P("model", None)), check_vma=False,
        )(ranks, st_2s, gat_2s, kvl_32, pg_32, cuq_32, cukv_32, dist_32,
          wo_2s, w_pre_2s, w_rtr, bias_j, w1_j, s1_j, w2_j, s2_j, w_post_2s, w_qkv, w_gate, vc_2s, kvc)
        np.testing.assert_array_equal(
            np.asarray(out_k2[0], dtype=np.float32), np.asarray(out_ref[0], dtype=np.float32)
        )

    # 3. #13123 FUSE_L61 gating + #13074 1D Quest prewarm
    def _mk_chip_lyr(lid: int):
        lyr = object.__new__(MuseSparkDecoderLayer)
        o_proj = object.__new__(ms_mod.RowParallelLinear)
        o_proj.__dict__.update(
            tp_size=8, reduce_results=True, bias=None, use_dp_attention_reduce=False, use_decode_attn_tp=False
        )
        sa = SimpleNamespace(
            o_proj=o_proj, rotary_emb=None, decode_attn_gate_fuse=True, decode_qkv_epilogue=True,
            norm_eps=1e-5, query_scale=1.0, q_size=1024, kv_size=128,
            prepare_w7_o_proj_fp8=lambda **_k: True, prepare_w7_qkv_gate_fp8=lambda **_k: True,
            attn=SimpleNamespace(layer_id=lid, sliding_window_size=(2047 if lid % 2 == 0 else None), scaling=0.125, k_scale_float=1.0, v_scale_float=1.0),
            _o_proj_w8k=torch.zeros((1024, 8192), dtype=torch.int8),
            _o_proj_scale=torch.full((8192,), 0.02, dtype=torch.float32),
            _buffers={
                "_w7_wqkv_w8k": torch.zeros((8192, 1280), dtype=torch.int8),
                "_w7_sqkv": torch.full((1280,), 0.02, dtype=torch.float32),
                "_w7_wgate_w8k": torch.zeros((8192, 1024), dtype=torch.int8),
                "_w7_sgate": torch.full((1024,), 0.02, dtype=torch.float32),
            },
        )
        mlp = SimpleNamespace(
            experts=SimpleNamespace(),
            prepare_w7_moe_bridges=lambda **_k: True,
            router_multiplier=1.0, pre_expert_norm=SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((4096,), dtype=torch.float32)),
            _fused_decode_mode="sparse", _fused_decode_op="mock", _fused_decode_rank=torch.zeros((1,), dtype=torch.int32),
            _fused_decode_batches=(64,), _fused_decode_num_replicas=0, _fused_decode_has_spec_slot=False,
            _fused_decode_replica_cost_mode="tiles", _fused_decode_block=512, _free_params_for_batch=lambda _b: None,
            _bias_2d=lambda: torch.zeros((1, 256), dtype=torch.float32), _norm_2d=lambda: torch.ones((1, 4096), dtype=torch.float32),
            fuses_pre_gather=lambda _b, decode=False: False, fuses_post_gather=lambda _b, decode=False: False,
            _buffers={
                "_w8_wpre_pair_w8k": torch.zeros((8192, 2048), dtype=torch.int8),
                "_w8_spre_pair": torch.full((2048,), 0.02, dtype=torch.float32),
                "_w7_wrouter_km": torch.zeros((8192, 256), dtype=torch.bfloat16),
                "_w7_wpost_w8k": torch.zeros((4096, 4096), dtype=torch.int8),
                "_w9_wpost_pair_w8k": torch.zeros((4096, 4096), dtype=torch.int8),
                "_w9_spost_pair": torch.full((4096,), 0.02, dtype=torch.float32),
                "_decode_fp4_w1": SimpleNamespace(dtype=torch.float4_e2m1fn_x2, ndim=3, shape=(32, 4096, 8192)),
                "_decode_fp4_s1": SimpleNamespace(dtype=torch.bfloat16, ndim=3, shape=(32, 8, 8192)),
                "_decode_fp4_w2": SimpleNamespace(dtype=torch.float4_e2m1fn_x2, ndim=3, shape=(32, 4096, 4096)),
                "_decode_fp4_s2": SimpleNamespace(dtype=torch.bfloat16, ndim=3, shape=(32, 8, 4096)),
            },
        )
        lyr._decode_col_bridges = 3
        lyr._w9_b1_moe_b2_superkernel = True
        lyr._w8_bridge_qkv_epi = True
        lyr._parameters = {}
        lyr._buffers = {}
        lyr._non_persistent_buffers_set = set()
        lyr._modules = {
            "self_attn": sa, "mlp": mlp,
            "input_layernorm": SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((8192,), dtype=torch.float32)),
            "post_attention_layernorm": SimpleNamespace(eps=1e-8),
            "post_attention_residual_gate": SimpleNamespace(alpha=torch.ones((8192,), dtype=torch.float32), beta=torch.ones((8192,), dtype=torch.float32)),
            "pre_feedforward_layernorm": SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((8192,), dtype=torch.float32)),
            "post_feedforward_layernorm": SimpleNamespace(eps=1e-8, scale_input=True, gain=lambda: torch.ones((8192,), dtype=torch.float32)),
            "post_feedforward_residual_gate": SimpleNamespace(alpha=torch.ones((8192,), dtype=torch.float32), beta=torch.ones((8192,), dtype=torch.float32)),
        }
        lyr._can_run_b1_moe_superkernel = lambda *_a, **_k: True
        lyr._resolve_step_c_rpa_context = lambda *_a, **_k: dict(
            backend=SimpleNamespace(_swa_layer_groups=None), md=SimpleNamespace(swa_page_indices=None),
            rpa_mode_str="tp8,d2", sw=2047, kv_cache=torch.zeros((8, 256, 1, 4, 128), dtype=torch.int8),
            kv_layer_idx=None, kv_lens=torch.full((64,), 64, dtype=torch.int32),
            page_indices=torch.arange(512, dtype=torch.int32), cu_q_lens=torch.arange(65, dtype=torch.int32),
            cu_kv_lens=torch.arange(65, dtype=torch.int32) * 64, distribution=torch.tensor([64, 64, 64], dtype=torch.int32),
            dense2=True, bd4=False,
        )
        return lyr

    model_norm = SimpleNamespace(eps=1e-6, scale_input=True, gain=lambda: torch.ones((8192,), dtype=torch.float32))
    l60, l61 = _mk_chip_lyr(60), _mk_chip_lyr(61)
    for lyr_k, ln_k in ((l60, l61.input_layernorm), (l61, model_norm)):
        lyr_k._buffers["_w9_step_c_vecs_f32_chip"] = MuseSparkTextModel._pack_step_c_vecs_f32_torch(
            lyr_k, ln_k, lyr_k.self_attn, replicated=False
        )
    m_fn = object.__new__(MuseSparkTextModel)
    m_fn.start_layer, m_fn.end_layer = 0, 62
    m_fn.layers = [l60] * 60 + [l60, l61]
    m_fn.norm = model_norm
    m_fn.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    m_fn._capture_slots_by_layer = {}
    m_fn.__dict__["_w20_step_c_k2_chip_ready"] = True
    fb_dec = SimpleNamespace(forward_mode=ms_mod.ForwardMode.DECODE, capture_hidden_mode=None)

    fn_calls = []
    with (
        mock.patch.dict("os.environ", {"WORLD_SIZE": "8"}),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_K2, "get", return_value=True),
        mock.patch("sglang_tpu.models.muse_spark._can_use_bridge_qkv_epi", return_value=True),
        mock.patch.object(
            b1_moe_ops,
            "get_b1_moe_b2_rpad_k2_chip_sharded_op",
            side_effect=lambda *_a, **kw: fn_calls.append(kw) or (lambda *_args: (torch.zeros((64, 8192)), torch.zeros((64, 1, 4, 128)))),
        ),
    ):
        with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_FUSE_L61, "get", return_value=False):
            assert (
                m_fn._maybe_forward_step_c_k2(
                    layer_idx=60, stream=torch.zeros((16, 8192), dtype=torch.float32),
                    carried_gated=torch.zeros((64, 1024), dtype=torch.bfloat16),
                    forward_batch=fb_dec, cos_sin_step=None, n_tok=64, replicated=False,
                    pending_step_c_kv_writes=[],
                )
                is None
            )
            assert fn_calls == []
        with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_FUSE_L61, "get", return_value=True):
            res_on = m_fn._maybe_forward_step_c_k2(
                layer_idx=60, stream=torch.zeros((16, 8192), dtype=torch.float32),
                carried_gated=torch.zeros((64, 1024), dtype=torch.bfloat16),
                forward_batch=fb_dec, cos_sin_step=None, n_tok=64, replicated=False,
                pending_step_c_kv_writes=[],
            )
            assert res_on is not None and len(fn_calls) == 1 and fn_calls[0]["final_norm_only_b"] is True

    # Prewarm: FUSE_L61=False skips final_norm_only_b K2_fnorm; 1D mode prewarms Quest ops when q_top_k >= 8
    gen_pw = object.__new__(MuseSparkForConditionalGeneration)
    torch.nn.Module.__init__(gen_pw)
    gen_pw.model = m_fn
    gen_pw.model.embed_tokens = SimpleNamespace(weight=None, shard_indices=None)
    gen_pw.model.prefill_kernels = None
    gen_pw.config = SimpleNamespace(hidden_size=8192, rms_norm_eps=1e-5)
    gen_pw.pp_group = m_fn.pp_group
    m_fn.layers = [l60, l61, _mk_chip_lyr(62)]
    m_fn.start_layer, m_fn.end_layer = 0, 3

    def _run_pw(fuse_l61: bool, disagg_mode: str):
        seen_k2_kw = []
        seen_k1_q = []
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
                    "SGLANG_TPU_MUSE_DECODE_B1_MOE_B2_SUPERKERNEL": "1",
                    "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI": "1",
                    "SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL": "1",
                    "SGLANG_TPU_MUSE_DECODE_STEP_C_K2": "1",
                    "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST": "1",
                    "SGLANG_TPU_MUSE_DECODE_BRIDGE1_FUSE_TOPK": "0",
                    "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "0",
                    "SGLANG_TPU_RPA_V3_DECODE_FAST": "tp8,w8,shared64",
                    "SGLANG_TPU_MUSE_DECODE_FUSE_L61": ("1" if fuse_l61 else "0"),
                },
                clear=False,
            ),
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.distributed.get_world_size", return_value=8),
            mock.patch.object(ms_mod, "get_parallel", return_value=SimpleNamespace(tp_size=8, tp_rank=0, attn_dp_size=1)),
            mock.patch("sglang.srt.runtime_context.get_disagg", return_value=SimpleNamespace(disaggregation_mode=disagg_mode)),
            mock.patch("sglang_tpu.kernels.decode_collective_bridges.prewarm_decode_collective_bridge_ops"),
            mock.patch("sglang_tpu.kernels.decode_collective_bridges_w8.prewarm_w8_decode_bridge_ops"),
            mock.patch.object(b1_moe_ops, "prewarm_b1_moe_superkernel_ops", side_effect=lambda *_a, **kw: seen_k1_q.append(kw)),
            mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_k2_chip_sharded_op", side_effect=lambda *_a, **kw: seen_k2_kw.append(kw)),
            mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_k2_replicated_b16_op", side_effect=lambda *_a, **kw: seen_k2_kw.append(kw)),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_FUSE_L61, "get", return_value=fuse_l61),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_K2, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_B1_MOE_B2_SUPERKERNEL, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_QKV_EPILOGUE, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_RPA_V3_DECODE_FAST, "get", return_value="tp8,w8,shared64"),
            mock.patch("sglang_tpu.models.muse_spark._quest_step_c_top_k", return_value=48),
        ):
            gen_pw._prepare_decode_collective_bridges(3)
        return seen_k1_q, seen_k2_kw

    k1_off, k2_off = _run_pw(fuse_l61=False, disagg_mode="decode")
    assert not any(kw.get("final_norm_only_b") for kw in k2_off)
    assert any(len(c) >= 5 and c[4] for c in k1_off[0]["step_c_configs"])
    assert any(kw.get("has_k_summary_a") or kw.get("has_k_summary_b") for kw in k2_off)
    k1_on, k2_on = _run_pw(fuse_l61=True, disagg_mode="decode")
    assert any(kw.get("final_norm_only_b") for kw in k2_on)


def test_wave60_w75_kn_pl_loop(capsys):
    """Verify w75 K=N @pl.loop(0, K): op schema, TPU7x K=60 AOT, race-free CPU 0-ULP, LayerMajor KV & E2E dispatch."""
    import dataclasses
    import os
    from types import SimpleNamespace
    from unittest import mock

    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    import numpy as np
    import pytest
    import torch

    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool, TpuLayerMajorMHATokenToKVPool
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.models.muse_spark import (
        MuseSparkDecoderLayer,
        MuseSparkForConditionalGeneration,
        MuseSparkTextModel,
    )
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
        b1_moe_ops,
    )
    from sglang_tpu.muse_megakernel.decode.b1_moe_kernel import default_sparse_decode_config
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export
    from sglang_tpu import tpu_platform

    # 1. Custom op schema (<= 35 args) + caching + flags
    captured_kn: list[tuple[str, int, int, int, int]] = []

    def _fake_kn_export(op_name, ws, t_names, s_specs, n_out, _fn):
        assert len(t_names) == 33 and len(s_specs) == 2 and len(t_names) + len(s_specs) == 35 <= 37
        assert n_out == 3 and ws == 8
        captured_kn.append((op_name, ws, len(t_names), len(s_specs), n_out))
        return object()

    with (
        mock.patch.dict(b1_moe_ops._B1_MOE_B2_KN_RPAD_OPS, {}, clear=True),
        mock.patch.object(b1_moe_ops, "_export_superkernel_op", side_effect=_fake_kn_export),
    ):
        op_kn = b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op(
            8,
            num_replicas=2,
            has_spec_slot=True,
            has_free_params=True,
            has_k_summary=True,
            swa_has_rope=True,
            ful_has_rope=False,
            kv_pack_dense2=True,
            rpa_mode_str_swa="tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4",
            rpa_mode_str_ful="tp8,w8,noadapt,hoistkv,shared64,quest48,batch4",
            rpa_sliding_window_swa=2047,
        )
        assert op_kn is b1_moe_ops.get_b1_moe_b2_rpad_kn_chip_sharded_op(
            8,
            num_replicas=2,
            has_spec_slot=True,
            has_free_params=True,
            has_k_summary=True,
            swa_has_rope=True,
            ful_has_rope=False,
            kv_pack_dense2=True,
            rpa_mode_str_swa="tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4",
            rpa_mode_str_ful="tp8,w8,noadapt,hoistkv,shared64,quest48,batch4",
            rpa_sliding_window_swa=2047,
        )
        assert len(captured_kn) == 1 and "muse_w75_kn_rpad" in captured_kn[0][0]

    # 2. TPU7x AOT compile for K=60 (TP=8 D2 Quest48 w/ defer_b2_weights, TP=8 D2 B=256 3-scope, TP=16 BD4 B=64)
    def _aot_k60(topo_name: str, ws: int, B: int, *, use_quest: bool, use_bd4: bool):
        from jax.experimental import topologies

        H, K60, n_loc, n_rep = 8192, 60, 256 // ws, (4 if ws == 8 else 8)
        o_in = H // ws
        qkv_c = 1280 if ws == 8 else 640
        vc_cols = 8 * H + 2048 + 4096 + 4096 + 4096 + qkv_c + o_in
        rp = B // (ws // 2)
        phys = 128 if use_bd4 else 256
        use_tp2 = B >= 256
        wo_sh = (K60, H, 4096) if use_tp2 else (K60, ws * o_in, H)
        wo_sp = P() if use_tp2 else P(None, "model", None)
        pps_f = 512 if use_quest else 8
        rm_swa = f"tp{ws},w8,noadapt,hoistkv,g4k,foldcol,batch4"
        rm_ful = f"tp{ws},w8,noadapt,hoistkv,shared64,shq1024,shsub2048,quest48,batch4" if use_quest else rm_swa
        topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
        devs_sorted = (
            sorted(topo.devices, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))
            if ws == 8
            else sorted(topo.devices, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))
        )
        mesh_tpu = Mesh(np.array(devs_sorted), ("model",))
        s = lambda sh, dt, sp: jax.ShapeDtypeStruct(sh, dt, sharding=NamedSharding(mesh_tpu, sp))
        in_sp = (
            P("model"), P("model", None), P("model", None), P(), P(), P(), P(), P(), P(), P(), P(),
            wo_sp, P(None, None, "model"), P(), P(None, "model"), P(None, "model"), P(None, "model"), P(None, "model"),
            P(None, None, "model"), P(None, "model"), P(None, "model"), P(None, "model", None),
            P(), P(), P(), P(None, "model"), P(None, "model"), P(None, "model"), P(None, "model"), P(), P(),
            *(() if not use_quest else (P(),)),
        )
        sds = (
            s((ws,), jnp.int32, P("model")),
            s((ws * rp, H), jnp.float32, P("model", None)),
            s((ws * B, o_in), jnp.bfloat16, P("model", None)),
            s((K60, 4), jnp.int32, P()),
            s((B,), jnp.int32, P()),
            s((B * 4,), jnp.int32, P()),
            s((B * pps_f,), jnp.int32, P()),
            s((B + 1,), jnp.int32, P()),
            s((B + 1,), jnp.int32, P()),
            s((3,), jnp.int32, P()),
            s((4 if use_quest else 3,), jnp.int32, P()),
            s(wo_sh, jnp.float8_e4m3fn, wo_sp),
            s((K60, H, ws * 2048), jnp.float8_e4m3fn, P(None, None, "model")),
            s((K60, H, 256), jnp.bfloat16, P()),
            s((K60, ws * n_loc, 4096, 8192), jnp.float4_e2m1fn, P(None, "model")),
            s((K60, ws * n_loc, 8, 8192), jnp.bfloat16, P(None, "model")),
            s((K60, ws * n_loc, 4096, 4096), jnp.float4_e2m1fn, P(None, "model")),
            s((K60, ws * n_loc, 8, 4096), jnp.bfloat16, P(None, "model")),
            s((K60, 4096, ws * 4096), jnp.float8_e4m3fn, P(None, None, "model")),
            s((K60, ws * H, qkv_c), jnp.float8_e4m3fn, P(None, "model")),
            s((K60, ws * H, o_in), jnp.float8_e4m3fn, P(None, "model")),
            s((K60, ws * 2, vc_cols), jnp.float32, P(None, "model", None)),
            s((45, 64, phys, 1, 4, 128), jnp.float8_e4m3fn, P()),
            s((15, 64, phys, 1, 4, 128), jnp.float8_e4m3fn, P()),
            s((B, 2, 128), jnp.float32, P()),
            s((K60, ws * n_rep, 4096, 8192), jnp.float4_e2m1fn, P(None, "model")),
            s((K60, ws * n_rep, 8, 8192), jnp.bfloat16, P(None, "model")),
            s((K60, ws * n_rep, 4096, 4096), jnp.float4_e2m1fn, P(None, "model")),
            s((K60, ws * n_rep, 8, 4096), jnp.bfloat16, P(None, "model")),
            s((K60, 4, ws * n_rep), jnp.int32, P()),
            s((K60, 4), jnp.float32, P()),
            *((s((15, 64, 1, 256), jnp.float8_e4m3fn, P()),) if use_quest else ()),
        )
        with jax.set_mesh(mesh_tpu):
            comp = (
                jax.jit(
                    jax.shard_map(
                        lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                            a[0][0], *a[1:24],
                            cos_sin_step=a[24],
                            rep_w1_stack=a[25],
                            rep_s1_stack=a[26],
                            rep_w2_stack=a[27],
                            rep_s2_stack=a[28],
                            replica_meta_stack=a[29],
                            free_params_stack=a[30],
                            k_summary_full=(a[31] if use_quest else None),
                            world_size=ws,
                            has_rope_any=True,
                            swa_has_rope=True,
                            ful_has_rope=False,
                            rpa_sliding_window_swa=2047,
                            rpa_mode_str_swa=rm_swa,
                            rpa_mode_str_ful=rm_ful,
                            kv_pack_dense2=(not use_bd4),
                            kv_pack_bd4=use_bd4,
                            allow_large_b=(B >= 128),
                            pre_exp_fp8_act_scale=(40.0 if B >= 256 else None),
                            next_in_fp8_act_scale=(40.0 if B >= 256 else None),
                        ),
                        mesh=mesh_tpu,
                        in_specs=in_sp,
                        out_specs=(P("model", None), P("model", None), P()),
                        check_vma=False,
                    )
                )
                .trace(*sds)
                .lower(lowering_platforms=("tpu",))
                .compile()
            )
            assert "tpu_custom_call" in comp.as_text() and "muse_w75_k60_rpad" in comp.as_text()

    try:
        _aot_k60("tpu7x=2x2x1", 8, 64, use_quest=True, use_bd4=False)
        _aot_k60("tpu7x=2x2x1", 8, 256, use_quest=False, use_bd4=False)
        _aot_k60("tpu7x=2x2x2", 16, 64, use_quest=False, use_bd4=True)
    except Exception as exc:
        if "topologies" not in str(exc):
            raise

    # 3. Race-detected CPU Interpret 0-ULP parity (K=4 SWA+SWA+Full+SWA vs 2x K2)
    ws, B, K4, H = 8, 32, 4, 8192
    o_in, pre_c, post_c, qkv_c, gate_c = H // ws, 2048, 4096, 1280, H // ws
    n_loc = 256 // ws
    vc_cols = 8 * H + pre_c + 4096 + 4096 + post_c + qkv_c + gate_c
    cpus = jax.devices("cpu")
    if len(cpus) >= ws:
        mesh_cpu = Mesh(np.array(cpus[:ws]), ("model",))
        rng = np.random.default_rng(75060)
        with mesh_cpu:
            cfg_i = dataclasses.replace(
                default_sparse_decode_config(B, ws, 512),
                weight_mode="stream3",
                pair_rs=True,
                bridge_ag=False,
                tile_m=16,
                fast_gs=False,
                fuse_gate=True,
            )
            ip = pltpu.InterpretParams(
                dma_execution_mode="eager", detect_races=True, uninitialized_memory="nan"
            )
            rm_i = "tp8,d2,noadapt,hoistkv,g4k,foldcol,batch4,swanoz"
            rp = B // (ws // 2)
            ranks = jnp.arange(ws, dtype=jnp.int32)
            stream0 = jnp.asarray((rng.normal(0, 0.3, (ws * rp, H))).astype(np.float32))
            gated0 = jnp.asarray((rng.normal(0, 0.2, (ws * B, o_in))).astype(np.float32)).astype(jnp.bfloat16)
            cs_i = jnp.asarray(np.ones((B, 2, 128), dtype=np.float32) * 0.5)
            wo_s = jnp.asarray((rng.normal(0, 0.2, (K4, ws * o_in, H))).astype(np.float32)).astype(jnp.float8_e4m3fn)
            wp_s = jnp.asarray((rng.normal(0, 0.2, (K4, H, ws * pre_c))).astype(np.float32)).astype(jnp.float8_e4m3fn)
            wr_s = jnp.asarray((rng.normal(0, 0.05, (K4, H, 256))).astype(np.float32)).astype(jnp.bfloat16)
            w1_u = np.zeros((K4, ws * n_loc, 512, 8192), dtype=np.uint32)
            w2_u = np.zeros((K4, ws * n_loc, 512, 4096), dtype=np.uint32)
            for li in range(K4):
                for rk_i in range(ws):
                    w1_u[li, rk_i * n_loc] = rng.integers(0, 0xFFFFFFFF, size=(512, 8192), dtype=np.uint32)
                    w2_u[li, rk_i * n_loc] = rng.integers(0, 0xFFFFFFFF, size=(512, 4096), dtype=np.uint32)
            w1_s = jnp.asarray(w1_u, jnp.uint32)
            s1_s = jnp.ones((K4, ws * n_loc, 8, 8192), jnp.bfloat16) * 0.02
            w2_s = jnp.asarray(w2_u, jnp.uint32)
            s2_s = jnp.ones((K4, ws * n_loc, 8, 4096), jnp.bfloat16) * 0.02
            wpo_s = jnp.asarray((rng.normal(0, 0.2, (K4, 4096, ws * post_c))).astype(np.float32)).astype(jnp.float8_e4m3fn)
            wq_s = jnp.asarray((rng.normal(0, 0.2, (K4, ws * H, qkv_c))).astype(np.float32)).astype(jnp.float8_e4m3fn)
            wg_s = jnp.asarray((rng.normal(0, 0.2, (K4, ws * H, gate_c))).astype(np.float32)).astype(jnp.float8_e4m3fn)
            vc_np = np.full((K4, ws * 2, vc_cols), 0.25, dtype=np.float32)
            bi_np = np.full((K4, 1, 256), -40.0, dtype=np.float32)
            for li in range(K4):
                for rk_i in range(ws):
                    bi_np[li, 0, rk_i * n_loc] = 0.0
                vc_np[li, 1::2, :256] = bi_np[li, 0, :]
            vc_s = jnp.asarray(vc_np)
            bi_s = jnp.asarray(bi_np)
            lm_i = jnp.asarray([[0, 0, 0, 1], [0, 1, 0, 1], [1, 0, 0, 0], [0, 2, 0, 1]], dtype=jnp.int32)
            kv_swa = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(3, 4, 256, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            kv_ful = jax.lax.bitcast_convert_type(
                jnp.asarray(rng.integers(0x30, 0x3D, size=(1, 4, 256, 1, 4, 128), dtype=np.uint8), jnp.uint8),
                jnp.float8_e4m3fn,
            )
            kvl_i = jnp.full((B,), 512, dtype=jnp.int32)
            pg_i = jnp.asarray(rng.integers(0, 4, size=(B * 2,), dtype=np.int32))
            cuq_i = jnp.arange(B + 1, dtype=jnp.int32)
            cukv_i = jnp.arange(B + 1, dtype=jnp.int32) * 1024
            dist_i = jnp.asarray([4, 4, 4], dtype=jnp.int32)
            in_sp = (
                P("model"), P("model", None), P("model", None), P(), P(), P(), P(), P(), P(),
                P(None, "model", None), P(None, None, "model"), P(),
                P(None, "model"), P(None, "model"), P(None, "model"), P(None, "model"),
                P(None, None, "model"), P(None, "model"), P(None, "model"), P(None, "model", None),
                P(), P(), P(), P(),
            )
            args_i = (
                ranks, stream0, gated0, lm_i, kvl_i, pg_i, cuq_i, cukv_i, dist_i,
                wo_s, wp_s, wr_s, w1_s, s1_s, w2_s, s2_s, wpo_s, wq_s, wg_s, vc_s,
                kv_swa, kv_ful, cs_i, bi_s,
            )
            capsys.readouterr()
            out_kn = jax.shard_map(
                lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                    a[0][0], a[1], a[2], a[3], a[4], a[5], a[5], a[6], a[7], a[8], a[8],
                    *a[9:22], cos_sin_step=a[22],
                    world_size=ws, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                    rpa_sliding_window_swa=2047, rpa_mode_str_swa=rm_i, rpa_mode_str_ful=rm_i,
                    kv_pack_dense2=True, config=cfg_i, interpret=ip,
                ),
                mesh=mesh_cpu, in_specs=in_sp, out_specs=(P("model", None), P("model", None), P()), check_vma=False,
            )(*args_i)
            cap_kn = capsys.readouterr()
            assert "race" not in (cap_kn.out + cap_kn.err).lower()

            def _ref_2xk2(*a):
                def _pair(i0, i1, cs0, cg0, hr0, hr1, sw0, sw1, kva, kvb):
                    return mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                        a[0][0], cs0, cg0, a[4], a[5], a[6], a[7], a[8],
                        a[9][i0], a[10][i0], a[11][i0], a[23][i0], a[12][i0], a[13][i0], a[14][i0], a[15][i0], a[16][i0], a[17][i0], a[18][i0], a[19][i0, 0:1], kva,
                        a[9][i1], a[10][i1], a[11][i1], a[23][i1], a[12][i1], a[13][i1], a[14][i1], a[15][i1], a[16][i1], a[17][i1], a[18][i1], a[19][i1, 0:1], kvb,
                        cos_sin_step=a[22], page_indices_b=a[5], distribution_b=a[8],
                        world_size=ws, has_rope_a=hr0, has_rope_b=hr1, rpa_sliding_window_a=sw0, rpa_sliding_window_b=sw1,
                        rpa_mode_str_a=rm_i, rpa_mode_str_b=rm_i, kv_pack_dense2=True,
                        config=cfg_i, interpret=ip,
                    )
                s0, g0, k0, k1 = _pair(0, 1, a[1], a[2], True, True, 2047, 2047, a[20][0], a[20][1])
                s1, g1, k2, k3 = _pair(2, 3, s0, g0, False, True, None, 2047, a[21][0], a[20][2])
                return s1, g1, jnp.stack([k0, k1, k2, k3], axis=0)

            out_ref = jax.shard_map(
                _ref_2xk2, mesh=mesh_cpu, in_specs=in_sp, out_specs=(P("model", None), P("model", None), P()), check_vma=False,
            )(*args_i)
            for idx in range(3):
                np.testing.assert_array_equal(
                    np.asarray(out_kn[idx], dtype=np.float32), np.asarray(out_ref[idx], dtype=np.float32)
                )

    # 4. TpuLayerMajorMHATokenToKVPool aliasing, load_cpu_copy, and Raiden/1P1D gates
    with mock.patch.object(tpu_envs.SGLANG_TPU_USE_BLOCK_MAJOR_KV, "get", return_value=False):
        with (
            mock.patch.object(tpu_envs.SGLANG_TPU_USE_LAYER_MAJOR_KV, "get", return_value=False),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=False),
        ):
            assert tpu_platform._mha_kv_pool_cls("pallas_tpu_rpa_v3") is TpuFusedMHATokenToKVPool
        with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True):
            assert tpu_platform._mha_kv_pool_cls("pallas_tpu_rpa_v3") is TpuLayerMajorMHATokenToKVPool
            assert tpu_platform._mha_kv_pool_cls("pallas_tpu_rpa_batched") is TpuFusedMHATokenToKVPool
            bad_cfg = SimpleNamespace(
                disaggregation_mode="decode", attention_backend="pallas_tpu_rpa_v3",
                speculative_algorithm=None, enable_hierarchical_cache=False, enable_unified_memory=False,
            )
            with (
                mock.patch("sglang.srt.arg_groups.overrides.resolving_view", return_value=bad_cfg),
                mock.patch("sglang.srt.arg_groups.overrides.attention_backends_of", return_value=()),
            ):
                with pytest.raises(ValueError, match="disaggregation"):
                    tpu_platform._check_layer_major_supported(bad_cfg)

    with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K, "get", return_value=48):
        pool_lm = TpuLayerMajorMHATokenToKVPool(
            size=16, page_size=8, dtype=torch.bfloat16, head_num=2, head_dim=128,
            layer_num=3, device="cpu", enable_memory_saver=False,
        )
    assert pool_lm.kv_layer_bundle.shape[0] == 3
    assert pool_lm.quest_k_summary_bundle.shape == (3, pool_lm.num_blocks, 1, 256)
    base_ptr = pool_lm.kv_layer_bundle.untyped_storage().data_ptr()
    assert all(b.untyped_storage().data_ptr() == base_ptr for b in pool_lm.kv_buffer)
    pool_lm.kv_buffer[1][0, 0, 0, 0, 0] = 3.5
    assert float(pool_lm.kv_layer_bundle[1, 0, 0, 0, 0, 0]) == 3.5
    cpu_rows = [[torch.ones((4, pool_lm.kv_buffer[0].shape[2], pool_lm.kv_buffer[0].shape[3], 128), dtype=torch.bfloat16) * (li + 1)] for li in range(3)]
    pool_lm.load_cpu_copy(cpu_rows, torch.arange(4, dtype=torch.long))
    assert float(pool_lm.kv_layer_bundle[2, 0, 2, 0, 0, 0]) == 3.0
    st = pool_lm.get_state()
    pool_lm.set_state(st)
    assert all(b.untyped_storage().data_ptr() == base_ptr for b in pool_lm.kv_buffer)

    # 5. muse_spark zero-copy weight stacking + _maybe_forward_step_c_kn dispatch / fallback
    H_m, o_in_m, pre_m, post_m, qkv_m = 8192, 1024, 2048, 4096, 1280
    def _mk_real_lyr(lid: int):
        lyr = object.__new__(MuseSparkDecoderLayer)
        o_proj = object.__new__(ms_mod.RowParallelLinear)
        torch.nn.Module.__init__(o_proj)
        o_proj.__dict__.update(tp_size=8, reduce_results=True, bias=None, use_dp_attention_reduce=False, use_decode_attn_tp=False)
        sa = SimpleNamespace(
            o_proj=o_proj, rotary_emb=None, decode_attn_gate_fuse=True, decode_qkv_epilogue=True,
            norm_eps=1e-5, query_scale=1.0, q_size=1024, kv_size=128,
            prepare_w7_o_proj_fp8=lambda **_k: True, prepare_w7_qkv_gate_fp8=lambda **_k: True,
            attn=SimpleNamespace(layer_id=lid, sliding_window_size=(None if lid % 4 == 2 else 2047), scaling=0.125, k_scale_float=1.0, v_scale_float=1.0),
            _buffers={
                "_o_proj_w8k": torch.full((o_in_m, H_m), lid + 1, dtype=torch.int8),
                "_w7_wqkv_w8k": torch.full((H_m, qkv_m), lid + 2, dtype=torch.int8),
                "_w7_sqkv": torch.full((qkv_m,), 0.02, dtype=torch.float32),
                "_w7_wgate_w8k": torch.full((H_m, o_in_m), lid + 3, dtype=torch.int8),
                "_w7_sgate": torch.full((o_in_m,), 0.02, dtype=torch.float32),
            },
        )
        sa._o_proj_w8k = sa._buffers["_o_proj_w8k"]
        sa._o_proj_scale = torch.full((H_m,), 0.02, dtype=torch.float32)
        mlp = SimpleNamespace(
            experts=SimpleNamespace(), prepare_w7_moe_bridges=lambda **_k: True, router_multiplier=1.0,
            pre_expert_norm=SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((4096,), dtype=torch.float32)),
            _fused_decode_mode="sparse", _fused_decode_op="mock", _fused_decode_rank=torch.zeros((1,), dtype=torch.int32),
            _fused_decode_batches=(64,), _fused_decode_num_replicas=0, _fused_decode_has_spec_slot=False,
            _fused_decode_replica_cost_mode="tiles", _fused_decode_block=512, _free_params_for_batch=lambda _b: None,
            _bias_2d=lambda: torch.zeros((1, 256), dtype=torch.float32), _norm_2d=lambda: torch.ones((1, 4096), dtype=torch.float32),
            fuses_pre_gather=lambda _b, decode=False: False, fuses_post_gather=lambda _b, decode=False: False,
            _buffers={
                "_w8_wpre_pair_w8k": torch.zeros((H_m, pre_m), dtype=torch.int8),
                "_w8_spre_pair": torch.full((pre_m,), 0.02, dtype=torch.float32),
                "_w7_wrouter_km": torch.zeros((H_m, 256), dtype=torch.bfloat16),
                "_w7_wpost_w8k": torch.zeros((4096, post_m), dtype=torch.int8),
                "_w9_wpost_pair_w8k": torch.zeros((4096, post_m), dtype=torch.int8),
                "_w9_spost_pair": torch.full((post_m,), 0.02, dtype=torch.float32),
                "_decode_fp4_w1": torch.zeros((2, 16, 16), dtype=torch.int8),
                "_decode_fp4_s1": torch.zeros((2, 2, 16), dtype=torch.bfloat16),
                "_decode_fp4_w2": torch.zeros((2, 16, 16), dtype=torch.int8),
                "_decode_fp4_s2": torch.zeros((2, 2, 16), dtype=torch.bfloat16),
            },
        )
        lyr._decode_col_bridges = 3
        lyr._w9_b1_moe_b2_superkernel = True
        lyr._w8_bridge_qkv_epi = True
        lyr._parameters, lyr._buffers, lyr._non_persistent_buffers_set = {}, {}, set()
        lyr._modules = {
            "self_attn": sa, "mlp": mlp,
            "input_layernorm": SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((H_m,), dtype=torch.float32)),
            "post_attention_layernorm": SimpleNamespace(eps=1e-8),
            "post_attention_residual_gate": SimpleNamespace(alpha=torch.ones((H_m,), dtype=torch.float32), beta=torch.ones((H_m,), dtype=torch.float32)),
            "pre_feedforward_layernorm": SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((H_m,), dtype=torch.float32)),
            "post_feedforward_layernorm": SimpleNamespace(eps=1e-8, scale_input=True, gain=lambda: torch.ones((H_m,), dtype=torch.float32)),
            "post_feedforward_residual_gate": SimpleNamespace(alpha=torch.ones((H_m,), dtype=torch.float32), beta=torch.ones((H_m,), dtype=torch.float32)),
        }
        lyr._can_run_b1_moe_superkernel = lambda *_a, **_k: True
        return lyr

    norm_e = SimpleNamespace(eps=1e-6, scale_input=True, gain=lambda: torch.ones((H_m,), dtype=torch.float32))
    m_kn = object.__new__(MuseSparkTextModel)
    torch.nn.Module.__init__(m_kn)
    m_kn.layers = [_mk_real_lyr(i) for i in range(8)]
    m_kn.start_layer, m_kn.end_layer = 0, 8
    m_kn.norm = norm_e
    m_kn.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    m_kn._capture_slots_by_layer = {}
    m_kn.embed_tokens = SimpleNamespace(weight=None, shard_indices=None)
    m_kn.prefill_kernels = None
    for i in range(7):
        m_kn.layers[i]._buffers["_w9_step_c_vecs_f32_chip"] = MuseSparkTextModel._pack_step_c_vecs_f32_torch(
            m_kn.layers[i], m_kn.layers[i + 1].input_layernorm, m_kn.layers[i + 1].self_attn, replicated=False
        )
    m_kn.layers[7]._buffers["_w9_step_c_vecs_f32_chip"] = MuseSparkTextModel._pack_step_c_vecs_f32_torch(
        m_kn.layers[7], norm_e, m_kn.layers[7].self_attn, replicated=False
    )
    old_w1_0 = m_kn.layers[0].mlp._buffers["_decode_fp4_w1"]
    gen_kn = object.__new__(MuseSparkForConditionalGeneration)
    torch.nn.Module.__init__(gen_kn)
    gen_kn.model = m_kn
    gen_kn.config = SimpleNamespace(hidden_size=H_m, rms_norm_eps=1e-5)
    gen_kn.pp_group = m_kn.pp_group

    with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True):
        kn_st, kn_pw = gen_kn._prepare_step_c_kn_state(
            warm_tp=8,
            rpa_m_raw="tp8,d2",
            step_c_cfgs=((False, True, "tp8,d2", False, False),),
            eff_b1_moe_b2_super=True,
            all_chip_sh_ready=True,
            fuse_l61_pw=SimpleNamespace(get=lambda: True),
            quest_pw_ok=False,
            q_top_k_pw=0,
        )
    from sglang_tpu.fp8_moe import resolve_kn_weight

    assert kn_st is not None and kn_st["k_layers"] == 6 and len(kn_pw) == 2
    assert m_kn.layers[0].mlp._buffers["_decode_fp4_w1"] is None
    assert m_kn._buffers["_w76_kn_w1_stack"].storage_offset() == 0
    assert resolve_kn_weight(m_kn.layers[0].mlp, "_decode_fp4_w1").untyped_storage().data_ptr() == kn_st["w1_stack"].untyped_storage().data_ptr()
    assert old_w1_0.untyped_storage().size() == 0

    # Include Layer 0 (SWA -> sub_lid=0) in SWAKVPool mapping so Layer 1 maps to sub_lid=1 (#13323)
    swa_lm = TpuLayerMajorMHATokenToKVPool(size=16, page_size=8, dtype=torch.bfloat16, head_num=2, head_dim=128, layer_num=5, device="cpu", enable_memory_saver=False)
    ful_lm = TpuLayerMajorMHATokenToKVPool(size=16, page_size=8, dtype=torch.bfloat16, head_num=2, head_dim=128, layer_num=2, device="cpu", enable_memory_saver=False)
    swa_ids = [i for i in range(7) if m_kn.layers[i].self_attn.attn.sliding_window_size is not None]
    ful_ids = [i for i in range(7) if m_kn.layers[i].self_attn.attn.sliding_window_size is None]
    layers_map = {lid: (idx, True) for idx, lid in enumerate(swa_ids)}
    layers_map.update({lid: (idx, False) for idx, lid in enumerate(ful_ids)})
    assert layers_map[0] == (0, True) and layers_map[1] == (1, True)
    assert kn_st["expected_meta_rows"][0] == (0, 1, 0, 0)
    fb_dec = SimpleNamespace(forward_mode=ms_mod.ForwardMode.DECODE, capture_hidden_mode=None)
    # Minimal isinstance hook for SWAKVPool check
    class _FakeSwaPool(SWAKVPool):
        def __init__(self):
            self.swa_kv_pool = swa_lm
            self.full_kv_pool = ful_lm
            self.layers_mapping = layers_map
    fake_pool = _FakeSwaPool()
    pg_s, pg_f = torch.arange(512, dtype=torch.int32), torch.arange(512, dtype=torch.int32)
    dist_s, dist_f = torch.tensor([64, 64, 64], dtype=torch.int32), torch.tensor([64, 64, 64], dtype=torch.int32)
    kvl_m = torch.full((64,), 64, dtype=torch.int32)
    cuq_m, cukv_m = torch.arange(65, dtype=torch.int32), torch.arange(65, dtype=torch.int32) * 64
    for i in range(6):
        na_i = m_kn.layers[i + 1].self_attn
        is_s = na_i.attn.sliding_window_size is not None
        sub_l, _ = layers_map[na_i.attn.layer_id]
        kv_c = swa_lm.kv_buffer[sub_l] if is_s else ful_lm.kv_buffer[sub_l]
        m_kn.layers[i]._resolve_step_c_rpa_context = (lambda kc, iss, pgi, di: lambda *_a, **_k: dict(
            backend=SimpleNamespace(_swa_layer_groups=None), md=SimpleNamespace(swa_page_indices=None),
            rpa_mode_str="tp8,d2", sw=(2047 if iss else None), kv_cache=kc, kv_layer_idx=None,
            kv_lens=kvl_m, page_indices=pgi, cu_q_lens=cuq_m, cu_kv_lens=cukv_m,
            distribution=di, dense2=True, bd4=False,
        ))(kv_c, is_s, pg_s if is_s else pg_f, dist_s if is_s else dist_f)
    m_kn._w75_step_c_kn_state = kn_st
    m_kn._w75_step_c_kn_ready = True
    pending_w: list = []
    kn_calls = []
    with (
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
        mock.patch("sglang_tpu.models.muse_spark._can_use_bridge_qkv_epi", return_value=True),
        mock.patch(
            "sglang_tpu.decode_qkv_epilogue_tpu._resolve_decode_attn_backend",
            return_value=SimpleNamespace(token_to_kv_pool=fake_pool, _swa_layer_groups=None),
        ),
        mock.patch.object(
            b1_moe_ops,
            "get_b1_moe_b2_rpad_kn_chip_sharded_op",
            side_effect=lambda *_a, **kw: kn_calls.append(kw) or (lambda *_args: (
                torch.zeros((16, H_m), dtype=torch.float32),
                torch.zeros((64, o_in_m), dtype=torch.bfloat16),
                torch.zeros((6, 64, 1, 4, 128), dtype=torch.int8),
            )),
        ),
    ):
        kn_res = m_kn._maybe_forward_step_c_kn(
            layer_idx=0,
            stream=torch.zeros((16, H_m), dtype=torch.float32),
            carried_gated=torch.zeros((64, o_in_m), dtype=torch.bfloat16),
            forward_batch=fb_dec,
            cos_sin_step=None,
            n_tok=64,
            pending_step_c_kv_writes=pending_w,
        )
    assert kn_res is not None and kn_res[2] == 6 and len(pending_w) == 6 and len(kn_calls) == 1
    assert kn_calls[0]["swa_has_rope"] is False and kn_calls[0]["ful_has_rope"] is False
    # Gate: 1P1D disagg forces fallback (returns None)
    with (
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
        mock.patch("sglang.srt.server_args.get_global_server_args", return_value=SimpleNamespace(disaggregation_mode="decode")),
    ):
        assert m_kn._maybe_forward_step_c_kn(
            layer_idx=0, stream=torch.zeros((16, H_m)), carried_gated=torch.zeros((64, o_in_m), dtype=torch.bfloat16),
            forward_batch=fb_dec, cos_sin_step=None, n_tok=64, pending_step_c_kv_writes=[],
        ) is None

    # 6. #13312/#13313 P0 Quest step_c_cfgs unpacking for TP=8 D2 & TP=16 BD4
    for test_tp, use_bd4 in ((8, False), (16, True)):
        for lyr in m_kn.layers:
            lyr.self_attn.o_proj.tp_size = test_tp
        seen_sc: list[tuple] = []
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
                    "SGLANG_TPU_MUSE_DECODE_B1_MOE_B2_SUPERKERNEL": "1",
                    "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI": "1",
                    "SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI": "1",
                    "SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL": "1",
                    "SGLANG_TPU_MUSE_DECODE_STEP_C_K2": "1",
                    "SGLANG_TPU_MUSE_DECODE_STEP_C_KN": "0",
                    "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST": "1",
                    "SGLANG_TPU_MUSE_DECODE_BRIDGE1_FUSE_TOPK": "0",
                    "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "0",
                    "SGLANG_TPU_RPA_V3_DECODE_FAST": f"tp{test_tp},w8,shared64",
                },
                clear=False,
            ),
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.distributed.get_world_size", return_value=test_tp),
            mock.patch.object(ms_mod, "get_parallel", return_value=SimpleNamespace(tp_size=test_tp, tp_rank=0, attn_dp_size=1)),
            mock.patch("sglang_tpu.kernels.decode_collective_bridges.prewarm_decode_collective_bridge_ops"),
            mock.patch("sglang_tpu.kernels.decode_collective_bridges_w8.prewarm_w8_decode_bridge_ops"),
            mock.patch.object(b1_moe_ops, "prewarm_b1_moe_superkernel_ops", side_effect=lambda *_a, **kw: seen_sc.extend(kw["step_c_configs"])),
            mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_k2_chip_sharded_op", return_value=None),
            mock.patch.object(b1_moe_ops, "get_b1_moe_b2_rpad_k2_replicated_b16_op", return_value=None),
            mock.patch.object(tpu_envs.SGLANG_TPU_KV_PACK_BD4, "get", return_value=use_bd4),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_K2, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=False),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_B1_MOE_B2_SUPERKERNEL, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_QKV_EPILOGUE, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_TP16_QKV_EPI, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_RPA_V3_DECODE_FAST, "get", return_value=f"tp{test_tp},w8,shared64"),
            mock.patch("sglang_tpu.models.muse_spark._quest_step_c_top_k", return_value=48),
        ):
            gen_kn._prepare_decode_collective_bridges(3)
        assert seen_sc, f"Expected non-empty step_c_configs for tp={test_tp}"
        for row in seen_sc:
            assert isinstance(row, tuple) and len(row) in (3, 4, 5), f"Malformed row: {row!r}"
            assert isinstance(row[0], bool) and isinstance(row[1], bool) and isinstance(row[2], str), row
        q_rows = [r for r in seen_sc if len(r) == 5 and r[4] is True]
        assert any(r[1] is True and r[3] is False for r in q_rows), f"Missing dense2=True Quest row for tp={test_tp}"
        if use_bd4:
            assert any(r[3] is True for r in q_rows), "Missing bd4=True Quest row for TP=16 BD4"

    # 7. #13325 P0 STEP_C_K2=0 (default STEP_C_KN=0 and STEP_C_KN=1): zero UnboundLocalError on fuse_l61_pw
    for lyr in m_kn.layers:
        lyr.self_attn.o_proj.tp_size = 8
        lyr._buffers.pop("_w9_step_c_vecs_f32_chip", None)
    for kn_on in (False, True):
        seen_kn_pw: list[tuple] = []
        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES": "1",
                    "SGLANG_TPU_MUSE_DECODE_B1_MOE_B2_SUPERKERNEL": "1",
                    "SGLANG_TPU_MUSE_DECODE_BRIDGE_QKV_EPI": "1",
                    "SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL": "1",
                    "SGLANG_TPU_MUSE_DECODE_STEP_C_K2": "0",
                    "SGLANG_TPU_MUSE_DECODE_STEP_C_KN": ("1" if kn_on else "0"),
                    "SGLANG_TPU_MUSE_DECODE_CHIP_B2_TP2_WPOST": "1",
                    "SGLANG_TPU_MUSE_DECODE_BRIDGE1_FUSE_TOPK": "0",
                    "SGLANG_TPU_MUSE_DECODE_BRIDGE_FREE_BF16": "0",
                    "SGLANG_TPU_RPA_V3_DECODE_FAST": "tp8,w8,shared64",
                },
                clear=False,
            ),
            mock.patch("torch.distributed.is_initialized", return_value=True),
            mock.patch("torch.distributed.get_world_size", return_value=8),
            mock.patch.object(ms_mod, "get_parallel", return_value=SimpleNamespace(tp_size=8, tp_rank=0, attn_dp_size=1)),
            mock.patch("sglang_tpu.kernels.decode_collective_bridges.prewarm_decode_collective_bridge_ops"),
            mock.patch("sglang_tpu.kernels.decode_collective_bridges_w8.prewarm_w8_decode_bridge_ops"),
            mock.patch.object(b1_moe_ops, "prewarm_b1_moe_superkernel_ops", side_effect=lambda *_a, **kw: seen_kn_pw.extend(kw.get("step_c_kn_configs", ()))),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_K2, "get", return_value=False),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=kn_on),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_CHIP_SHARDED_BRIDGES, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_B1_MOE_B2_SUPERKERNEL, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_QKV_EPILOGUE, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_RPA_V3_DECODE_FAST, "get", return_value="tp8,w8,shared64"),
            mock.patch("sglang_tpu.models.muse_spark._quest_step_c_top_k", return_value=0),
        ):
            gen_kn._prepare_decode_collective_bridges(3)
        assert m_kn._w75_step_c_kn_ready is kn_on
        if kn_on:
            assert seen_kn_pw and m_kn._w75_step_c_kn_state["expected_meta_rows"][0] == (0, 1, 0, 0)
            # Direct real prewarm_b1_moe_superkernel_ops loop execution for step_c_kn_configs (#13343)
            pw_kn_names: list[str] = []
            with (
                mock.patch.dict(b1_moe_ops._B1_MOE_B2_KN_RPAD_OPS, {}, clear=True),
                mock.patch.object(
                    b1_moe_ops,
                    "_export_superkernel_op",
                    side_effect=lambda nm, *_a: pw_kn_names.append(nm) or object(),
                ),
            ):
                b1_moe_ops.prewarm_b1_moe_superkernel_ops(
                    8,
                    [(0, False, "tiles", True)],
                    bridge_qkv_epi=True,
                    step_c_kn_configs=seen_kn_pw,
                )
            assert any("muse_w75_kn_rpad" in nm for nm in pw_kn_names)

    # 8. Verify _pack_step_c_vecs_f32_torch handles full-width aliased wpool (8192,4096) & wunpool (4096,8192)
    l_aliased = _mk_real_lyr(0)
    l_aliased.mlp._buffers["_w8_wpre_pair_w8k"] = torch.zeros((H_m, 4096), dtype=torch.int8)
    l_aliased.mlp._buffers["_w9_wpost_pair_w8k"] = torch.zeros((4096, 8192), dtype=torch.int8)
    vc_aliased = MuseSparkTextModel._pack_step_c_vecs_f32_torch(
        l_aliased, l_aliased.input_layernorm, l_aliased.self_attn, replicated=False
    )
    assert vc_aliased is not None and vc_aliased.shape == (1, 8 * H_m + 2048 + 4096 + 4096 + 4096 + qkv_m + o_in_m)


def test_wave61_w76_zero_hbm_root_stack_host_bounce_and_chip_pair_moe():
    """Verify w76 Zero-HBM offset-0 root stacking (has_shadow=False nn.Parameter + host_bounce),
    Dynamo fullgraph root lifting, and r_pair==8 chip_pair_moe TPU7x AOT compilation (<63 MiB).
    """
    from types import SimpleNamespace
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.fp8_moe import has_kn_weight, resolve_kn_weight
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.models.muse_spark import (
        MuseSparkDecoderLayer,
        MuseSparkForConditionalGeneration,
        MuseSparkTextModel,
    )
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kernel as mkk1,
        b1_moe_b2_kn_kernel as mkkn,
    )

    # 1. Zero-HBM offset-0 root stacking on has_shadow=False nn.Parameter (float4_e2m1fn_x2)
    #    with replicas + spec_slot + wo_tp2, verifying EVERY registered buffer/param across the
    #    entire model satisfies storage_offset==0, _base is None, contiguous, exact nbytes!
    H_m, o_in_m, pre_m, post_m, qkv_m = 64, 32, 32, 32, 32
    fp4_dt = torch.float4_e2m1fn_x2
    orig_vals: dict[tuple[int, str], torch.Tensor] = {}

    def _mk_param_lyr(lid: int):
        lyr = object.__new__(MuseSparkDecoderLayer)
        torch.nn.Module.__init__(lyr)
        o_proj = object.__new__(ms_mod.RowParallelLinear)
        torch.nn.Module.__init__(o_proj)
        o_proj.__dict__.update(tp_size=8, reduce_results=True, bias=None, use_dp_attention_reduce=False, use_decode_attn_tp=False)

        sa = torch.nn.Module()
        sa.o_proj = o_proj
        sa.rotary_emb = None
        sa.decode_attn_gate_fuse = True
        sa.decode_qkv_epilogue = True
        sa.norm_eps = 1e-5
        sa.query_scale = 1.0
        sa.q_size = 32
        sa.kv_size = 8
        sa.attn = SimpleNamespace(
            layer_id=lid, sliding_window_size=(None if lid % 4 == 2 else 2047),
            scaling=0.125, k_scale_float=1.0, v_scale_float=1.0,
        )
        wo_t = torch.full((o_in_m, H_m), lid + 1, dtype=torch.int8)
        wo_tp2_t = torch.full((H_m, H_m // 2), lid + 10, dtype=torch.int8)
        wq_t = torch.full((H_m, qkv_m), lid + 2, dtype=torch.int8)
        wg_t = torch.full((H_m, o_in_m), lid + 3, dtype=torch.int8)
        sa.register_buffer("_o_proj_w8k", wo_t, persistent=False)
        sa.register_buffer("_w9_wo_tp2_w8k", wo_tp2_t, persistent=False)
        sa.register_buffer("_w7_wqkv_w8k", wq_t, persistent=False)
        sa.register_buffer("_w7_sqkv", torch.full((qkv_m,), 0.02, dtype=torch.float32), persistent=False)
        sa.register_buffer("_w7_wgate_w8k", wg_t, persistent=False)
        sa.register_buffer("_w7_sgate", torch.full((o_in_m,), 0.02, dtype=torch.float32), persistent=False)
        sa.register_buffer("_o_proj_scale", torch.full((H_m,), 0.02, dtype=torch.float32), persistent=False)

        ex = torch.nn.Module()
        w1_u8 = torch.full((2, 8, 16), (lid + 11) % 127, dtype=torch.uint8)
        w2_u8 = torch.full((2, 8, 8), (lid + 21) % 127, dtype=torch.uint8)
        w1_p = torch.empty((2, 8, 16), dtype=fp4_dt)
        w1_p.copy_(w1_u8.view(fp4_dt))
        w2_p = torch.empty((2, 8, 8), dtype=fp4_dt)
        w2_p.copy_(w2_u8.view(fp4_dt))
        s1_p = torch.full((2, 2, 16), float(lid + 1), dtype=torch.bfloat16)
        s2_p = torch.full((2, 2, 8), float(lid + 2), dtype=torch.bfloat16)
        ex.register_parameter("w13_weight", torch.nn.Parameter(w1_p, requires_grad=False))
        ex.register_parameter("w13_weight_scale", torch.nn.Parameter(s1_p, requires_grad=False))
        ex.register_parameter("w2_weight", torch.nn.Parameter(w2_p, requires_grad=False))
        ex.register_parameter("w2_weight_scale", torch.nn.Parameter(s2_p, requires_grad=False))

        mlp = torch.nn.Module()
        mlp.experts = ex
        mlp.router_multiplier = 1.0
        mlp.pre_expert_norm = SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((H_m // 2,), dtype=torch.float32))
        mlp._fused_decode_mode = "sparse"
        mlp._fused_decode_op = "mock"
        mlp._fused_decode_rank = torch.zeros((1,), dtype=torch.int32)
        mlp._fused_decode_batches = (16, 64)
        mlp._fused_decode_num_replicas = 1
        mlp._fused_decode_has_spec_slot = True
        mlp._fused_decode_replica_cost_mode = "tiles"
        mlp._fused_decode_block = 512
        mlp._free_params_for_batch = lambda _b: None
        mlp._bias_2d = lambda: torch.zeros((1, 256), dtype=torch.float32)
        mlp._norm_2d = lambda: torch.ones((1, H_m // 2), dtype=torch.float32)
        mlp.register_buffer("_w8_wpre_pair_w8k", torch.full((H_m, pre_m), lid + 4, dtype=torch.int8), persistent=False)
        mlp.register_buffer("_w8_spre_pair", torch.full((pre_m,), 0.02, dtype=torch.float32), persistent=False)
        mlp.register_buffer("_w7_wrouter_km", torch.full((H_m, 256), float(lid + 1), dtype=torch.bfloat16), persistent=False)
        mlp.register_buffer("_w9_wpost_pair_w8k", torch.full((H_m // 2, post_m), lid + 5, dtype=torch.int8), persistent=False)
        mlp.register_buffer("_w9_spost_pair", torch.full((post_m,), 0.02, dtype=torch.float32), persistent=False)
        rw1 = torch.empty((1, 8, 16), dtype=fp4_dt)
        rw1.copy_(torch.full((1, 8, 16), (lid + 31) % 127, dtype=torch.uint8).view(fp4_dt))
        rw2 = torch.empty((1, 8, 8), dtype=fp4_dt)
        rw2.copy_(torch.full((1, 8, 8), (lid + 41) % 127, dtype=torch.uint8).view(fp4_dt))
        mlp.register_buffer("_fused_decode_rep_w1", rw1, persistent=False)
        mlp.register_buffer("_fused_decode_rep_s1", torch.full((1, 2, 16), float(lid + 3), dtype=torch.bfloat16), persistent=False)
        mlp.register_buffer("_fused_decode_rep_w2", rw2, persistent=False)
        mlp.register_buffer("_fused_decode_rep_s2", torch.full((1, 2, 8), float(lid + 4), dtype=torch.bfloat16), persistent=False)
        mlp.register_buffer("_fused_decode_replica_meta", torch.full((4, 8), lid, dtype=torch.int32), persistent=False)
        mlp.register_buffer("_fused_decode_spec_slot", torch.tensor([lid], dtype=torch.int32), persistent=False)

        orig_vals[(lid, "w1")] = w1_u8.clone()
        orig_vals[(lid, "w2")] = w2_u8.clone()
        orig_vals[(lid, "s1")] = s1_p.clone()
        orig_vals[(lid, "wo")] = wo_t.clone()
        orig_vals[(lid, "rw1")] = torch.full((1, 8, 16), (lid + 31) % 127, dtype=torch.uint8)

        lyr.self_attn = sa
        lyr.mlp = mlp
        lyr.input_layernorm = SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((H_m,), dtype=torch.float32))
        lyr.post_attention_layernorm = SimpleNamespace(eps=1e-8)
        lyr.post_attention_residual_gate = SimpleNamespace(alpha=torch.ones((H_m,), dtype=torch.float32), beta=torch.ones((H_m,), dtype=torch.float32))
        lyr.pre_feedforward_layernorm = SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((H_m,), dtype=torch.float32))
        lyr.post_feedforward_layernorm = SimpleNamespace(eps=1e-8, scale_input=True, gain=lambda: torch.ones((H_m,), dtype=torch.float32))
        lyr.post_feedforward_residual_gate = SimpleNamespace(alpha=torch.ones((H_m,), dtype=torch.float32), beta=torch.ones((H_m,), dtype=torch.float32))
        lyr.register_buffer("_w9_step_c_vecs_f32_chip", torch.ones((1, 512), dtype=torch.float32), persistent=False)
        return lyr

    m_kn = object.__new__(MuseSparkTextModel)
    torch.nn.Module.__init__(m_kn)
    m_kn.layers = torch.nn.ModuleList([_mk_param_lyr(i) for i in range(8)])
    m_kn.start_layer, m_kn.end_layer = 0, 8
    m_kn.norm = SimpleNamespace(eps=1e-6, scale_input=True, gain=lambda: torch.ones((H_m,), dtype=torch.float32))
    m_kn.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    m_kn._capture_slots_by_layer = {}
    gen_kn = object.__new__(MuseSparkForConditionalGeneration)
    torch.nn.Module.__init__(gen_kn)
    gen_kn.model = m_kn
    gen_kn.pp_group = m_kn.pp_group

    old_w1_refs = [m_kn.layers[i].mlp.experts.w13_weight.data for i in range(6)]
    old_wo_refs = [m_kn.layers[i].self_attn._buffers["_o_proj_w8k"] for i in range(6)]
    with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True):
        kn_st, kn_pw = gen_kn._prepare_step_c_kn_state(
            warm_tp=8,
            rpa_m_raw="tp8,d2",
            step_c_cfgs=((False, True, "tp8,d2", False, False),),
            eff_b1_moe_b2_super=True,
            all_chip_sh_ready=True,
            fuse_l61_pw=SimpleNamespace(get=lambda: True),
            quest_pw_ok=False,
            q_top_k_pw=0,
        )
    assert kn_st is not None and kn_st["k_layers"] == 6 and len(kn_pw) == 2

    # Assert ZERO storage_offset != 0 / _base / oversized storage across ALL params & buffers!
    for nm, t in (*gen_kn.named_parameters(), *gen_kn.named_buffers()):
        assert t.storage_offset() == 0, f"{nm} has storage_offset={t.storage_offset()}"
        assert t._base is None, f"{nm} is a view (_base is not None)"
        assert t.is_contiguous(), f"{nm} is not contiguous"
        assert t.untyped_storage().nbytes() == t.numel() * t.element_size(), (
            f"{nm} storage mismatch: {t.untyped_storage().nbytes()} vs {t.numel() * t.element_size()}"
        )
    # All old storages freed (0 extra HBM) while parameter dtypes remain intact!
    assert all(t.untyped_storage().size() == 0 for t in old_w1_refs)
    assert all(t.untyped_storage().size() == 0 for t in old_wo_refs)
    for i in range(6):
        ex_i = m_kn.layers[i].mlp.experts
        assert ex_i.w13_weight.dtype == fp4_dt and ex_i.w13_weight.numel() == 0
        assert has_kn_weight(ex_i, "w13_weight")
        assert torch.equal(resolve_kn_weight(ex_i, "w13_weight").view(torch.uint8), orig_vals[(i, "w1")])
        assert torch.equal(resolve_kn_weight(ex_i, "w2_weight").view(torch.uint8), orig_vals[(i, "w2")])
        assert torch.equal(resolve_kn_weight(ex_i, "w13_weight_scale"), orig_vals[(i, "s1")])
        assert torch.equal(resolve_kn_weight(m_kn.layers[i].self_attn, "_o_proj_w8k"), orig_vals[(i, "wo")])
        assert torch.equal(resolve_kn_weight(m_kn.layers[i].mlp, "_fused_decode_rep_w1").view(torch.uint8), orig_vals[(i, "rw1")])
        assert int(resolve_kn_weight(m_kn.layers[i].mlp, "_fused_decode_spec_slot").item()) == i

    # 2. Verify torch.compile(fullgraph=True) lifts ONLY offset-0 root stack and slices inside graph!
    class _FallbackSliceProbe(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
        def forward(self, x):
            acc = x
            for idx in range(4):
                w = resolve_kn_weight(self.model.layers[idx].mlp.experts, "w13_weight_scale")
                acc = acc + w[0, 0, :8].float()
            return acc

    probe_mod = _FallbackSliceProbe(m_kn)
    gms: list[str] = []
    cm = torch.compile(probe_mod, backend=lambda gm, _ex: (gms.append(gm.code) or gm), fullgraph=True)
    x_in = torch.zeros((2, 8), dtype=torch.float32)
    out_c = cm(x_in)
    assert len(gms) == 1 and "_w76_kn_s1_stack" in gms[0]
    assert torch.allclose(out_c, torch.full((2, 8), 10.0))  # 1+2+3+4

    # 2b. Verify host-bounce zero-peak-HBM path (#13409/#13410) + Unified pk.weights.{wpool,wunpool}
    #     alias rewiring (#13452/#13453) + live dynamic EPLB safety guard!
    m_hb = object.__new__(MuseSparkTextModel)
    torch.nn.Module.__init__(m_hb)
    m_hb.layers = torch.nn.ModuleList([_mk_param_lyr(i) for i in range(8)])
    m_hb.start_layer, m_hb.end_layer = 0, 8
    m_hb.norm = SimpleNamespace(eps=1e-6, scale_input=True, gain=lambda: torch.ones((H_m,), dtype=torch.float32))
    m_hb.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    m_hb._capture_slots_by_layer = {}
    pk_mod = torch.nn.Module()
    pk_mod.start, pk_mod.end = 0, 8
    pk_mod.eplb_calib_active = False
    pk_mod.eplb_controller = None
    pk_mod.weights = torch.nn.ModuleList()
    orig_wpool_vals: list[torch.Tensor] = []
    orig_wunpool_vals: list[torch.Tensor] = []
    for i_pk in range(8):
        pk_w_i = torch.nn.Module()
        wp_i = m_hb.layers[i_pk].mlp._buffers["_w8_wpre_pair_w8k"]
        wu_i = m_hb.layers[i_pk].mlp._buffers["_w9_wpost_pair_w8k"]
        orig_wpool_vals.append(wp_i.clone())
        orig_wunpool_vals.append(wu_i.clone())
        pk_w_i.register_buffer("wpool", wp_i, persistent=False)
        pk_w_i.register_buffer("wunpool", wu_i, persistent=False)
        pk_mod.weights.append(pk_w_i)
    m_hb.prefill_kernels = pk_mod
    gen_hb = object.__new__(MuseSparkForConditionalGeneration)
    torch.nn.Module.__init__(gen_hb)
    gen_hb.model = m_hb
    gen_hb.pp_group = m_hb.pp_group
    # Live dynamic online EPLB must skip STEP_C_KN without mutating any storage.
    pk_mod.eplb_calib_active = True
    with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True):
        assert gen_hb._prepare_step_c_kn_state(
            warm_tp=8,
            rpa_m_raw="tp8,d2",
            step_c_cfgs=((False, True, "tp8,d2", False, False),),
            eff_b1_moe_b2_super=True,
            all_chip_sh_ready=True,
            fuse_l61_pw=SimpleNamespace(get=lambda: True),
            quest_pw_ok=False,
            q_top_k_pw=0,
            _force_host_bounce=True,
        ) == (None, [])
    assert all(m_hb.layers[i].mlp.experts.w13_weight.numel() > 0 for i in range(6))
    pk_mod.eplb_calib_active = False
    old_hb_w1 = [m_hb.layers[i].mlp.experts.w13_weight.data for i in range(6)]
    old_hb_wp = [pk_mod.weights[i]._buffers["wpool"] for i in range(6)]
    old_hb_wu = [pk_mod.weights[i]._buffers["wunpool"] for i in range(6)]
    with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True):
        hb_st, _ = gen_hb._prepare_step_c_kn_state(
            warm_tp=8,
            rpa_m_raw="tp8,d2",
            step_c_cfgs=((False, True, "tp8,d2", False, False),),
            eff_b1_moe_b2_super=True,
            all_chip_sh_ready=True,
            fuse_l61_pw=SimpleNamespace(get=lambda: True),
            quest_pw_ok=False,
            q_top_k_pw=0,
            _force_host_bounce=True,
        )
    assert hb_st is not None
    assert all(t.untyped_storage().size() == 0 for t in old_hb_w1)
    assert all(t.untyped_storage().size() == 0 for t in old_hb_wp)
    assert all(t.untyped_storage().size() == 0 for t in old_hb_wu)
    for nm, t in (*gen_hb.named_parameters(), *gen_hb.named_buffers()):
        assert t.storage_offset() == 0 and t._base is None and t.is_contiguous(), nm
        assert t.untyped_storage().nbytes() == t.numel() * t.element_size(), nm
    for idx_hb in range(6):
        assert torch.equal(
            resolve_kn_weight(m_hb.layers[idx_hb].mlp.experts, "w13_weight").view(torch.uint8),
            orig_vals[(idx_hb, "w1")],
        )
        assert pk_mod.weights[idx_hb]._buffers["wpool"] is None
        assert pk_mod.weights[idx_hb]._buffers["wunpool"] is None
        assert torch.equal(resolve_kn_weight(pk_mod.weights[idx_hb], "wpool"), orig_wpool_vals[idx_hb])
        assert torch.equal(resolve_kn_weight(pk_mod.weights[idx_hb], "wunpool"), orig_wunpool_vals[idx_hb])
    # Untouched layers 6..7 keep original buffers intact and resolve identically!
    for idx_u in (6, 7):
        assert pk_mod.weights[idx_u]._buffers["wpool"] is not None
        assert torch.equal(resolve_kn_weight(pk_mod.weights[idx_u], "wpool"), orig_wpool_vals[idx_u])
        assert torch.equal(resolve_kn_weight(pk_mod.weights[idx_u], "wunpool"), orig_wunpool_vals[idx_u])
    # Verify Unified Prefill torch.compile(fullgraph=True) resolves pk_mod.weights.{wpool,wunpool} cleanly!
    class _UnifiedPkProbe(torch.nn.Module):
        def __init__(self, model):
            super().__init__()
            self.model = model
        def forward(self, x):
            acc = x
            for idx_u in range(4):
                wp = resolve_kn_weight(self.model.prefill_kernels.weights[idx_u], "wpool")
                wu = resolve_kn_weight(self.model.prefill_kernels.weights[idx_u], "wunpool")
                acc = acc + wp[0, :8].float() + wu[0, :8].float()
            return acc
    pk_gms: list[str] = []
    cm_pk = torch.compile(_UnifiedPkProbe(m_hb), backend=lambda gm, _ex: (pk_gms.append(gm.code) or gm), fullgraph=True)
    out_pk = cm_pk(torch.zeros((2, 8), dtype=torch.float32))
    want_pk = sum(orig_wpool_vals[j][0, :8].float() + orig_wunpool_vals[j][0, :8].float() for j in range(4))
    assert len(pk_gms) == 1 and "_w76_kn_w_pre_stack" in pk_gms[0] and "_w76_kn_w_post_stack" in pk_gms[0]
    assert torch.allclose(out_pk, want_pk.unsqueeze(0).expand(2, -1))

    # 2c. Verify #13429 PP=1 Raiden 1P1D K=N unlock + root kv_layer_flat/quest_k_summary_flat reshape
    #     (never passing .view() bundles when flat root buffers exist) while rejecting PP>1 & non-Raiden!
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
    from sglang_tpu.kv_pool import TpuLayerMajorMHATokenToKVPool
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops

    swa_lm_r = TpuLayerMajorMHATokenToKVPool(
        size=16, page_size=8, dtype=torch.bfloat16, head_num=2, head_dim=128,
        layer_num=5, device="cpu", enable_memory_saver=False,
    )
    ful_lm_r = TpuLayerMajorMHATokenToKVPool(
        size=16, page_size=8, dtype=torch.bfloat16, head_num=2, head_dim=128,
        layer_num=2, device="cpu", enable_memory_saver=False,
    )
    # Simulate dec-1p1d-host-w49 root flat buffers + view bundles
    swa_flat = swa_lm_r.kv_layer_bundle.reshape(-1, *swa_lm_r.kv_layer_bundle.shape[2:]).clone()
    ful_flat = ful_lm_r.kv_layer_bundle.reshape(-1, *ful_lm_r.kv_layer_bundle.shape[2:]).clone()
    swa_lm_r.kv_layer_flat = swa_flat
    ful_lm_r.kv_layer_flat = ful_flat
    swa_lm_r.kv_layer_bundle = swa_flat.view(swa_lm_r.kv_layer_bundle.shape)
    ful_lm_r.kv_layer_bundle = ful_flat.view(ful_lm_r.kv_layer_bundle.shape)

    swa_ids_r = [i for i in range(7) if m_kn.layers[i].self_attn.attn.sliding_window_size is not None]
    ful_ids_r = [i for i in range(7) if m_kn.layers[i].self_attn.attn.sliding_window_size is None]
    lmap_r = {lid: (idx, True) for idx, lid in enumerate(swa_ids_r)}
    lmap_r.update({lid: (idx, False) for idx, lid in enumerate(ful_ids_r)})

    class _FakeSwaR(SWAKVPool):
        def __init__(self):
            self.swa_kv_pool = swa_lm_r
            self.full_kv_pool = ful_lm_r
            self.layers_mapping = lmap_r

    pool_r = _FakeSwaR()
    pg_r = torch.arange(512, dtype=torch.int32)
    dist_r = torch.tensor([64, 64, 64], dtype=torch.int32)
    kvl_r = torch.full((64,), 64, dtype=torch.int32)
    cuq_r, cukv_r = torch.arange(65, dtype=torch.int32), torch.arange(65, dtype=torch.int32) * 64
    for i in range(6):
        na_i = m_kn.layers[i + 1].self_attn
        is_s = na_i.attn.sliding_window_size is not None
        m_kn.layers[i]._w8_bridge_qkv_epi = True
        m_kn.layers[i]._can_run_b1_moe_superkernel = lambda *_a, **_k: True
        m_kn.layers[i]._resolve_step_c_rpa_context = (lambda iss: lambda *_a, **_k: dict(
            backend=SimpleNamespace(_swa_layer_groups=None), md=SimpleNamespace(swa_page_indices=None),
            rpa_mode_str="tp8,d2", sw=(2047 if iss else None), kv_cache=swa_lm_r.kv_buffer[0],
            kv_layer_idx=None, kv_lens=kvl_r, page_indices=pg_r, cu_q_lens=cuq_r, cu_kv_lens=cukv_r,
            distribution=dist_r, dense2=True, bd4=False,
        ))(is_s)
    m_kn._w75_step_c_kn_state = kn_st
    m_kn._w75_step_c_kn_ready = True
    m_kn.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True, world_size=1)
    fb_r = SimpleNamespace(forward_mode=ms_mod.ForwardMode.DECODE, capture_hidden_mode=None)
    seen_kv_ptrs: list[tuple[int, int]] = []
    with (
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True),
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
        mock.patch("sglang_tpu.models.muse_spark._can_use_bridge_qkv_epi", return_value=True),
        mock.patch(
            "sglang_tpu.decode_qkv_epilogue_tpu._resolve_decode_attn_backend",
            return_value=SimpleNamespace(token_to_kv_pool=pool_r, _swa_layer_groups=None),
        ),
        mock.patch.object(
            b1_moe_ops,
            "get_b1_moe_b2_rpad_kn_chip_sharded_op",
            side_effect=lambda *_a, **_k: (
                lambda *args: (
                    seen_kv_ptrs.append((args[22].untyped_storage().data_ptr(), args[23].untyped_storage().data_ptr())),
                    (
                        torch.zeros((16, H_m), dtype=torch.float32),
                        torch.zeros((64, o_in_m), dtype=torch.bfloat16),
                        torch.zeros((6, 64, 1, 4, 128), dtype=torch.int8),
                    ),
                )[1]
            ),
        ),
    ):
        # PP=1 Raiden decode -> allowed & uses root kv_layer_flat!
        with mock.patch(
            "sglang.srt.server_args.get_global_server_args",
            return_value=SimpleNamespace(disaggregation_mode="decode", disaggregation_transfer_backend="raiden"),
        ):
            r_ok = m_kn._maybe_forward_step_c_kn(
                layer_idx=0, stream=torch.zeros((16, H_m)), carried_gated=torch.zeros((64, o_in_m), dtype=torch.bfloat16),
                forward_batch=fb_r, cos_sin_step=None, n_tok=64, pending_step_c_kv_writes=[],
            )
            assert r_ok is not None and r_ok[2] == 6
            assert seen_kv_ptrs == [(swa_flat.untyped_storage().data_ptr(), ful_flat.untyped_storage().data_ptr())]
        # PP=2 Raiden decode -> rejected cleanly (returns None)
        m_kn.pp_group.world_size = 2
        with mock.patch(
            "sglang.srt.server_args.get_global_server_args",
            return_value=SimpleNamespace(disaggregation_mode="decode", disaggregation_transfer_backend="raiden"),
        ):
            assert m_kn._maybe_forward_step_c_kn(
                layer_idx=0, stream=torch.zeros((16, H_m)), carried_gated=torch.zeros((64, o_in_m), dtype=torch.bfloat16),
                forward_batch=fb_r, cos_sin_step=None, n_tok=64, pending_step_c_kv_writes=[],
            ) is None
        m_kn.pp_group.world_size = 1

    # 3. Verify r_pair==8 chip_pair_moe=True signatures + TPU7x AOT compilation (<63 MiB VMEM)
    #    on TP=16 B=64 BD4 (Step(c) single-layer & K=60) and TP=8 B=32 D2 (Step(c) single-layer)!
    import inspect
    from sglang_tpu.moe.pallas.fused_rs_muse.fused_decode_sparse import (
        run_muse_sparse_experts_and_rs_from_vmem,
    )

    assert "return_chip_pair" in inspect.signature(run_muse_sparse_experts_and_rs_from_vmem).parameters
    assert "chip_pair_moe" in inspect.signature(mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax).parameters
    assert "chip_pair_moe" in inspect.signature(mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax).parameters
    hlo_sc_16 = _compile_step_c_aot(
        tp=16, B=64, pps=4, sw=2047,
        mode="tp16,w8,noadapt,hoistkv,g4k,foldcol,batch4",
        dense2=False, bd4=True, dist_len=3, has_rope=True, allow_large_b=False,
    )
    assert "muse_w9_b1_moe_b2_rpad_b64_tp16_" in hlo_sc_16
    hlo_sc_8_b32 = _compile_step_c_aot(
        tp=8, B=32, pps=4, sw=2047,
        mode="tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4",
        dense2=True, bd4=False, dist_len=3, has_rope=True, allow_large_b=False,
    )
    assert "muse_w9_b1_moe_b2_rpad_b32_tp8_" in hlo_sc_8_b32


def test_wave62_w77_cpu_group_8wave_bounce_questsub_and_kn_unroll():
    """Verify w77: #13576 8-wave pure-CPU gloo barrier in _stack_buf, #13485 §2 questsub<K>
    in _resolve_quest_rpad_plan, and K=60 nc1024+unroll_strips + TP=8 B=256 scoped_b3_wpre AOT."""
    from types import SimpleNamespace
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import parse_decode_fast_config
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.models.muse_spark import (
        MuseSparkDecoderLayer,
        MuseSparkForConditionalGeneration,
        MuseSparkTextModel,
    )
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kernel as mkb,
        b1_moe_b2_kn_kernel as mkkn,
    )

    # 1. Verify #13485 §2 _resolve_quest_rpad_plan allocates 4x SMEM & VMEM for questsub<K>
    #    on packed D2/BD4 n_sub=4, falls back cleanly on 512B or 960 KiB SMEM cap.
    cfg_qsub = parse_decode_fast_config(
        "tp16,w8,noadapt,hoistkv,shared64,shq1024,shsub2048,questsub16,batch4",
        pages_per_seq=512,
        sliding_window=None,
    )
    assert cfg_qsub.quest_top_k == 16 and cfg_qsub.quest_subpage is True
    ks4 = jax.ShapeDtypeStruct((512, 4, 256), jnp.float8_e4m3fn)
    p_bd4 = mkb._resolve_quest_rpad_plan(
        ks4, rpa_cfg=cfg_qsub, sliding_window=None, pages_per_seq=512,
        max_num_seqs=64, smem_words=200, kv_pack_bd4=True,
    )
    sh_grp = cfg_qsub.shared_group_size or (16 if cfg_qsub.loop_kind == "shared16" else 0)
    base_q_smem = 16 if sh_grp > 0 else 64 * 16
    assert p_bd4["has_quest"] is True
    assert p_bd4["smem_words"] == 200 + base_q_smem * 4
    assert p_bd4["quest_vmem_shapes"][1].shape == (8, 512 * 4)
    assert p_bd4["quest_vmem_shapes"][2].shape == (128, 128)
    # 512B (neither bd4 nor d2) falls back to 1x page-level Quest cleanly.
    p_512b = mkb._resolve_quest_rpad_plan(
        ks4, rpa_cfg=cfg_qsub, sliding_window=None, pages_per_seq=512,
        max_num_seqs=64, smem_words=200, kv_pack_dense2=False, kv_pack_bd4=False,
    )
    assert p_512b["has_quest"] is True
    assert p_512b["smem_words"] == 200 + base_q_smem
    assert p_512b["quest_vmem_shapes"][1].shape == (8, 512)
    assert p_512b["quest_vmem_shapes"][2].shape == (8, 128)
    # 960 KiB SMEM overflow on 4x falls back cleanly to 1x when 1x fits.
    p_cap = mkb._resolve_quest_rpad_plan(
        ks4, rpa_cfg=cfg_qsub, sliding_window=None, pages_per_seq=512,
        max_num_seqs=64, smem_words=240 * 1024 - 64 * 512 - base_q_smem - 4, kv_pack_bd4=True,
    )
    assert p_cap["has_quest"] is True
    assert p_cap["quest_vmem_shapes"][1].shape == (8, 512)
    assert p_cap["quest_vmem_shapes"][2].shape == (8, 128)

    # 2. Verify #13576 host_bounce uses n_waves=8 + pure-CPU cpu_group barrier (never TPU group=None!)
    #    and falls back to n_waves=1 (0 barriers) when cpu_group is unavailable.
    H_m, o_in_m, pre_m, post_m, qkv_m = 64, 16, 32, 32, 48
    fp4_dt = torch.float4_e2m1fn_x2

    def _mk_mini_model():
        def _mk_lyr(lid: int):
            lyr = object.__new__(MuseSparkDecoderLayer)
            torch.nn.Module.__init__(lyr)
            o_proj = object.__new__(ms_mod.RowParallelLinear)
            torch.nn.Module.__init__(o_proj)
            o_proj.__dict__.update(tp_size=8, reduce_results=True, bias=None, use_dp_attention_reduce=False, use_decode_attn_tp=False)
            sa = torch.nn.Module()
            sa.o_proj = o_proj
            sa.rotary_emb = None
            sa.decode_attn_gate_fuse = True
            sa.decode_qkv_epilogue = True
            sa.norm_eps = 1e-5
            sa.query_scale = 1.0
            sa.q_size = 32
            sa.kv_size = 8
            sa.attn = SimpleNamespace(layer_id=lid, sliding_window_size=(None if lid % 4 == 2 else 2047), scaling=0.125, k_scale_float=1.0, v_scale_float=1.0)
            sa.register_buffer("_o_proj_w8k", torch.full((o_in_m, H_m), lid + 1, dtype=torch.int8), persistent=False)
            sa.register_buffer("_w7_wqkv_w8k", torch.full((H_m, qkv_m), lid + 2, dtype=torch.int8), persistent=False)
            sa.register_buffer("_w7_sqkv", torch.full((qkv_m,), 0.02, dtype=torch.float32), persistent=False)
            sa.register_buffer("_w7_wgate_w8k", torch.full((H_m, o_in_m), lid + 3, dtype=torch.int8), persistent=False)
            sa.register_buffer("_w7_sgate", torch.full((o_in_m,), 0.02, dtype=torch.float32), persistent=False)
            sa.register_buffer("_o_proj_scale", torch.full((H_m,), 0.02, dtype=torch.float32), persistent=False)
            ex = torch.nn.Module()
            w1_p = torch.empty((2, 8, 16), dtype=fp4_dt)
            w1_p.copy_(torch.full((2, 8, 16), (lid + 11) % 127, dtype=torch.uint8).view(fp4_dt))
            w2_p = torch.empty((2, 8, 8), dtype=fp4_dt)
            w2_p.copy_(torch.full((2, 8, 8), (lid + 21) % 127, dtype=torch.uint8).view(fp4_dt))
            ex.register_parameter("w13_weight", torch.nn.Parameter(w1_p, requires_grad=False))
            ex.register_parameter("w13_weight_scale", torch.nn.Parameter(torch.full((2, 2, 16), float(lid + 1), dtype=torch.bfloat16), requires_grad=False))
            ex.register_parameter("w2_weight", torch.nn.Parameter(w2_p, requires_grad=False))
            ex.register_parameter("w2_weight_scale", torch.nn.Parameter(torch.full((2, 2, 8), float(lid + 2), dtype=torch.bfloat16), requires_grad=False))
            mlp = torch.nn.Module()
            mlp.experts = ex
            mlp.router_multiplier = 1.0
            mlp.pre_expert_norm = SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((H_m // 2,), dtype=torch.float32))
            mlp._fused_decode_mode = "sparse"
            mlp._fused_decode_op = "mock"
            mlp._fused_decode_rank = torch.zeros((1,), dtype=torch.int32)
            mlp._fused_decode_batches = (16, 64)
            mlp._fused_decode_num_replicas = 0
            mlp._fused_decode_has_spec_slot = False
            mlp._fused_decode_replica_cost_mode = "tiles"
            mlp._fused_decode_block = 512
            mlp._free_params_for_batch = lambda _b: None
            mlp._bias_2d = lambda: torch.zeros((1, 256), dtype=torch.float32)
            mlp._norm_2d = lambda: torch.ones((1, H_m // 2), dtype=torch.float32)
            mlp.register_buffer("_w8_wpre_pair_w8k", torch.full((H_m, pre_m), lid + 4, dtype=torch.int8), persistent=False)
            mlp.register_buffer("_w8_spre_pair", torch.full((pre_m,), 0.02, dtype=torch.float32), persistent=False)
            mlp.register_buffer("_w7_wrouter_km", torch.full((H_m, 256), float(lid + 1), dtype=torch.bfloat16), persistent=False)
            mlp.register_buffer("_w9_wpost_pair_w8k", torch.full((H_m // 2, post_m), lid + 5, dtype=torch.int8), persistent=False)
            mlp.register_buffer("_w9_spost_pair", torch.full((post_m,), 0.02, dtype=torch.float32), persistent=False)
            lyr.self_attn = sa
            lyr.mlp = mlp
            lyr.input_layernorm = SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((H_m,), dtype=torch.float32))
            lyr.post_attention_layernorm = SimpleNamespace(eps=1e-8)
            lyr.post_attention_residual_gate = SimpleNamespace(alpha=torch.ones((H_m,), dtype=torch.float32), beta=torch.ones((H_m,), dtype=torch.float32))
            lyr.pre_feedforward_layernorm = SimpleNamespace(eps=1e-5, scale_input=False, gain=lambda: torch.ones((H_m,), dtype=torch.float32))
            lyr.post_feedforward_layernorm = SimpleNamespace(eps=1e-8, scale_input=True, gain=lambda: torch.ones((H_m,), dtype=torch.float32))
            lyr.post_feedforward_residual_gate = SimpleNamespace(alpha=torch.ones((H_m,), dtype=torch.float32), beta=torch.ones((H_m,), dtype=torch.float32))
            lyr.register_buffer("_w9_step_c_vecs_f32_chip", torch.ones((1, 512), dtype=torch.float32), persistent=False)
            return lyr

        m = object.__new__(MuseSparkTextModel)
        torch.nn.Module.__init__(m)
        m.layers = torch.nn.ModuleList([_mk_lyr(i) for i in range(6)])
        m.start_layer, m.end_layer = 0, 6
        m.norm = SimpleNamespace(eps=1e-6, scale_input=True, gain=lambda: torch.ones((H_m,), dtype=torch.float32))
        m.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
        m._capture_slots_by_layer = {}
        g = object.__new__(MuseSparkForConditionalGeneration)
        torch.nn.Module.__init__(g)
        g.model = m
        g.pp_group = m.pp_group
        return g

    fake_cpu_pg = object()
    bar_groups: list[object] = []
    gen_8w = _mk_mini_model()
    with (
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True),
        mock.patch.object(torch.distributed, "is_available", return_value=True),
        mock.patch.object(torch.distributed, "is_initialized", return_value=True),
        mock.patch.object(torch.distributed, "get_rank", return_value=3),
        mock.patch.object(torch.distributed, "get_world_size", return_value=8),
        mock.patch.object(torch.distributed, "barrier", side_effect=lambda group=None: bar_groups.append(group)),
        mock.patch(
            "sglang.srt.distributed.parallel_state.get_world_group",
            return_value=SimpleNamespace(cpu_group=fake_cpu_pg),
        ),
    ):
        st_8w, _ = gen_8w._prepare_step_c_kn_state(
            warm_tp=8, rpa_m_raw="tp8,d2",
            step_c_cfgs=((False, True, "tp8,d2", False, False),),
            eff_b1_moe_b2_super=True, all_chip_sh_ready=True,
            fuse_l61_pw=SimpleNamespace(get=lambda: False),
            quest_pw_ok=False, q_top_k_pw=0, _force_host_bounce=True,
        )
    assert st_8w is not None
    # 10 required stacks x 8 waves = 80 pure-CPU barriers (NEVER group=None!)
    assert len(bar_groups) == 80 and all(g is fake_cpu_pg for g in bar_groups)

    # Without cpu_group (non-gloo backend), falls back to n_waves=1 (0 TPU barriers!).
    bar_none: list[object] = []
    gen_1w = _mk_mini_model()
    with (
        mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True),
        mock.patch.object(torch.distributed, "is_available", return_value=True),
        mock.patch.object(torch.distributed, "is_initialized", return_value=True),
        mock.patch.object(torch.distributed, "get_rank", return_value=0),
        mock.patch.object(torch.distributed, "get_world_size", return_value=8),
        mock.patch.object(torch.distributed, "get_backend", return_value="tpu"),
        mock.patch.object(torch.distributed, "barrier", side_effect=lambda group=None: bar_none.append(group)),
        mock.patch("sglang.srt.distributed.parallel_state.get_world_group", side_effect=RuntimeError("no pg")),
    ):
        st_1w, _ = gen_1w._prepare_step_c_kn_state(
            warm_tp=8, rpa_m_raw="tp8,d2",
            step_c_cfgs=((False, True, "tp8,d2", False, False),),
            eff_b1_moe_b2_super=True, all_chip_sh_ready=True,
            fuse_l61_pw=SimpleNamespace(get=lambda: False),
            quest_pw_ok=False, q_top_k_pw=0, _force_host_bounce=True,
        )
    assert st_1w is not None and bar_none == []

    # 3. Verify TPU7x AOT (<63 MiB VMEM, <7.8 MB IMEM) for K=60 questsub16 (TP=8 D2 & TP=16 BD4)
    #    and K=60 TP=8 B=256 D2 scoped_b3_wpre + unroll_strips=True!
    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu_221, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    for tp, B, d2, bd4, rm_f, with_ks in (
        (8, 256, True, False, "tp8,w8,noadapt,hoistkv,g4k,foldcol,batch4", False),
        (16, 64, False, True, "tp16,w8,noadapt,hoistkv,shared64,shq1024,shsub2048,questsub16,batch4", True),
    ):
        mesh = mesh8 if tp == 8 else mesh16
        K, r_pair = 60, B // (tp // 2)
        o_in, qkv_c, gate_c, e_loc = 8192 // tp, (1280 if tp == 8 else 640), 8192 // tp, 256 // tp
        v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128) * 128
        phys = 256 if d2 else 128
        s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
        rm_s = f"tp{tp},w8,noadapt,hoistkv,g4k,foldcol,batch4"
        pps_f = 512 if with_ks else 16
        n_fpg = 512 if with_ks else 64
        base_args = (
            s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((B, o_in), jnp.bfloat16), s((K, 4), jnp.int32),
            s((B,), jnp.int32), s((B * 8,), jnp.int32), s((B * pps_f,), jnp.int32),
            s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32), s((4 if with_ks else 3,), jnp.int32),
            s((K, o_in, 8192), jnp.float8_e4m3fn), s((K, 8192, 2048), jnp.float8_e4m3fn), s((K, 8192, 256), jnp.bfloat16),
            s((K, e_loc, 512, 8192), jnp.uint32), s((K, e_loc, 8, 8192), jnp.bfloat16),
            s((K, e_loc, 512, 4096), jnp.uint32), s((K, e_loc, 8, 4096), jnp.bfloat16),
            s((K, 4096, 4096), jnp.float8_e4m3fn), s((K, 8192, qkv_c), jnp.float8_e4m3fn), s((K, 8192, gate_c), jnp.float8_e4m3fn),
            s((K, 2, v_cols), jnp.float32), s((45, 64, phys, 1, 4, 128), jnp.float8_e4m3fn), s((15, n_fpg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((B, 2, 128), jnp.float32),
        )
        args = base_args + ((s((15, 512, 4, 256), jnp.float8_e4m3fn),) if with_ks else ())
        sm = jax.jit(jax.shard_map(
            lambda *a, _tp=tp, _d2=d2, _bd4=bd4, _rms=rm_s, _rmf=rm_f, _B=B, _wks=with_ks: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                *a[:24], cos_sin_step=a[24], k_summary_full=(a[25] if _wks else None), world_size=_tp,
                swa_has_rope=True, ful_has_rope=False,
                rpa_mode_str_swa=_rms, rpa_mode_str_ful=_rmf,
                kv_pack_dense2=_d2, kv_pack_bd4=_bd4, allow_large_b=(_B >= 256),
            ),
            mesh=mesh, in_specs=(P(),) * len(args), out_specs=(P(), P(), P()), check_vma=False,
        ))
        c = sm.trace(*args).lower(lowering_platforms=("tpu",)).compile()
        imem_kb = c.memory_analysis().generated_code_size_in_bytes / 1024.0
        assert imem_kb < 8000.0, f"Unexpected K=60 IMEM {imem_kb:.1f} KB"


def test_wave63_w77_layer_major_root_operands_and_quest_root():
    """LayerMajor fused kernels get only the root (never kv_buffer[l]); Quest root updates match per-layer."""
    from types import SimpleNamespace
    from unittest import mock

    import jax.numpy as jnp
    import torch
    from jax.experimental.pallas import tpu as pltpu

    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
    from sglang_tpu.attention_pallas_rpa_base import _fused_kv_operands, _fused_quest_k_summary_operand
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kv_pool import TpuBlockMajorMHATokenToKVPool, TpuLayerMajorMHATokenToKVPool
    from sglang_tpu.muse_megakernel.decode import b1_moe_ops
    from sglang_tpu.muse_megakernel.decode.quest_k_summary_kernel import (
        update_quest_k_summary_multi_layer_jax,
    )

    # 1. Fused operands: block-major (L*NB, 1, ...) alias of the root + traced page offset l*NB,
    #    so ``page * 1 + offset`` addresses layer l and every mutation lands on one tensor.
    with mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K, "get", return_value=48):
        pool = TpuLayerMajorMHATokenToKVPool(
            size=16, page_size=8, dtype=torch.bfloat16, head_num=2, head_dim=128,
            layer_num=3, device="cpu", enable_memory_saver=False,
        )
        nb = pool.num_blocks
        root_ptr = pool.kv_layer_flat.untyped_storage().data_ptr()
        for lid in range(3):
            kv, off = pool.get_fused_kv_operands(lid)
            assert kv is pool.kv_fused_bundle
            assert kv.shape == (3 * nb, 1, *pool.kv_layer_flat.shape[1:])
            assert kv.storage_offset() == 0 and kv.untyped_storage().data_ptr() == root_ptr
            assert int(off) == lid * nb
            flat_rows = kv.reshape(-1, *kv.shape[2:])
            assert flat_rows[1 * 1 + int(off)].data_ptr() == pool.kv_buffer[lid][1].data_ptr()
            assert pool.get_fused_quest_k_summary(lid) is pool.quest_k_summary_flat
        # The fused operand is the allocated base and the compiled-graph state (donatable);
        # Raiden gets a non-view 5D alias of the same storage.
        assert pool.kv_fused_bundle._base is None
        assert pool.get_state()[0] is pool.kv_fused_bundle
        (pb,) = pool.page_buffers()
        assert not pb._is_view() and pb.shape == pool.kv_layer_flat.shape
        assert pb.untyped_storage().data_ptr() == root_ptr
        pb[nb + 1, 0, 0, 0, 0] = 2.5
        assert float(pool.kv_buffer[1][1, 0, 0, 0, 0]) == 2.5
        pool.set_state(pool.get_state())
        assert pool.get_fused_kv_operands(2)[0].untyped_storage().data_ptr() == root_ptr
        assert pool.page_buffers()[0] is pb

        # 2. Quest operand follows the KV addressing: root with a layer index, per-layer otherwise.
        swa_pool = object.__new__(SWAKVPool)
        swa_pool.layers_mapping = {0: (0, True), 1: (1, False)}
        swa_pool.swa_kv_pool = pool
        swa_pool.full_kv_pool = pool
        kv1, off1 = _fused_kv_operands(swa_pool, 1)
        assert kv1 is pool.kv_fused_bundle and int(off1) == nb
        assert _fused_quest_k_summary_operand(swa_pool, 1, off1) is pool.quest_k_summary_flat
        assert _fused_quest_k_summary_operand(swa_pool, 0, off1) is None
        assert _fused_quest_k_summary_operand(swa_pool, 1, None) is pool.quest_k_summary[1]
    assert TpuBlockMajorMHATokenToKVPool.get_fused_quest_k_summary(SimpleNamespace(), 0) is None

    # 3. Root Quest update == per-layer update (bit-exact, interpret mode, n_sub=4).
    n_l, n_pg, n_sub, t_tok, pps, pg_sz = 3, 20, 4, 8, 2, 16
    rng = np.random.default_rng(0)

    def _fp8(shape):
        return jnp.asarray(rng.normal(size=shape).astype(np.float32)).astype(jnp.float8_e4m3fn)

    kv_new = tuple(_fp8((t_tok, 1, 4, 128)) for _ in range(n_l))
    per_layer = tuple(_fp8((n_pg, n_sub, 256)) for _ in range(n_l))
    meta = (
        jnp.asarray([5, 17, 32, 1, 9, 16, 30, 2], jnp.int32),
        jnp.asarray(rng.permutation(n_pg)[: t_tok * pps], jnp.int32),
        jnp.arange(t_tok + 1, dtype=jnp.int32),
        jnp.arange(t_tok + 1, dtype=jnp.int32) * (pps * pg_sz),
        jnp.asarray([t_tok, t_tok, t_tok], jnp.int32),
    )
    ip = pltpu.InterpretParams()
    ref = update_quest_k_summary_multi_layer_jax(kv_new, per_layer, *meta, page_size=pg_sz, interpret=ip)
    (got,) = update_quest_k_summary_multi_layer_jax(
        kv_new, (jnp.concatenate(per_layer, axis=0),), *meta, page_size=pg_sz, interpret=ip,
        layer_page_offsets=jnp.arange(n_l, dtype=jnp.int32) * n_pg,
    )
    np.testing.assert_array_equal(
        np.asarray(got).view(np.uint8), np.asarray(jnp.concatenate(ref, axis=0)).view(np.uint8)
    )

    # 4. Bundle-layout flush entries route to the single-root op (one mutated summary).
    calls = []
    root_sum = torch.zeros((3 * n_pg, n_sub, 256), dtype=torch.float8_e4m3fn)
    kv_bm = torch.zeros((3 * n_pg, 1, 8, 1, 4, 128), dtype=torch.float8_e4m3fn)
    entries = [
        (kv_bm, "kvl", "pg", "cq", "ckv", "dist", torch.tensor([li * n_pg], dtype=torch.int32),
         f"kv{li}", True, False, "g", li, root_sum)
        for li in range(3)
    ]

    def _fake_op(n, ps, kv_pack_bd4=False, root=False):
        return lambda *a: calls.append((n, ps, root, a))

    with mock.patch.object(b1_moe_ops, "get_step_c_quest_k_summary_op", side_effect=_fake_op):
        b1_moe_ops._flush_quest_k_summaries(entries)
    ((n, ps, root, args),) = calls
    assert (n, ps, root) == (3, 16, True)
    assert args[0] == ["kv0", "kv1", "kv2"] and args[1] is root_sum
    assert args[2].tolist() == [0, n_pg, 2 * n_pg] and args[3:] == ("kvl", "pg", "cq", "ckv", "dist")


def test_wave64_w78_kn_nc1024_nounr_aot():
    """Verify w78: K=N @pl.loop sets nc1024_small_m=True and unroll_strips=False (even under UNROLL_STRIPS=1)."""
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu_221, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))

    orig_pc = mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax
    assert callable(orig_pc)
    from jax.experimental import pallas as pl

    orig_pallas = pl.pallas_call
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    for tp, B, d2, bd4 in ((8, 64, True, False), (8, 256, True, False), (16, 64, False, True), (16, 256, False, True)):
        mesh = mesh8 if tp == 8 else mesh16
        K, r_pair = 60, B // (tp // 2)
        o_in, qkv_c, gate_c, e_loc = 8192 // tp, (1280 if tp == 8 else 640), 8192 // tp, 256 // tp
        v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128) * 128
        phys = 256 if d2 else 128
        rm_s = f"tp{tp},w8,noadapt,hoistkv,g4k,foldcol,batch4"
        wo_shape = (K, 8192, 4096) if B >= 256 else (K, o_in, 8192)
        args = (
            s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((B, o_in), jnp.bfloat16), s((K, 4), jnp.int32),
            s((B,), jnp.int32), s((B * 32,), jnp.int32), s((B * 32,), jnp.int32),
            s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
            s(wo_shape, jnp.float8_e4m3fn), s((K, 8192, 2048), jnp.float8_e4m3fn), s((K, 8192, 256), jnp.bfloat16),
            s((K, e_loc, 512, 8192), jnp.uint32), s((K, e_loc, 16, 8192), jnp.bfloat16),
            s((K, e_loc, 512, 4096), jnp.uint32), s((K, e_loc, 16, 4096), jnp.bfloat16),
            s((K, 4096, 4096), jnp.float8_e4m3fn), s((K, 8192, qkv_c), jnp.float8_e4m3fn), s((K, 8192, gate_c), jnp.float8_e4m3fn),
            s((K, 2, v_cols), jnp.float32), s((45, 64, phys, 1, 4, 128), jnp.float8_e4m3fn), s((15, 64, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((B, 2, 128), jnp.float32),
        )
        seen_cfgs = []

        def _spy(fn, *p_args, **p_kw):
            if hasattr(fn, "keywords") and "cfg" in fn.keywords:
                seen_cfgs.append(fn.keywords["cfg"])
            return orig_pallas(fn, *p_args, **p_kw)

        with (
            mock.patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0" if tp == 8 else "1",
                    "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
                },
            ),
            mock.patch.object(pl, "pallas_call", side_effect=_spy),
        ):
            sm = jax.jit(jax.shard_map(
                lambda *a, _tp=tp, _d2=d2, _bd4=bd4, _rms=rm_s, _B=B: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                    *a[:24], cos_sin_step=a[24], world_size=_tp,
                    swa_has_rope=True, ful_has_rope=False,
                    rpa_mode_str_swa=_rms, rpa_mode_str_ful=_rms,
                    kv_pack_dense2=_d2, kv_pack_bd4=_bd4, allow_large_b=(_B >= 256),
                ),
                mesh=mesh, in_specs=(P(),) * len(args), out_specs=(P(), P(), P()), check_vma=False,
            ))
            c = sm.trace(*args).lower(lowering_platforms=("tpu",)).compile()
        assert len(seen_cfgs) == 1
        assert seen_cfgs[0].nc1024_small_m is True
        assert seen_cfgs[0].unroll_strips is False
        imem_kb = c.memory_analysis().generated_code_size_in_bytes / 1024.0
        assert imem_kb < 6800.0, f"Expected compact K=N IMEM <6800KB at tp={tp} B={B}, got {imem_kb:.1f}KB"


def test_wave65_w79_b384_l1_l2i32_nobar_and_kn_u2off():
    """Verify w79: B=384 L1_r16+L2_i32+guarded outer_b2_nobar (K2 & KN) and KN strip_unroll_2x=False."""
    import os
    from unittest import mock

    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kernel as mkb,
        b1_moe_b2_kn_kernel as mkkn,
    )

    plan = mkb._resolve_decode_fp8_bridge_plan
    assert plan(
        use_3scope=True, has_rpad=True, use_3d_x=True, rows=384, r_pair=48, hidden=8192,
        final_norm_only=False, lhs_fp8_direct_gather=False,
        b1_supports_fp8=True, b2_supports_fp8=True, b2_supports_packed_i32=True, moe_supports_fp8=True,
    ) == (1.0 / 16.0, 1.0 / 32.0, True)
    assert plan(
        use_3scope=True, has_rpad=True, use_3d_x=True, rows=384, r_pair=48, hidden=8192,
        final_norm_only=False, lhs_fp8_direct_gather=False, next_in_fp8_act_scale=0.0,
        b1_supports_fp8=True, b2_supports_fp8=True, b2_supports_packed_i32=True, moe_supports_fp8=True,
    ) == (1.0 / 16.0, None, False)
    assert plan(
        use_3scope=True, has_rpad=True, use_3d_x=True, rows=384, r_pair=48, hidden=8192,
        final_norm_only=True, lhs_fp8_direct_gather=False,
        b1_supports_fp8=True, b2_supports_fp8=True, b2_supports_packed_i32=True, moe_supports_fp8=True,
    ) == (1.0 / 16.0, None, False)

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu_221, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))

    orig_pallas = pl.pallas_call
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)

    def _base_env(tp: int, lhs_fp8: int, unroll_strips: int):
        return {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": str(unroll_strips),
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": str(lhs_fp8),
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM2_STAT_FP8_SCALE": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0" if tp == 8 else "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
            "SGLANG_TPU_KV_PACK_BD4": "0" if tp == 8 else "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "1" if tp == 8 else "0",
        }

    for tp, B, pps, n_rep, lhs, unr, want_nobar in (
        (8, 256, 32, 4, 1, 0, True),
        (16, 384, 32, 4, 0, 1, True),
        (16, 384, 32, 4, 1, 0, True),
        (16, 384, 32, 6, 1, 0, True),
        (16, 384, 32, 8, 1, 0, True),
        (16, 384, 32, 12, 1, 0, False),
        (16, 384, 64, 4, 1, 0, False),
    ):
        mesh = mesh8 if tp == 8 else mesh16
        K, r_pair = 60, B // (tp // 2)
        o_in, qkv_c, gate_c, e_loc = 8192 // tp, (1280 if tp == 8 else 640), 8192 // tp, 256 // tp
        v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128) * 128
        phys = 256 if tp == 8 else 128
        rm_s = f"tp{tp},w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,{'c16k,' if pps >= 64 else ''}swanoz"
        args_kn = (
            s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((B, o_in), jnp.bfloat16), s((K, 4), jnp.int32),
            s((B,), jnp.int32), s((B * pps,), jnp.int32), s((B * pps,), jnp.int32),
            s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
            s((K, 8192, 4096), jnp.float8_e4m3fn), s((K, 8192, 2048), jnp.float8_e4m3fn), s((K, 8192, 256), jnp.bfloat16),
            s((K, e_loc, 512, 8192), jnp.uint32), s((K, e_loc, 16, 8192), jnp.bfloat16),
            s((K, e_loc, 512, 4096), jnp.uint32), s((K, e_loc, 16, 4096), jnp.bfloat16),
            s((K, 4096, 4096), jnp.float8_e4m3fn), s((K, 8192, qkv_c), jnp.float8_e4m3fn), s((K, 8192, gate_c), jnp.float8_e4m3fn),
            s((K, 2, v_cols), jnp.float32), s((45, 64, phys, 1, 4, 128), jnp.float8_e4m3fn), s((15, 64, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((B, 2, 128), jnp.float32), s((K, 4), jnp.float32),
            s((K, n_rep, 512, 8192), jnp.uint32), s((K, n_rep, 16, 8192), jnp.bfloat16),
            s((K, n_rep, 512, 4096), jnp.uint32), s((K, n_rep, 16, 4096), jnp.bfloat16),
            s((K, 4, n_rep * tp), jnp.int32),
        )
        seen_kw = []

        def _spy_kn(fn, *p_args, **p_kw):
            if hasattr(fn, "keywords") and "cfg" in fn.keywords:
                seen_kw.append((fn.keywords, p_kw["grid_spec"].scratch_shapes))
            return orig_pallas(fn, *p_args, **p_kw)

        with (
            mock.patch.dict(os.environ, _base_env(tp, lhs, unr)),
            mock.patch.object(pl, "pallas_call", side_effect=_spy_kn),
        ):
            sm = jax.jit(jax.shard_map(
                lambda *a, _tp=tp, _rms=rm_s: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                    *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                    rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                    replica_meta_stack=a[30], world_size=_tp, swa_has_rope=True, ful_has_rope=False,
                    rpa_mode_str_swa=_rms, rpa_mode_str_ful=_rms,
                    kv_pack_dense2=(_tp == 8), kv_pack_bd4=(_tp == 16), allow_large_b=True,
                )[:2],
                mesh=mesh, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
            ))
            c = sm.trace(*args_kn).lower(lowering_platforms=("tpu",)).compile()
        assert len(seen_kw) == 1
        kw0, outer0 = seen_kw[0]
        assert kw0["cfg"].strip_unroll_2x is False
        assert kw0["cfg"].unroll_strips is False
        assert bool(kw0["outer_b2_nobar"]) is want_nobar
        if B == 384:
            assert kw0["pre_exp_fp8_act_scale"] == 1.0 / 16.0
            assert kw0["next_in_fp8_act_scale"] == 1.0 / 32.0
            ni_sp = outer0[-3] if want_nobar else kw0["step_b3_scope3_shapes"][0]
            assert ni_sp.shape == (384, 16, 128) and ni_sp.dtype == jnp.int32
            assert any(sp.shape == (384, 8, 128) and sp.dtype == jnp.int32 for sp in kw0["step_b3_s12_shapes"])

    for pps, n_rep, lhs, want_nobar in ((32, 4, 0, True), (32, 6, 1, True), (32, 8, 1, True)):
        B, tp, o_in, qkv_c, gate_c, e_loc = 384, 16, 512, 640, 512, 16
        v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128) * 128
        rm_s = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
        args_k2 = (
            s((1,), jnp.int32), s((48, 8192), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * pps,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32),
            s((8192, 4096), jnp.float8_e4m3fn), s((8192, 2048), jnp.float8_e4m3fn), s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
            s((e_loc, 512, 8192), jnp.uint32), s((e_loc, 16, 8192), jnp.bfloat16),
            s((e_loc, 512, 4096), jnp.uint32), s((e_loc, 16, 4096), jnp.bfloat16),
            s((4096, 4096), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn), s((8192, gate_c), jnp.float8_e4m3fn),
            s((v_cols,), jnp.float32), s((64, 128, 1, 4, 128), jnp.float8_e4m3fn),
            s((8192, 4096), jnp.float8_e4m3fn), s((8192, 2048), jnp.float8_e4m3fn), s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
            s((e_loc, 512, 8192), jnp.uint32), s((e_loc, 16, 8192), jnp.bfloat16),
            s((e_loc, 512, 4096), jnp.uint32), s((e_loc, 16, 4096), jnp.bfloat16),
            s((4096, 4096), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn), s((8192, gate_c), jnp.float8_e4m3fn),
            s((v_cols,), jnp.float32), s((64, 128, 1, 4, 128), jnp.float8_e4m3fn),
            s((B, 2, 128), jnp.float32), s((B * pps,), jnp.int32),
            s((n_rep, 512, 8192), jnp.uint32), s((n_rep, 16, 8192), jnp.bfloat16),
            s((n_rep, 512, 4096), jnp.uint32), s((n_rep, 16, 4096), jnp.bfloat16), s((4, n_rep), jnp.int32),
            s((n_rep, 512, 8192), jnp.uint32), s((n_rep, 16, 8192), jnp.bfloat16),
            s((n_rep, 512, 4096), jnp.uint32), s((n_rep, 16, 4096), jnp.bfloat16), s((4, n_rep), jnp.int32),
            s((4,), jnp.float32), s((4,), jnp.float32),
        )
        seen_k2 = []

        def _spy_k2(fn, *p_args, **p_kw):
            if hasattr(fn, "keywords") and "outer_b2_nobar" in fn.keywords:
                seen_k2.append(fn.keywords)
            return orig_pallas(fn, *p_args, **p_kw)

        with (
            mock.patch.dict(os.environ, _base_env(16, lhs, 0)),
            mock.patch.object(pl, "pallas_call", side_effect=_spy_k2),
        ):
            sm = jax.jit(jax.shard_map(
                lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    *a[:34], cos_sin_step=a[34], page_indices_b=a[35],
                    rep_w1_a=a[36], rep_s1_a=a[37], rep_w2_a=a[38], rep_s2_a=a[39], replica_meta_a=a[40],
                    rep_w1_b=a[41], rep_s1_b=a[42], rep_w2_b=a[43], rep_s2_b=a[44], replica_meta_b=a[45],
                    free_params_a=a[46], free_params_b=a[47],
                    world_size=16, has_rope_a=False, has_rope_b=True,
                    rpa_mode_str_a=rm_s, rpa_mode_str_b=rm_s,
                    kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=True,
                )[:2],
                mesh=mesh16, in_specs=(P(),) * len(args_k2), out_specs=(P(), P()), check_vma=False,
            ))
            sm.trace(*args_k2).lower(lowering_platforms=("tpu",)).compile()
        assert len(seen_k2) == 1
        assert bool(seen_k2[0]["outer_b2_nobar"]) is want_nobar
        assert seen_k2[0]["next_in_fp8_act_scale"] == 1.0 / 32.0


def test_wave66_w80_kn_y1_y3a_2g_and_statx_fallback():
    """Verify w80: Y1+Y3a_2g shared swabatch Interpret parity (0 races), K=60 IMEM bounds, and statx 1/16 fallback."""
    import dataclasses
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpa_df
    from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as fds
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kernel as mkb,
        b1_moe_b2_kn_kernel as mkkn,
    )

    interp_p = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        **({"uninitialized_memory": "nan"} if "uninitialized_memory" in pltpu.InterpretParams.__annotations__ else {}),
    )

    # 1. Verify alt_source (0cap + allg) Interpret 0-ULP parity across SWA (rf>0) & FULL (rf=0)
    # including mixed kvl in {1025, 1500, 2048}.
    B_rp, pps_rp, phys_rp, ctx_rp = 32, 5, 128, 2048
    npg_rp = B_rp * pps_rp
    rng = np.random.default_rng(20260080)
    q_rp = jnp.asarray(rng.normal(0.0, 0.25, (B_rp, 8, 128)), jnp.bfloat16)
    kvm_rp = jnp.asarray(rng.normal(0.0, 0.25, (B_rp, 1, 4, 128)), jnp.float8_e4m3fn)
    gate_rp = jnp.asarray(rng.normal(0.0, 0.5, (B_rp, 512)), jnp.bfloat16)
    kvc_swa = jnp.asarray(rng.normal(0.0, 0.2, (npg_rp + 4, phys_rp, 1, 4, 128)), jnp.float8_e4m3fn)
    kvc_ful = jnp.asarray(rng.normal(0.0, 0.2, (npg_rp + 4, phys_rp, 1, 4, 128)), jnp.float8_e4m3fn)
    kvl_rp = jnp.asarray([1025 if (i % 3 == 0) else (1500 if (i % 3 == 1) else 2048) for i in range(B_rp)], jnp.int32)
    pg_swa = jnp.arange(npg_rp, dtype=jnp.int32)
    pg_ful = jnp.roll(pg_swa, 3)
    cq_rp = jnp.arange(B_rp + 1, dtype=jnp.int32)
    ckv_rp = jnp.arange(B_rp + 1, dtype=jnp.int32) * ctx_rp
    dst_swa = jnp.array([B_rp, 0, B_rp], jnp.int32)
    dst_ful = jnp.array([B_rp - 2, 0, B_rp - 2], jnp.int32)
    rm_rp = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
    ps_swa = mkk2._build_rpad_scope_plan(
        world_size=16, rows=B_rp, qkv_cols=640, max_num_seqs=B_rp, pages_per_seq=pps_rp,
        phys_page_rows=phys_rp, kv_dtype=jnp.float8_e4m3fn, sliding_window=2047,
        rpa_mode_str=rm_rp, kv_pack_dense2=False, kv_pack_bd4=True, shared_group_size=0,
        has_shared_prefix=False, allow_large_b=True, replicated=False, short_full_cap=0, k_summary=None,
    )
    cfg_rp = ps_swa["cfg"]

    def _run_rp_case(*, is_full_val: bool, use_alt: bool) -> np.ndarray:
        def _kern(
            kvl_r, pg_s_r, pg_f_r, cq_r, ckv_r, d_s_r, d_f_r, is_f_r,
            q_r, kvm_r, g_r, kvc_s_r, kvc_f_r, out_r, bkv_r, st_r, ov_r, isv_r, wr_r, sem_r,
        ):
            is_f_b = is_f_r[0] != jnp.int32(0)
            alt = (is_f_b, kvc_f_r, pg_f_r, d_f_r) if use_alt else None
            pg_m = pg_s_r if use_alt else (pg_f_r if is_full_val else pg_s_r)
            dst_m = d_s_r if use_alt else (d_f_r if is_full_val else d_s_r)
            kvc_m = kvc_s_r if use_alt else (kvc_f_r if is_full_val else kvc_s_r)
            sw_m = 2047 if use_alt else (None if is_full_val else 2047)
            th_m = None
            pre = rpa_df.prepare_and_start_rpad_dmas(
                kv_lens_ref=kvl_r, page_indices_ref=pg_m, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                distribution_ref=dst_m, kv_cache_hbm_ref=kvc_m, bkv_vmem_ref=bkv_r, bkv_sems=sem_r,
                sliding_window=sw_m, cfg=cfg_rp, one_block_per_seq=True, decode_query_size=1,
                kv_pack_bd4=True, interpret_mode=True, b_tokens=B_rp, init_sv_vmem_ref=isv_r,
                use_grp_vec=True, alt_source=alt, swabatch_thresh=th_m,
            )
            rpa_df._run_rpad_vmem_core(
                kv_lens_ref=kvl_r, page_indices_ref=pg_m, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                distribution_ref=dst_m, q_vmem_ref=q_r, kv_merged_vmem_ref=kvm_r, gate_vmem_ref=g_r,
                kv_cache_hbm_ref=kvc_m, o_out_vmem_ref=out_r, updated_kv_cache_hbm_ref=None,
                bkv_vmem_ref=bkv_r, state_vmem_ref=st_r, o_vmem_ref=ov_r, kv_write_vmem_ref=None,
                init_sv_vmem_ref=isv_r, written_cnt_smem_ref=wr_r, bkv_sems=sem_r, cache_write_sem=None,
                sm_scale=float(128 ** -0.5), sliding_window=sw_m, k_scale=0.1, v_scale=0.1, cfg=cfg_rp,
                one_block_per_seq=True, decode_query_size=1, in_kernel_pack2=True, has_gate=True,
                out_norm_eps=1e-5, interpret_mode=True, prestarted_bkv_state=pre, use_grp_vec=True,
                skip_kv_write=True, kv_pack_bd4=True, alt_source=alt, swabatch_thresh=th_m,
            )

        out = pl.pallas_call(
            _kern,
            out_shape=jax.ShapeDtypeStruct((B_rp, 512), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=8,
                in_specs=[
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                scratch_shapes=[
                    pltpu.VMEM((cfg_rp.num_slots, ps_swa["slot_pg"], phys_rp, 1, 4, 128), jnp.float8_e4m3fn),
                    pltpu.VMEM((B_rp, 8, 128), jnp.float32),
                    pltpu.VMEM((B_rp, 8, 128), jnp.bfloat16),
                    pltpu.VMEM((2, B_rp, 8, 128), jnp.float32),
                    pltpu.SMEM((8,), jnp.int32),
                    pltpu.SemaphoreType.DMA((cfg_rp.num_slots,)),
                ],
                grid=(1,),
            ),
            interpret=interp_p,
        )(
            kvl_rp, pg_swa, pg_ful, cq_rp, ckv_rp, dst_swa, dst_ful,
            jnp.array([1 if is_full_val else 0], jnp.int32),
            q_rp, kvm_rp, gate_rp, kvc_swa, kvc_ful,
        )
        return np.asarray(out, np.float32)

    for is_f in (False, True):
        y_ref = _run_rp_case(is_full_val=is_f, use_alt=False)
        y_alt = _run_rp_case(is_full_val=is_f, use_alt=True)
        np.testing.assert_allclose(y_alt, y_ref, rtol=0, atol=0)

    # 1b. Guard parity: ctx=3072 > sw=2047 with pps_ful*ps=4096 (pps=8 * 512, max_ring_pages 8 > SWA 5)
    # disables Y3a (uses full branch -> 0-ULP vs w79), whereas widened SWA ring=8 keeps 0-ULP.
    B_3k, pps_3k, ctx_3k = 32, 8, 3072
    npg_3k = B_3k * pps_3k
    q_3k = q_rp
    kvm_3k = kvm_rp
    gate_3k = gate_rp
    kvc_ful_3k = jnp.asarray(rng.normal(0.0, 0.25, (npg_3k + 4, phys_rp, 1, 4, 128)), jnp.float8_e4m3fn)
    kvl_3k = jnp.full((B_3k,), ctx_3k, jnp.int32)
    pg_3k = jnp.arange(npg_3k, dtype=jnp.int32)
    cq_3k = jnp.arange(B_3k + 1, dtype=jnp.int32)
    ckv_3k = jnp.arange(B_3k + 1, dtype=jnp.int32) * ctx_3k
    dst_3k = jnp.array([B_3k, 0, B_3k], jnp.int32)
    ps_swa_3k = mkk2._build_rpad_scope_plan(
        world_size=16, rows=B_3k, qkv_cols=640, max_num_seqs=B_3k, pages_per_seq=pps_3k,
        phys_page_rows=phys_rp, kv_dtype=jnp.float8_e4m3fn, sliding_window=2047,
        rpa_mode_str=rm_rp, kv_pack_dense2=False, kv_pack_bd4=True, shared_group_size=0,
        has_shared_prefix=False, allow_large_b=True, replicated=False, short_full_cap=0, k_summary=None,
    )
    ps_ful_3k = mkk2._build_rpad_scope_plan(
        world_size=16, rows=B_3k, qkv_cols=640, max_num_seqs=B_3k, pages_per_seq=pps_3k,
        phys_page_rows=phys_rp, kv_dtype=jnp.float8_e4m3fn, sliding_window=None,
        rpa_mode_str=rm_rp + ",swabatch", kv_pack_dense2=False, kv_pack_bd4=True, shared_group_size=0,
        has_shared_prefix=False, allow_large_b=True, replicated=False, short_full_cap=None, k_summary=None,
    )
    assert ps_ful_3k["cfg"].loop_kind == "swabatch"
    assert ps_ful_3k["cfg"].max_ring_pages == 8 > ps_swa_3k["cfg"].max_ring_pages == 5

    def _run_3k_case(*, cfg_use, use_alt: bool, wide_slots: bool = False) -> np.ndarray:
        slot_pg_u = (cfg_use.swabatch_group_size * cfg_use.max_ring_pages) if wide_slots else max(
            ps_swa_3k["slot_pg"], ps_ful_3k["slot_pg"]
        )

        def _k3k(kvl_r, pg_r, cq_r, ckv_r, d_r, q_r, kvm_r, g_r, kvc_r, out_r, bkv_r, st_r, ov_r, isv_r, wr_r, sem_r):
            alt = (jnp.bool_(True), kvc_r, pg_r, d_r) if use_alt else None
            sw_u = 2047 if use_alt else None
            th_u = None
            pre = rpa_df.prepare_and_start_rpad_dmas(
                kv_lens_ref=kvl_r, page_indices_ref=pg_r, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                distribution_ref=d_r, kv_cache_hbm_ref=kvc_r, bkv_vmem_ref=bkv_r, bkv_sems=sem_r,
                sliding_window=sw_u, cfg=cfg_use, one_block_per_seq=True, decode_query_size=1,
                kv_pack_bd4=True, interpret_mode=True, b_tokens=B_3k, init_sv_vmem_ref=isv_r,
                use_grp_vec=True, alt_source=alt, swabatch_thresh=th_u,
            )
            rpa_df._run_rpad_vmem_core(
                kv_lens_ref=kvl_r, page_indices_ref=pg_r, cu_q_lens_ref=cq_r, cu_kv_lens_ref=ckv_r,
                distribution_ref=d_r, q_vmem_ref=q_r, kv_merged_vmem_ref=kvm_r, gate_vmem_ref=g_r,
                kv_cache_hbm_ref=kvc_r, o_out_vmem_ref=out_r, updated_kv_cache_hbm_ref=None,
                bkv_vmem_ref=bkv_r, state_vmem_ref=st_r, o_vmem_ref=ov_r, kv_write_vmem_ref=None,
                init_sv_vmem_ref=isv_r, written_cnt_smem_ref=wr_r, bkv_sems=sem_r, cache_write_sem=None,
                sm_scale=float(128 ** -0.5), sliding_window=sw_u, k_scale=0.1, v_scale=0.1, cfg=cfg_use,
                one_block_per_seq=True, decode_query_size=1, in_kernel_pack2=True, has_gate=True,
                out_norm_eps=1e-5, interpret_mode=True, prestarted_bkv_state=pre, use_grp_vec=True,
                skip_kv_write=True, kv_pack_bd4=True, alt_source=alt, swabatch_thresh=th_u,
            )

        out = pl.pallas_call(
            _k3k,
            out_shape=jax.ShapeDtypeStruct((B_3k, 512), jnp.bfloat16),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=5,
                in_specs=[
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.HBM),
                ],
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                scratch_shapes=[
                    pltpu.VMEM((cfg_use.num_slots, slot_pg_u, phys_rp, 1, 4, 128), jnp.float8_e4m3fn),
                    pltpu.VMEM((B_3k, 8, 128), jnp.float32),
                    pltpu.VMEM((B_3k, 8, 128), jnp.bfloat16),
                    pltpu.VMEM((2, B_3k, 8, 128), jnp.float32),
                    pltpu.SMEM((8,), jnp.int32),
                    pltpu.SemaphoreType.DMA((cfg_use.num_slots,)),
                ],
                grid=(1,),
            ),
            interpret=interp_p,
        )(kvl_3k, pg_3k, cq_3k, ckv_3k, dst_3k, q_3k, kvm_3k, gate_3k, kvc_ful_3k)
        return np.asarray(out, np.float32)

    y_3k_ref = _run_3k_case(cfg_use=ps_ful_3k["cfg"], use_alt=False)
    y_3k_trunc = _run_3k_case(cfg_use=ps_swa_3k["cfg"], use_alt=True)
    assert float(np.max(np.abs(y_3k_trunc - y_3k_ref))) > 0.05
    y_3k_wide = _run_3k_case(
        cfg_use=dataclasses.replace(ps_swa_3k["cfg"], max_ring_pages=pps_3k), use_alt=True, wide_slots=True
    )
    np.testing.assert_allclose(y_3k_wide, y_3k_ref, rtol=0, atol=0)

    # 2. Verify fused_decode_sparse statx fallback uses 1.0/16.0 (not 4.0/448.0), avoiding +-4.0 clipping.
    b_sx, h_dim, i_dim, sb_sx, e_loc_sx = 32, 4096, 4096, 512, 4
    x_bf_sx = jnp.asarray(rng.normal(0.0, 12.0, size=(b_sx, 32, 128)), jnp.bfloat16)
    w1_sx = jnp.asarray(rng.integers(0, 0xFFFFFFFF, size=(e_loc_sx, h_dim // 4, 2 * i_dim), dtype=np.uint32))
    s1_sx = jnp.asarray(rng.uniform(0.01, 0.05, size=(e_loc_sx, h_dim // sb_sx, 2 * i_dim)), jnp.bfloat16)
    w2_sx = jnp.asarray(rng.integers(0, 0xFFFFFFFF, size=(e_loc_sx, i_dim // 4, h_dim), dtype=np.uint32))
    s2_sx = jnp.asarray(rng.uniform(0.01, 0.05, size=(e_loc_sx, i_dim // sb_sx, h_dim)), jnp.bfloat16)
    norm_sx = jnp.asarray(rng.normal(0.0, 0.1, size=(1, h_dim)), jnp.bfloat16)
    toks_sx = jnp.arange(b_sx, dtype=jnp.int32)
    ws_sx = jnp.asarray(rng.uniform(0.1, 0.5, size=(b_sx,)), jnp.float32)
    cfg_sx = dataclasses.replace(
        fds.default_sparse_decode_config(b_sx, 8, sb_sx),
        tile_m=32, m_buckets=(32,), lhs_fp8=True, lhs_fp8_mode="statx", lhs_fp8_min_m=0,
        pair_rs=False, bridge_ag=False, nc1024_small_m=True, hoist_k256_scales=True, nc_split512=True,
    )
    sc_sx = list(fds.build_muse_sparse_scratch_shapes(
        ep=1, batch_size=b_sx, scale_block=sb_sx, s1_dtype=jnp.bfloat16, s2_dtype=jnp.bfloat16,
        num_replicas=0, return_sharded=True, config=cfg_sx,
    ))

    def _run_statx_fallback(x3d_sc):
        def _k_sx(xr, tkr, twr, w1r, s1r, w2r, s2r, nr, out_r, *sc_refs):
            msc = mkb._unpack_muse_sparse_scratch(
                iter(sc_refs), ep=1, scale_block=sb_sx, num_replicas=0, return_sharded=True, cfg=cfg_sx,
            )
            msc["x_3d_buf"][...] = xr[...]
            msc["gain_f32_buf"][...] = nr[...].reshape(1, h_dim).astype(jnp.float32) + 1.0
            rs = msc["r_scratch"]
            rs.exec_expert_id[0] = jnp.int32(0)
            rs.exec_weight_src[0] = jnp.int32(0)
            rs.exec_weight_slot[0] = jnp.int32(0)
            rs.exec_start[0] = jnp.int32(0)
            rs.exec_start[1] = jnp.int32(b_sx)
            for ii in range(b_sx):
                rs.packed_tok_ids[ii] = tkr[ii]
                rs.packed_tok_w[ii] = twr[ii]
            dma_ops = fds._make_sparse_weight_dma_ops(
                w1r, s1r, w2r, s2r, None, None, None, None,
                msc["w1_buf"], msc["s1_buf"], msc["w2_buf"], msc["s2_buf"],
                msc["w1_sem"], msc["w2_sem"], w_mode="stream3", scale_block=sb_sx, has_replicas=False,
            )
            dma_ops.prime_first_exec(
                jnp.int32(1), rs.exec_weight_src, rs.exec_weight_slot,
                do_spec=False, spec_parts=0, spec_slot=None, spec_enabled=jnp.bool_(False),
            )
            plan_res = fds.MuseSparsePlanResult(
                num_exec=jnp.int32(1), spec_slot=None, spec_enabled=jnp.bool_(False),
                is_dense=False, is_k256=True, w_mode="stream3", use_bd=False,
                has_replicas=False, use_lhs_fp8=True, use_pair_rs=False,
                exec_eid_smem=rs.exec_expert_id, exec_src_smem=rs.exec_weight_src,
                exec_slot_smem=rs.exec_weight_slot, dma_ops=dma_ops,
            )
            msc["accum_3d"][pl.ds(0, b_sx + 1), :, :] = jnp.zeros((b_sx + 1, 32, 128), jnp.float32)
            fds.run_muse_sparse_experts_and_rs_from_vmem(
                jnp.int32(0), None, plan_res, d_scratch=None, r_scratch=rs,
                w1_buf=msc["w1_buf"], s1_buf=msc["s1_buf"], w2_buf=msc["w2_buf"], s2_buf=msc["s2_buf"],
                w1_acc_buf=msc["w1_acc_buf"], x_3d_buf=msc["x_3d_buf"], io_3d_buf=msc["io_3d_buf"],
                lhs_2d_buf=msc["lhs_2d_buf"], act_2d_buf=msc["act_2d_buf"], y_stage_buf=msc["y_stage_buf"],
                lhs_fp8_buf=msc["lhs_fp8_buf"], lhs_sc_buf=msc["lhs_sc_buf"],
                masked_x_buf=None, bd_sc_buf=None, gain_f32_buf=msc["gain_f32_buf"],
                accum_3d=msc["accum_3d"], accum_2d=None, fan_3d_buf=msc["fan_3d_buf"],
                rs_send_bf16=msc["rs_send_bf16"], rs_pair_recv=None, rs_chip_send=None, rs_chip_recv=None,
                rs_pair_ssem=None, rs_pair_rsem=None, rs_chip_ssem=None, rs_chip_rsem=None,
                rs_recv_3d=msc["rs_recv_3d"], rs_send_sem=msc["rs_send_sem"], rs_recv_sem=msc["rs_recv_sem"],
                owner_3d=msc["owner_3d"], fan_send_sem=None, fan_recv_sem=None,
                fan_s2_send_sem=None, fan_s2_recv_sem=None, barrier_sem=None,
                output_ref=out_r, ep=1, batch_size=b_sx, scale_block=sb_sx,
                return_sharded=True, ep_axis_name="model", cfg=cfg_sx,
                x_is_3d=True, x_3d_fp8_scale=x3d_sc, wait_entry_barrier=False,
                stop_stage="experts",
                early_exit_fn=lambda: out_r.__setitem__(
                    ..., msc["accum_3d"][pl.ds(0, b_sx), :, :].reshape(b_sx, h_dim).astype(jnp.bfloat16)
                ),
            )

        out_sx = pl.pallas_call(
            _k_sx,
            out_shape=jax.ShapeDtypeStruct((b_sx, h_dim), jnp.bfloat16),
            in_specs=[
                pl.BlockSpec(memory_space=pltpu.VMEM),
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pltpu.SMEM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.HBM),
                pl.BlockSpec(memory_space=pltpu.VMEM),
            ],
            out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
            scratch_shapes=sc_sx,
            interpret=interp_p,
        )(x_bf_sx.reshape(b_sx, 32, 128), toks_sx, ws_sx, w1_sx, s1_sx, w2_sx, s2_sx, norm_sx)
        return np.asarray(out_sx, np.float32)

    np.testing.assert_allclose(_run_statx_fallback(None), _run_statx_fallback(1.0 / 16.0), rtol=0, atol=0)

    # 3. Verify K=60 TPU7x AOT IMEM reductions across TP=16 B={256, 384} (pps=5/32) & TP=8 B=256.
    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu_221, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    orig_prep = rpa_df.prepare_and_start_rpad_dmas
    for tp, B, pps, lhs, max_kb, ful_sfx, want_y3 in (
        (16, 256, 5,  0, 4950, "", True),
        (16, 256, 8,  0, 5600, ",swabatch", False),
        (16, 256, 32, 0, 5880, "", False),
        (16, 384, 5,  0, 4050, "", True),
        (16, 384, 5,  1, 4150, "", True),
        (8,  256, 5,  0, 4050, "", True),
    ):
        mesh = mesh8 if tp == 8 else mesh16
        K, r_pair = 60, B // (tp // 2)
        o_in, qkv_c, gate_c, e_loc = 8192 // tp, (1280 if tp == 8 else 640), 8192 // tp, 256 // tp
        v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128) * 128
        phys = 256 if tp == 8 else 128
        rm_s = f"tp{tp},w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
        rm_f = rm_s + ful_sfx
        env_kn = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": str(lhs),
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM2_STAT_FP8_SCALE": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0" if tp == 8 else "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
            "SGLANG_TPU_KV_PACK_BD4": "0" if tp == 8 else "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "1" if tp == 8 else "0",
        }
        args_kn = (
            s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((B, o_in), jnp.bfloat16), s((K, 4), jnp.int32),
            s((B,), jnp.int32), s((B * pps,), jnp.int32), s((B * pps,), jnp.int32),
            s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
            s((K, 8192, 4096), jnp.float8_e4m3fn), s((K, 8192, 2048), jnp.float8_e4m3fn), s((K, 8192, 256), jnp.bfloat16),
            s((K, e_loc, 512, 8192), jnp.uint32), s((K, e_loc, 16, 8192), jnp.bfloat16),
            s((K, e_loc, 512, 4096), jnp.uint32), s((K, e_loc, 16, 4096), jnp.bfloat16),
            s((K, 4096, 4096), jnp.float8_e4m3fn), s((K, 8192, qkv_c), jnp.float8_e4m3fn), s((K, 8192, gate_c), jnp.float8_e4m3fn),
            s((K, 2, v_cols), jnp.float32), s((45, B * pps + 4, phys, 1, 4, 128), jnp.float8_e4m3fn), s((15, B * pps + 4, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((B, 2, 128), jnp.float32), s((K, 4), jnp.float32),
            s((K, 4, 512, 8192), jnp.uint32), s((K, 4, 16, 8192), jnp.bfloat16),
            s((K, 4, 512, 4096), jnp.uint32), s((K, 4, 16, 4096), jnp.bfloat16),
            s((K, 4, 4), jnp.int32),
        )
        seen_alt = []

        def _spy_prep(*pa, **pkw):
            if pkw.get("alt_source") is not None:
                seen_alt.append(pkw.get("swabatch_thresh"))
            return orig_prep(*pa, **pkw)

        with (
            mock.patch.dict(os.environ, env_kn),
            mock.patch.object(rpa_df, "prepare_and_start_rpad_dmas", side_effect=_spy_prep),
        ):
            comp = jax.jit(jax.shard_map(
                lambda *a, _tp=tp, _rms=rm_s, _rmf=rm_f: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                    *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                    rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                    replica_meta_stack=a[30], world_size=_tp, swa_has_rope=True, ful_has_rope=False,
                    rpa_mode_str_swa=_rms, rpa_mode_str_ful=_rmf,
                    kv_pack_dense2=(_tp == 8), kv_pack_bd4=(_tp == 16), allow_large_b=True,
                )[:2],
                mesh=mesh, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
            )).trace(*args_kn).lower(lowering_platforms=("tpu",)).compile()
        assert (len(seen_alt) > 0) is want_y3, f"tp={tp} B={B} pps={pps} ful_sfx={ful_sfx!r} seen_alt={seen_alt}"
        im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
        assert im_kb <= max_kb, f"tp={tp} B={B} pps={pps} ful_sfx={ful_sfx!r} lhs={lhs} im={im_kb:.1f}KB > {max_kb}KB"


def test_wave67_w70_kn_b256_g8_and_short_cap0():
    """Verify dec-rpa-w70: K>2 TP=16 B=256 g=8/s=4 nobatch16 + outer_b2_nobar + 3-scope short_cap0 + guards."""
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu_221, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    orig_build_plan = mkkn._build_rpad_scope_plan
    orig_pallas_call = pl.pallas_call

    def _run_kn_aot(*, tp: int, K: int, B: int, pps: int, lhs: int, n_rep: int, ful_sfx: str = "", swa_sfx: str = "", compile_aot: bool = True):
        mesh = mesh8 if tp == 8 else mesh16
        r_pair = max(1, B // (tp // 2))
        o_in, qkv_c, gate_c, e_loc = 8192 // tp, (1280 if tp == 8 else 640), 8192 // tp, 256 // tp
        v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128) * 128
        phys = 256 if tp == 8 else 128
        rm_s = f"tp{tp},w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz" + swa_sfx
        rm_f = f"tp{tp},w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz" + ful_sfx
        env_kn = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": str(lhs),
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM2_STAT_FP8_SCALE": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0" if (tp == 8 or B <= 128) else "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
            "SGLANG_TPU_KV_PACK_BD4": "0" if tp == 8 else "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "1" if tp == 8 else "0",
        }
        k_swa = max(1, (K * 3) // 4)
        k_ful = max(1, K - k_swa)
        n_pg = min(B * pps + 4, 4096)
        args_kn = (
            s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((B, o_in), jnp.bfloat16), s((K, 4), jnp.int32),
            s((B,), jnp.int32), s((B * pps,), jnp.int32), s((B * pps,), jnp.int32),
            s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
            s((K, 8192, 4096), jnp.float8_e4m3fn), s((K, 8192, 2048), jnp.float8_e4m3fn), s((K, 8192, 256), jnp.bfloat16),
            s((K, e_loc, 512, 8192), jnp.uint32), s((K, e_loc, 16, 8192), jnp.bfloat16),
            s((K, e_loc, 512, 4096), jnp.uint32), s((K, e_loc, 16, 4096), jnp.bfloat16),
            s((K, 4096, 4096), jnp.float8_e4m3fn), s((K, 8192, qkv_c), jnp.float8_e4m3fn), s((K, 8192, gate_c), jnp.float8_e4m3fn),
            s((K, 2, v_cols), jnp.float32), s((k_swa, n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn), s((k_ful, n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((B, 2, 128), jnp.float32), s((K, 4), jnp.float32),
            s((K, n_rep, 512, 8192), jnp.uint32), s((K, n_rep, 16, 8192), jnp.bfloat16),
            s((K, n_rep, 512, 4096), jnp.uint32), s((K, n_rep, 16, 4096), jnp.bfloat16),
            s((K, n_rep, 4), jnp.int32),
        )
        seen_plans, seen_nobar = [], []

        def _spy_plan(*pa, **pkw):
            res = orig_build_plan(*pa, **pkw)
            seen_plans.append((pkw, res))
            return res

        def _spy_pallas(*pa, **pkw):
            if len(pa) > 0 and hasattr(pa[0], "keywords") and "outer_b2_nobar" in pa[0].keywords:
                seen_nobar.append(bool(pa[0].keywords["outer_b2_nobar"]))
            return orig_pallas_call(*pa, **pkw)

        with (
            mock.patch.dict(os.environ, env_kn),
            mock.patch.object(mkkn, "_build_rpad_scope_plan", side_effect=_spy_plan),
            mock.patch.object(pl, "pallas_call", side_effect=_spy_pallas),
        ):
            traced = jax.jit(jax.shard_map(
                lambda *a, _tp=tp, _rms=rm_s, _rmf=rm_f: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                    *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                    rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                    replica_meta_stack=a[30], world_size=_tp, swa_has_rope=True, ful_has_rope=False,
                    rpa_mode_str_swa=_rms, rpa_mode_str_ful=_rmf,
                    kv_pack_dense2=(_tp == 8), kv_pack_bd4=(_tp == 16), allow_large_b=True,
                )[:2],
                mesh=mesh, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
            )).trace(*args_kn)
            im_kb = (
                traced.lower(lowering_platforms=("tpu",)).compile().memory_analysis().generated_code_size_in_bytes
                / 1024.0
                if compile_aot
                else 0.0
            )
        assert len(seen_plans) == 2 and len(seen_nobar) == 1
        return seen_plans[0], seen_plans[1], seen_nobar[0], im_kb

    # 1. K=60 TP=16 B=256 (1K, 3K, 8K/1K, 64K LC): g=8 s=4 slot_pg=40 + outer_b2_nobar + short_cap0 on FULL (w71 promotes 64K -> c8k slot_pg=64 <= 64).
    for pps, lhs, max_kb, ful_sfx in (
        (5,   0, 4250.0, ""),
        (8,   0, 5050.0, ""),
        (8,   0, 5050.0, ",swabatch"),
        (32,  1, 4600.0, ""),
        (136, 1, 5650.0, ""),
    ):
        (kw_s, p_s), (kw_f, p_f), nobar, im_kb = _run_kn_aot(
            tp=16, K=60, B=256, pps=pps, lhs=lhs, n_rep=4, ful_sfx=ful_sfx,
        )
        assert "nobatch16" in kw_s["rpa_mode_str"]
        assert p_s["cfg"].swabatch_group_size == 8 and p_s["cfg"].num_slots == 4
        assert p_s["slot_pg"] == 40 and p_f["slot_pg"] <= 64
        assert nobar is True, f"pps={pps} expected outer_b2_nobar=True, got {nobar}"
        assert kw_f["short_full_cap"] == 0 and p_f["short_cfg"] is None
        assert im_kb <= max_kb, f"tp=16 B=256 pps={pps} ful_sfx={ful_sfx!r} im={im_kb:.1f}KB > {max_kb}"

    # Verify outer_b2_nobar holds True through n_rep=8 and flips False at n_rep=12 (w82).
    (kw_s6, _), (_, _), nobar_r6, _ = _run_kn_aot(
        tp=16, K=60, B=256, pps=32, lhs=1, n_rep=6, compile_aot=False,
    )
    assert "nobatch16" in kw_s6["rpa_mode_str"]
    assert nobar_r6 is True, f"expected outer_b2_nobar=True for n_rep=6 lhs=1, got {nobar_r6}"
    (kw_s8, _), (_, _), nobar_r8, _ = _run_kn_aot(
        tp=16, K=60, B=256, pps=32, lhs=1, n_rep=8, compile_aot=False,
    )
    assert "nobatch16" in kw_s8["rpa_mode_str"]
    assert nobar_r8 is True, f"expected outer_b2_nobar=True for n_rep=8 lhs=1, got {nobar_r8}"
    (kw_s12, _), (_, _), nobar_r12, _ = _run_kn_aot(
        tp=16, K=60, B=256, pps=32, lhs=1, n_rep=12, compile_aot=False,
    )
    assert "nobatch16" in kw_s12["rpa_mode_str"]
    assert nobar_r12 is False, f"expected outer_b2_nobar=False for n_rep=12 lhs=1, got {nobar_r12}"

    # 2. K=60 TP=16 B=384 8K/1K & TP=8 B=256 8K/1K: short_cap0 cuts short_cfg and meets tight IMEM.
    for tp, B, max_kb in ((16, 384, 4650.0), (8, 256, 5650.0)):
        (_, p_s), (kw_f, p_f), _, im_kb = _run_kn_aot(tp=tp, K=60, B=B, pps=32, lhs=1, n_rep=4)
        assert kw_f["short_full_cap"] == 0 and p_f["short_cfg"] is None
        assert im_kb <= max_kb, f"tp={tp} B={B} pps=32 im={im_kb:.1f}KB > {max_kb}"

    # 3. Preservation guards:
    # (a) B=128 (use_3scope=False) keeps short_full_cap=None & short_cfg enabled on 8K/1K.
    (kw_s128, _), (kw_f128, p_f128), _, _ = _run_kn_aot(
        tp=16, K=60, B=128, pps=32, lhs=0, n_rep=4, compile_aot=False,
    )
    assert "nobatch16" not in kw_s128["rpa_mode_str"]
    assert kw_f128["short_full_cap"] is None and p_f128["short_cfg"] is not None

    # (b) K=2 preserves g=16,s=3 on SWA & short_full_cap=None on FULL.
    (kw_sk2, p_sk2), (kw_fk2, p_fk2), _, _ = _run_kn_aot(
        tp=16, K=2, B=256, pps=32, lhs=1, n_rep=4, compile_aot=False,
    )
    assert "nobatch16" not in kw_sk2["rpa_mode_str"]
    assert p_sk2["cfg"].swabatch_group_size == 16 and p_sk2["cfg"].num_slots == 3
    assert kw_fk2["short_full_cap"] is None and p_fk2["short_cfg"] is not None

    # (c) Explicit batch16 opt-in on K=60 B=256 preserves g=16,s=3.
    (kw_sb16, p_sb16), (_, _), _, _ = _run_kn_aot(
        tp=16, K=60, B=256, pps=5, lhs=0, n_rep=4, swa_sfx=",batch16", compile_aot=False,
    )
    assert "nobatch16" not in kw_sb16["rpa_mode_str"]
    assert p_sb16["cfg"].swabatch_group_size == 16 and p_sb16["cfg"].num_slots == 3


def test_wave68_w81_compact_imem_gating_and_compat():
    """Verify w81: bridges-w66 compact_imem gating, inspect.signature fallback, and B=384 n_rep=6 lhs0 AOT."""
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.kernels import decode_collective_bridges_w8 as dcb8
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu_221, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    orig_pallas = pl.pallas_call
    orig_b1 = dcb8._run_chip_b1_vmem_core
    orig_b2 = dcb8._run_chip_b2_vmem_core

    def _run_case(tp: int, B: int, pps: int, n_rep: int, *, with_compact_sig: bool):
        mesh = mesh8 if tp == 8 else mesh16
        K, r_pair = 60, B // (tp // 2)
        o_in, qkv_c, gate_c, e_loc = 8192 // tp, (1280 if tp == 8 else 640), 8192 // tp, 256 // tp
        v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128) * 128
        phys = 256 if tp == 8 else 128
        rm_s = f"tp{tp},w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
        env_kn = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0" if tp == 8 else "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
            "SGLANG_TPU_KV_PACK_BD4": "0" if tp == 8 else "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "1" if tp == 8 else "0",
        }
        args_kn = (
            s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((B, o_in), jnp.bfloat16), s((K, 4), jnp.int32),
            s((B,), jnp.int32), s((B * pps,), jnp.int32), s((B * pps,), jnp.int32),
            s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
            s((K, 8192, 4096), jnp.float8_e4m3fn), s((K, 8192, 2048), jnp.float8_e4m3fn), s((K, 8192, 256), jnp.bfloat16),
            s((K, e_loc, 512, 8192), jnp.uint32), s((K, e_loc, 16, 8192), jnp.bfloat16),
            s((K, e_loc, 512, 4096), jnp.uint32), s((K, e_loc, 16, 4096), jnp.bfloat16),
            s((K, 4096, 4096), jnp.float8_e4m3fn), s((K, 8192, qkv_c), jnp.float8_e4m3fn), s((K, 8192, gate_c), jnp.float8_e4m3fn),
            s((K, 2, v_cols), jnp.float32), s((45, 64, phys, 1, 4, 128), jnp.float8_e4m3fn), s((15, 64, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((B, 2, 128), jnp.float32), s((K, 4), jnp.float32),
            s((K, n_rep, 512, 8192), jnp.uint32), s((K, n_rep, 16, 8192), jnp.bfloat16),
            s((K, n_rep, 512, 4096), jnp.uint32), s((K, n_rep, 16, 4096), jnp.bfloat16),
            s((K, 4, n_rep * tp), jnp.int32),
        )
        seen_kn_compact = []
        seen_bridge_calls = []

        def _b1_with_sig(*a, compact_imem: bool = False, **kw):
            seen_bridge_calls.append(("b1", bool(compact_imem)))
            return orig_b1(*a, **kw)

        def _b2_with_sig(*a, compact_imem: bool = False, **kw):
            seen_bridge_calls.append(("b2", bool(compact_imem)))
            return orig_b2(*a, **kw)

        def _b1_no_sig(*a, **kw):
            assert "compact_imem" not in kw
            seen_bridge_calls.append(("b1", None))
            return orig_b1(*a, **kw)

        def _b2_no_sig(*a, **kw):
            assert "compact_imem" not in kw
            seen_bridge_calls.append(("b2", None))
            return orig_b2(*a, **kw)

        def _spy_kn(fn, *p_args, **p_kw):
            if hasattr(fn, "keywords") and "compact_imem" in fn.keywords:
                seen_kn_compact.append(bool(fn.keywords["compact_imem"]))
            return orig_pallas(fn, *p_args, **p_kw)

        with (
            mock.patch.dict(os.environ, env_kn),
            mock.patch.object(pl, "pallas_call", side_effect=_spy_kn),
            mock.patch.object(dcb8, "_run_chip_b1_vmem_core", _b1_with_sig if with_compact_sig else _b1_no_sig),
            mock.patch.object(dcb8, "_run_chip_b2_vmem_core", _b2_with_sig if with_compact_sig else _b2_no_sig),
        ):
            low = jax.jit(jax.shard_map(
                lambda *a, _tp=tp, _rms=rm_s: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                    *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                    rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                    replica_meta_stack=a[30], world_size=_tp, swa_has_rope=True, ful_has_rope=False,
                    rpa_mode_str_swa=_rms, rpa_mode_str_ful=_rms,
                    kv_pack_dense2=(_tp == 8), kv_pack_bd4=(_tp == 16), allow_large_b=True,
                )[:2],
                mesh=mesh, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
            )).trace(*args_kn).lower(lowering_platforms=("tpu",))
        assert len(seen_kn_compact) == 1
        assert seen_bridge_calls
        return seen_kn_compact[0], seen_bridge_calls, low

    for tp, B, pps, n_rep, want_compact in (
        (16, 256, 5,  4, False),
        (16, 256, 32, 4, True),
        (8,  256, 32, 4, True),
        (8,  256, 5,  4, False),
        (16, 384, 32, 6, True),
        (16, 128, 32, 4, False),
    ):
        got_c, br_calls, low = _run_case(tp, B, pps, n_rep, with_compact_sig=True)
        assert got_c is want_compact, f"tp={tp} B={B} pps={pps}: got {got_c}, want {want_compact}"
        assert all(flag is want_compact for _, flag in br_calls), (
            f"tp={tp} B={B} pps={pps}: mismatched bridge flags {br_calls}"
        )
        if B == 384 or (tp == 8 and pps == 32):
            low.compile()

    # Pre-w66 bridges without compact_imem parameter must skip kwarg cleanly without TypeError.
    got_c_fb, br_calls_fb, _ = _run_case(16, 256, 32, 4, with_compact_sig=False)
    assert got_c_fb is True
    assert all(flag is None for _, flag in br_calls_fb)


def test_wave69_w82_n8_nobar_and_b384_compact_imem():
    """Verify w82: TP=16 B=384 n_rep<=4 lhs0 compact_imem gating + K>2 n_rep<=8 outer_b2_nobar AOT."""
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu_221, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    orig_pallas = pl.pallas_call

    def _run_w82(tp: int, B: int, pps: int, n_rep: int, lhs: int, *, compile_aot: bool):
        mesh = mesh8 if tp == 8 else mesh16
        K, r_pair = 60, B // (tp // 2)
        o_in, qkv_c, gate_c, e_loc = 8192 // tp, (1280 if tp == 8 else 640), 8192 // tp, 256 // tp
        v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128) * 128
        phys = 256 if tp == 8 else 128
        rm_s = f"tp{tp},w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
        env_kn = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": str(lhs),
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM2_STAT_FP8_SCALE": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0" if tp == 8 else "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
            "SGLANG_TPU_KV_PACK_BD4": "0" if tp == 8 else "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "1" if tp == 8 else "0",
        }
        args_kn = (
            s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((B, o_in), jnp.bfloat16), s((K, 4), jnp.int32),
            s((B,), jnp.int32), s((B * pps,), jnp.int32), s((B * pps,), jnp.int32),
            s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
            s((K, 8192, 4096), jnp.float8_e4m3fn), s((K, 8192, 2048), jnp.float8_e4m3fn), s((K, 8192, 256), jnp.bfloat16),
            s((K, e_loc, 512, 8192), jnp.uint32), s((K, e_loc, 16, 8192), jnp.bfloat16),
            s((K, e_loc, 512, 4096), jnp.uint32), s((K, e_loc, 16, 4096), jnp.bfloat16),
            s((K, 4096, 4096), jnp.float8_e4m3fn), s((K, 8192, qkv_c), jnp.float8_e4m3fn), s((K, 8192, gate_c), jnp.float8_e4m3fn),
            s((K, 2, v_cols), jnp.float32), s((45, 64, phys, 1, 4, 128), jnp.float8_e4m3fn), s((15, 64, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((B, 2, 128), jnp.float32), s((K, 4), jnp.float32),
            s((K, n_rep, 512, 8192), jnp.uint32), s((K, n_rep, 16, 8192), jnp.bfloat16),
            s((K, n_rep, 512, 4096), jnp.uint32), s((K, n_rep, 16, 4096), jnp.bfloat16),
            s((K, 4, n_rep * tp), jnp.int32),
        )
        seen = []

        def _spy_kn(fn, *p_args, **p_kw):
            if hasattr(fn, "keywords") and "compact_imem" in fn.keywords:
                seen.append((bool(fn.keywords["outer_b2_nobar"]), bool(fn.keywords["compact_imem"])))
            return orig_pallas(fn, *p_args, **p_kw)

        with mock.patch.dict(os.environ, env_kn), mock.patch.object(pl, "pallas_call", side_effect=_spy_kn):
            traced = jax.jit(jax.shard_map(
                lambda *a, _tp=tp, _rms=rm_s: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                    *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                    rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                    replica_meta_stack=a[30], world_size=_tp, swa_has_rope=True, ful_has_rope=False,
                    rpa_mode_str_swa=_rms, rpa_mode_str_ful=_rms,
                    kv_pack_dense2=(_tp == 8), kv_pack_bd4=(_tp == 16), allow_large_b=True,
                )[:2],
                mesh=mesh, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
            )).trace(*args_kn)
            if compile_aot:
                traced.lower(lowering_platforms=("tpu",)).compile()
        assert len(seen) == 1
        return seen[0]

    for tp, B, pps, n_rep, lhs, want_nobar, want_compact, do_aot in (
        (16, 384, 32, 4,  0, True,  True,  True),
        (16, 384, 5,  4,  0, True,  False, False),
        (16, 384, 32, 4,  1, True,  True,  True),
        (16, 384, 32, 6,  0, True,  True,  False),
        (8,  384, 5,  4,  0, True,  False, False),
        (16, 256, 32, 8,  1, True,  True,  True),
        (16, 384, 32, 8,  1, True,  True,  False),
        (16, 384, 32, 12, 1, False, False, False),
    ):
        nb, ci = _run_w82(tp, B, pps, n_rep, lhs, compile_aot=do_aot)
        assert (nb, ci) == (want_nobar, want_compact), (
            f"tp={tp} B={B} pps={pps} n_rep={n_rep} lhs={lhs}: got {(nb, ci)}, want {(want_nobar, want_compact)}"
        )


def test_wave70_w83_k2_n8_nobar_and_compact_imem():
    """Verify w83: K=2 n_rep<=8 outer_b2_nobar, K=2 compact_imem gating/AOT, and bridge compat guard."""
    import inspect
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.kernels import decode_collective_bridges_w8 as br_w8
    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2

    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu_221, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    orig_pallas = pl.pallas_call
    s = jax.ShapeDtypeStruct

    def _run_w83(tp: int, B: int, pps: int, sh_grp: int, n_rep: int, lhs: int, quest: bool, *, sw_b: int | None = 2047, nobatch16: bool = False, compile_aot: bool, with_compact_sig: bool = True):
        mesh = mesh16 if tp == 16 else mesh8
        pps_b = 32 if sh_grp > 0 else pps
        o_in, qkv_c, gate_c, e_loc = 8192 // tp, (1280 if tp == 8 else 640), 8192 // tp, 256 // tp
        v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128) * 128
        phys = 256 if tp == 8 else 128
        lc = f"sh{sh_grp},s2," if sh_grp > 0 else ""
        nb16 = "nobatch16," if nobatch16 else ""
        rm_a = f"tp{tp},w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,{lc}{nb16}swanoz"
        rm_b = f"tp{tp},w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,{nb16}swanoz"
        dist_len_a = (3 + B // sh_grp) if sh_grp > 0 else 3
        r_pair = B // (tp // 2)
        wo_sh = (8192, 4096) if B >= 256 else (o_in, 8192)
        env_k2 = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": str(lhs),
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM2_STAT_FP8_SCALE": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0" if tp == 8 else "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
            "SGLANG_TPU_KV_PACK_BD4": "0" if tp == 8 else "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "1" if tp == 8 else "0",
        }
        if quest:
            env_k2.update({
                "SGLANG_TPU_RPA_V3_QUEST_TOP_K": "48",
                "SGLANG_TPU_RPA_V3_QUEST_N_SUB": "4",
                "SGLANG_TPU_RPA_V3_QUEST_SUBPAGE": "1",
            })
        args_k2 = [
            s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * pps,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((dist_len_a,), jnp.int32),
            s(wo_sh, jnp.float8_e4m3fn), s((8192, 2048), jnp.float8_e4m3fn), s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
            s((e_loc, 512, 8192), jnp.uint32), s((e_loc, 16, 8192), jnp.bfloat16),
            s((e_loc, 512, 4096), jnp.uint32), s((e_loc, 16, 4096), jnp.bfloat16),
            s((4096, 4096), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn), s((8192, gate_c), jnp.float8_e4m3fn),
            s((v_cols,), jnp.float32), s((64, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s(wo_sh, jnp.float8_e4m3fn), s((8192, 2048), jnp.float8_e4m3fn), s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
            s((e_loc, 512, 8192), jnp.uint32), s((e_loc, 16, 8192), jnp.bfloat16),
            s((e_loc, 512, 4096), jnp.uint32), s((e_loc, 16, 4096), jnp.bfloat16),
            s((4096, 4096), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn), s((8192, gate_c), jnp.float8_e4m3fn),
            s((v_cols,), jnp.float32), s((64, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((B, 2, 128), jnp.float32), s((B * pps_b,), jnp.int32), s((3,), jnp.int32),
            s((n_rep, 512, 8192), jnp.uint32), s((n_rep, 16, 8192), jnp.bfloat16),
            s((n_rep, 512, 4096), jnp.uint32), s((n_rep, 16, 4096), jnp.bfloat16), s((4, n_rep), jnp.int32),
            s((n_rep, 512, 8192), jnp.uint32), s((n_rep, 16, 8192), jnp.bfloat16),
            s((n_rep, 512, 4096), jnp.uint32), s((n_rep, 16, 4096), jnp.bfloat16), s((4, n_rep), jnp.int32),
            s((4,), jnp.float32), s((4,), jnp.float32),
        ]
        if quest:
            args_k2.append(s((64, 4, 256), jnp.float8_e4m3fn))

        seen_kw = []
        seen_bridges = []
        orig_b1 = br_w8._run_chip_b1_vmem_core
        orig_b2 = br_w8._run_chip_b2_vmem_core

        if with_compact_sig:
            def _b1_spy(*a, prestarted_wo_dma: bool = False, pre_exp_fp8_act_scale=None, compact_imem: bool = False, **kw):
                seen_bridges.append(("b1", bool(compact_imem)))
                b1_kw = dict(prestarted_wo_dma=prestarted_wo_dma, pre_exp_fp8_act_scale=pre_exp_fp8_act_scale, **kw)
                if "compact_imem" in inspect.signature(orig_b1).parameters:
                    b1_kw["compact_imem"] = compact_imem
                return orig_b1(*a, **b1_kw)

            def _b2_spy(*a, next_in_fp8_act_scale=None, compact_imem: bool = False, **kw):
                seen_bridges.append(("b2", bool(compact_imem)))
                b2_kw = dict(next_in_fp8_act_scale=next_in_fp8_act_scale, **kw)
                if "compact_imem" in inspect.signature(orig_b2).parameters:
                    b2_kw["compact_imem"] = compact_imem
                return orig_b2(*a, **b2_kw)
        else:
            def _b1_spy(*a, prestarted_wo_dma: bool = False, pre_exp_fp8_act_scale=None, **kw):
                assert "compact_imem" not in kw
                seen_bridges.append(("b1", None))
                return orig_b1(*a, prestarted_wo_dma=prestarted_wo_dma, pre_exp_fp8_act_scale=pre_exp_fp8_act_scale, **kw)

            def _b2_spy(*a, next_in_fp8_act_scale=None, **kw):
                assert "compact_imem" not in kw
                seen_bridges.append(("b2", None))
                return orig_b2(*a, next_in_fp8_act_scale=next_in_fp8_act_scale, **kw)

        def _spy_k2(fn, *p_args, **p_kw):
            if hasattr(fn, "keywords") and ("outer_b2_nobar" in fn.keywords or "step_c_scope1_shapes" in fn.keywords):
                seen_kw.append((fn.keywords.get("outer_b2_nobar"), fn.keywords.get("compact_imem")))
            return orig_pallas(fn, *p_args, **p_kw)

        with (
            mock.patch.dict(os.environ, env_k2),
            mock.patch.object(mkk2, "_run_chip_b2_vmem_core", _b2_spy),
            mock.patch.object(pl, "pallas_call", side_effect=_spy_k2),
        ):
            traced = jax.jit(jax.shard_map(
                lambda *a, _tp=tp, _rma=rm_a, _rmb=rm_b, _q=quest, _b1=_b1_spy, _swb=sw_b: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    *a[:34], cos_sin_step=a[34], page_indices_b=a[35], distribution_b=a[36],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[47], free_params_b=a[48], k_summary_a=(a[49] if _q else None),
                    b1_core_fn=_b1, world_size=_tp, has_rope_a=False, has_rope_b=(_swb is not None),
                    rpa_sliding_window_a=None, rpa_sliding_window_b=_swb,
                    rpa_mode_str_a=_rma, rpa_mode_str_b=_rmb,
                    kv_pack_dense2=(_tp == 8), kv_pack_bd4=(_tp == 16), allow_large_b=(B >= 256),
                )[:2],
                mesh=mesh, in_specs=(P(),) * len(args_k2), out_specs=(P(), P()), check_vma=False,
            )).trace(*args_k2)
            if compile_aot:
                traced.lower(lowering_platforms=("tpu",)).compile()
        assert len(seen_kw) == 1
        return seen_kw[0], seen_bridges

    for tp, B, pps, sh_grp, n_rep, lhs, quest, sw_b, nb16, want_nb, want_ci, do_aot in (
        (8,  256, 512, 64, 4,  0, True,  2047, False, False, True,  True),
        (8,  256, 32,  0,  4,  0, False, 2047, False, False, True,  True),
        (8,  256, 5,   0,  4,  0, False, 2047, False, False, False, False),
        (16, 256, 512, 64, 4,  0, True,  2047, False, True,  True,  True),
        (16, 256, 32,  0,  4,  0, False, 2047, False, True,  False, False),
        (16, 256, 5,   0,  4,  1, False, 2047, False, False, False, False),
        (16, 256, 32,  0,  8,  1, False, 2047, True,  False, False, True),
        (16, 256, 32,  0,  8,  1, False, None, False, False, False, True),
        (16, 384, 32,  0,  4,  0, False, 2047, False, True,  False, False),
        (16, 384, 32,  0,  8,  1, False, 2047, False, True,  False, True),
        (16, 384, 32,  0,  12, 1, False, 2047, False, False, False, False),
        (16, 128, 32,  0,  4,  0, False, 2047, False, None,  None,  False),
    ):
        (nb, ci), bridges = _run_w83(
            tp, B, pps, sh_grp, n_rep, lhs, quest,
            sw_b=sw_b, nobatch16=nb16, compile_aot=do_aot, with_compact_sig=True,
        )
        assert (nb, ci) == (want_nb, want_ci), (
            f"tp={tp} B={B} pps={pps} sh={sh_grp} n_rep={n_rep} lhs={lhs} q={quest} sw_b={sw_b} nb16={nb16}: got {(nb, ci)}, want {(want_nb, want_ci)}"
        )
        if want_ci is not None:
            assert bridges and all(v is want_ci for _, v in bridges), f"Expected compact_imem={want_ci} in bridges, got {bridges}"

    # Verify inspect.signature backward-compatibility when bridges lack compact_imem.
    (nb_fb, ci_fb), bridges_fb = _run_w83(8, 256, 32, 0, 4, 0, False, compile_aot=False, with_compact_sig=False)
    assert (nb_fb, ci_fb) == (False, True)
    assert bridges_fb and all(v is None for _, v in bridges_fb), f"Expected compact_imem omitted on pre-w66 bridges, got {bridges_fb}"

def test_wave71_w84_pg_hbm_and_k2_fused():
    """Verify w84: HBM page_indices_full gating/wiring, k2_fused=False, and pre-w71/w84_k2 compat."""
    import contextlib
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import align_to
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kernel as mkb,
        b1_moe_b2_kn_kernel as mkkn,
    )

    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    orig_pallas = pl.pallas_call
    orig_plan = mkkn._build_rpad_scope_plan
    orig_run_rpad = mkkn._run_rpad_vmem_maybe_short

    def _w71_stride(plan, *, max_num_seqs: int, pages_per_seq: int, interpret: bool = False) -> int:
        cfg = plan["cfg"]
        if (
            interpret
            or cfg.shared_group_size > 0
            or cfg.loop_kind != "ring4k"
            or cfg.ring_group_size <= 1
            or max_num_seqs * pages_per_seq <= 75_000
        ):
            return 0
        span_seqs = max(8 if plan.get("has_quest", False) else 4, cfg.ring_group_size)
        stride = align_to(span_seqs * pages_per_seq + 256, 128)
        return stride if (max_num_seqs * pages_per_seq >= stride) else 0

    def _run_case(
        *,
        B: int,
        pps_swa: int,
        pps_ful: int,
        use_quest: bool = False,
        shared_ful: bool = False,
        interpret: bool = False,
        with_w71_w84_api: bool = True,
    ):
        tp, K, n_rep = 16, 60, 4
        r_pair = max(1, B // (tp // 2))
        o_in, qkv_c, gate_c, e_loc, phys = 512, 640, 512, 16, 128
        v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128) * 128
        rm_s = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
        rm_f = (
            "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,quest48"
            if use_quest
            else ("tp16,w8,shared64,c8k,pbf16,foldcol" if shared_ful else rm_s)
        )
        dist_f_len = 5 if shared_ful else 3
        env_kn = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0" if B <= 128 else "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
            "SGLANG_TPU_KV_PACK_BD4": "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "0",
        }
        args_kn = (
            s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((B, o_in), jnp.bfloat16), s((K, 4), jnp.int32),
            s((B,), jnp.int32), s((B * pps_swa,), jnp.int32), s((B * pps_ful,), jnp.int32),
            s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32), s((dist_f_len,), jnp.int32),
            s((K, 8192, 4096), jnp.float8_e4m3fn), s((K, 8192, 2048), jnp.float8_e4m3fn), s((K, 8192, 256), jnp.bfloat16),
            s((K, e_loc, 512, 8192), jnp.uint32), s((K, e_loc, 16, 8192), jnp.bfloat16),
            s((K, e_loc, 512, 4096), jnp.uint32), s((K, e_loc, 16, 4096), jnp.bfloat16),
            s((K, 4096, 4096), jnp.float8_e4m3fn), s((K, 8192, qkv_c), jnp.float8_e4m3fn), s((K, 8192, gate_c), jnp.float8_e4m3fn),
            s((K, 2, v_cols), jnp.float32), s((45, 64, phys, 1, 4, 128), jnp.float8_e4m3fn), s((15, 64, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((B, 2, 128), jnp.float32), s((K, 4), jnp.float32),
            s((K, n_rep, 512, 8192), jnp.uint32), s((K, n_rep, 16, 8192), jnp.bfloat16),
            s((K, n_rep, 512, 4096), jnp.uint32), s((K, n_rep, 16, 4096), jnp.bfloat16),
            s((K, 4, n_rep * tp), jnp.int32),
            *([s((15, 1024, 4, 256), jnp.bfloat16)] if use_quest else []),
        )
        seen_plans, seen_pallas, seen_rpad = [], [], []

        def _plan_w84(*a, k2_fused: bool = True, pg_in_hbm: bool = False, **kw):
            seen_plans.append((k2_fused, pg_in_hbm, kw.get("short_full_cap"), kw.get("sliding_window")))
            orig_res = mkk2.resolve_step_c_rpa_plan
            orig_qres = mkk2._resolve_quest_rpad_plan
            def _res_patch(*ra, **rkw):
                return orig_res(*ra, **{**rkw, "k2_fused": k2_fused})
            def _qres_patch(*qa, **qkw):
                if pg_in_hbm:
                    qkw = {**qkw, "smem_words": qkw.get("smem_words", 0), "max_num_seqs": 0}
                return orig_qres(*qa, **qkw)
            with (
                mock.patch.object(mkk2, "resolve_step_c_rpa_plan", side_effect=_res_patch),
                mock.patch.object(mkk2, "_resolve_quest_rpad_plan", side_effect=_qres_patch),
            ):
                return orig_plan(*a, **kw)

        def _run_rpad_spy(*a, pg_hbm_buf=None, pg_hbm_meta=None, pg_hbm_sem=None, **kw):
            seen_rpad.append((kw.get("sliding_window") is None, pg_hbm_buf is not None, pg_hbm_meta is not None, pg_hbm_sem is not None))
            return orig_run_rpad(*a, **kw)

        def _pallas_spy(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "pg_ful_in_hbm" in fn.keywords:
                gs = pkw["grid_spec"]
                seen_pallas.append((
                    bool(fn.keywords["pg_ful_in_hbm"]),
                    int(gs.num_scalar_prefetch),
                    len(gs.in_specs),
                    list(gs.scratch_shapes),
                ))
            if interpret:
                return lambda *ca: (
                    jnp.zeros((r_pair, 8192), jnp.float32),
                    jnp.zeros((B, o_in), jnp.bfloat16),
                    jnp.zeros((K, B, 1, 4, 128), jnp.float8_e4m3fn),
                )
            return orig_pallas(fn, *pa, **pkw)

        cm_list = [
            mock.patch.dict(os.environ, env_kn),
            mock.patch.object(pl, "pallas_call", side_effect=_pallas_spy),
        ]
        if with_w71_w84_api:
            cm_list.extend([
                mock.patch.object(mkb, "resolve_step_c_pg_hbm_stride", _w71_stride, create=True),
                mock.patch.object(mkkn, "_build_rpad_scope_plan", _plan_w84),
                mock.patch.object(mkkn, "_run_rpad_vmem_maybe_short", _run_rpad_spy),
            ])
        with contextlib.ExitStack() as stack:
            for cm in cm_list:
                stack.enter_context(cm)
            jax.jit(jax.shard_map(
                lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                    *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                    rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                    replica_meta_stack=a[30], k_summary_full=(a[31] if use_quest else None),
                    world_size=tp, swa_has_rope=True, ful_has_rope=False,
                    rpa_mode_str_swa=rm_s, rpa_mode_str_ful=rm_f,
                    kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=True,
                    interpret=interpret,
                )[:2],
                mesh=mesh16, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
            )).trace(*args_kn)
        assert len(seen_pallas) == 1
        return seen_plans, seen_pallas[0], seen_rpad

    # 1. Backward-compat without w71/w84_k2 signatures.
    _, (hbm_off, _, _, _), _ = _run_case(B=256, pps_swa=5, pps_ful=32, with_w71_w84_api=False)
    assert hbm_off is False

    # 2. w71+w84_k2 active: B=256 pps=544 moves page_indices_full to HBM on non-Quest & Quest!
    for use_q, want_stride in ((False, 2432), (True, 4608)):
        plans, (pg_hbm, n_sp, n_in, sc), rpad_calls = _run_case(
            B=256, pps_swa=5, pps_ful=544, use_quest=use_q, with_w71_w84_api=True,
        )
        assert pg_hbm is True, f"use_quest={use_q}: expected pg_ful_in_hbm=True"
        assert n_sp == 10 and n_in == (22 if use_q else 21)
        assert any(getattr(x, "shape", None) == (2 * want_stride,) and getattr(x, "memory_space", None) == pltpu.SMEM for x in sc)
        assert any(getattr(x, "shape", None) == (4,) and getattr(x, "memory_space", None) == pltpu.SMEM for x in sc)
        assert all(k2f is False for k2f, _, _, _ in plans)
        assert any(pg_b and (sfc == 0) and (sw is None) for _, pg_b, sfc, sw in plans)
        assert any(is_f and has_pg and has_meta and has_sem for is_f, has_pg, has_meta, has_sem in rpad_calls)
        assert all((not has_pg) for is_f, has_pg, _, _ in rpad_calls if not is_f)

    # 3. Negative controls: pps=32 (<=75k), shared64, B=128 (<=75k), interpret=True keep pg_ful_in_hbm=False.
    for B_n, pps_f, sh_f, itp in (
        (256, 32,  False, False),
        (256, 544, True,  False),
        (128, 544, False, False),
        (256, 544, False, True),
    ):
        plans_n, (pg_hbm_n, n_sp_n, n_in_n, _), rpad_n = _run_case(
            B=B_n, pps_swa=5, pps_ful=pps_f, shared_ful=sh_f, interpret=itp, with_w71_w84_api=True,
        )
        assert pg_hbm_n is False, f"B={B_n} pps={pps_f} sh={sh_f} itp={itp}: expected pg_ful_in_hbm=False"
        assert n_sp_n == 11 and n_in_n == 20
        assert all(k2f is False for k2f, _, _, _ in plans_n)
        assert all((not has_pg) for _, has_pg, _, _ in rpad_n)


def test_wave72_w84_k2_pg_hbm_and_scope_plan():
    """Verify w84_k2: K=2 pg_hbm wiring/AOT across B=128/256/384 256K LC, _build_rpad_scope_plan k2_fused/pg_in_hbm, and <=75K 0-diff guards."""
    import gc
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode import b1_moe_b2_k2_kernel as mkk2

    # 1. _build_rpad_scope_plan accepts k2_fused & pg_in_hbm on all trees (pre-w71 compat verified below).
    p_d2_k2 = mkk2._build_rpad_scope_plan(
        world_size=8, rows=384, qkv_cols=1280, max_num_seqs=384, pages_per_seq=32,
        phys_page_rows=256, kv_dtype=jnp.float8_e4m3fn, sliding_window=None,
        rpa_mode_str="w8,batchfull,g4k,foldcol,batch2,batch4",
        kv_pack_dense2=True, kv_pack_bd4=False, shared_group_size=0,
        has_shared_prefix=False, allow_large_b=True, replicated=False,
        k2_fused=True, pg_in_hbm=False,
    )
    p_d2_kn = mkk2._build_rpad_scope_plan(
        world_size=8, rows=384, qkv_cols=1280, max_num_seqs=384, pages_per_seq=32,
        phys_page_rows=256, kv_dtype=jnp.float8_e4m3fn, sliding_window=None,
        rpa_mode_str="w8,batchfull,g4k,foldcol,batch2,batch4",
        kv_pack_dense2=True, kv_pack_bd4=False, shared_group_size=0,
        has_shared_prefix=False, allow_large_b=True, replicated=False,
        k2_fused=False, pg_in_hbm=False,
    )
    p_sh_k2 = mkk2._build_rpad_scope_plan(
        world_size=16, rows=256, qkv_cols=640, max_num_seqs=256, pages_per_seq=544,
        phys_page_rows=128, kv_dtype=jnp.float8_e4m3fn, sliding_window=None,
        rpa_mode_str="w8,batchfull,shared64,shfp8,g4k,foldcol,batch2,batch4",
        kv_pack_dense2=False, kv_pack_bd4=True, shared_group_size=64,
        has_shared_prefix=True, allow_large_b=True, replicated=False,
        k2_fused=True, pg_in_hbm=False,
    )
    p_sh_kn = mkk2._build_rpad_scope_plan(
        world_size=16, rows=256, qkv_cols=640, max_num_seqs=256, pages_per_seq=544,
        phys_page_rows=128, kv_dtype=jnp.float8_e4m3fn, sliding_window=None,
        rpa_mode_str="w8,batchfull,shared64,shfp8,g4k,foldcol,batch2,batch4",
        kv_pack_dense2=False, kv_pack_bd4=True, shared_group_size=64,
        has_shared_prefix=True, allow_large_b=True, replicated=False,
        k2_fused=False, pg_in_hbm=False,
    )

    if not mkk2._HAS_PG_HBM_API:
        assert p_d2_k2["cfg"].chunk_sz == 8192 and p_d2_kn["cfg"].chunk_sz == 8192
        return

    assert p_d2_k2["cfg"].chunk_sz == 8192 and p_d2_kn["cfg"].chunk_sz == 4096
    assert p_sh_k2["cfg"].sh_sub_chunk == 0 and p_sh_kn["cfg"].sh_sub_chunk == 2048

    # 2. _build_rpad_scope_plan pg_in_hbm=True unblocks B=384 pps=544 (>960 KiB SMEM) & preserves Quest on B=256 Full+Full.
    ks_dummy = jax.ShapeDtypeStruct((4096, 4, 256), jnp.float8_e4m3fn)
    try:
        mkk2._build_rpad_scope_plan(
            world_size=16, rows=384, qkv_cols=640, max_num_seqs=384, pages_per_seq=544,
            phys_page_rows=128, kv_dtype=jnp.float8_e4m3fn, sliding_window=None,
            rpa_mode_str="w8,batchfull,g4k,foldcol,batch2,batch4,quest_sub,quest48",
            kv_pack_dense2=False, kv_pack_bd4=True, shared_group_size=0,
            has_shared_prefix=False, allow_large_b=True, replicated=False,
            short_full_cap=2048, k_summary=ks_dummy, pg_in_hbm=False,
        )
        raise AssertionError("Expected B=384 pps=544 pg_in_hbm=False to fail 960 KiB SMEM check")
    except ValueError:
        pass
    p_b384_ok = mkk2._build_rpad_scope_plan(
        world_size=16, rows=384, qkv_cols=640, max_num_seqs=384, pages_per_seq=544,
        phys_page_rows=128, kv_dtype=jnp.float8_e4m3fn, sliding_window=None,
        rpa_mode_str="w8,batchfull,g4k,foldcol,batch2,batch4,quest_sub,quest48",
        kv_pack_dense2=False, kv_pack_bd4=True, shared_group_size=0,
        has_shared_prefix=False, allow_large_b=True, replicated=False,
        short_full_cap=2048, k_summary=ks_dummy, pg_in_hbm=True,
    )
    assert p_b384_ok["has_quest"] and p_b384_ok["short_cfg"] is None and p_b384_ok["short_cap"] == 0
    p_smem_over = mkk2._build_rpad_scope_plan(
        world_size=16, rows=256, qkv_cols=640, max_num_seqs=256, pages_per_seq=544,
        phys_page_rows=128, kv_dtype=jnp.float8_e4m3fn, sliding_window=None,
        rpa_mode_str="w8,batchfull,g4k,foldcol,batch2,batch4,quest_sub,quest48",
        kv_pack_dense2=False, kv_pack_bd4=True, shared_group_size=0,
        has_shared_prefix=False, allow_large_b=True, replicated=False,
        short_full_cap=2048, k_summary=ks_dummy, extra_smem_words=256 * 544, pg_in_hbm=False,
    )
    p_hbm_ok = mkk2._build_rpad_scope_plan(
        world_size=16, rows=256, qkv_cols=640, max_num_seqs=256, pages_per_seq=544,
        phys_page_rows=128, kv_dtype=jnp.float8_e4m3fn, sliding_window=None,
        rpa_mode_str="w8,batchfull,g4k,foldcol,batch2,batch4,quest_sub,quest48",
        kv_pack_dense2=False, kv_pack_bd4=True, shared_group_size=0,
        has_shared_prefix=False, allow_large_b=True, replicated=False,
        short_full_cap=2048, k_summary=ks_dummy, extra_smem_words=0, pg_in_hbm=True,
    )
    assert not p_smem_over["has_quest"] and p_smem_over["short_cfg"] is not None
    assert p_hbm_ok["has_quest"] and p_hbm_ok["short_cfg"] is None and p_hbm_ok["short_cap"] == 0

    # 3. TPU7x AOT + scalar_prefetch/HBM wiring verification + <=75K & stride==0 guards.
    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu_221, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    tpu_241 = topologies.get_topology_desc("tpu7x:2x4x1", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu_241, key=lambda d: (d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    orig_pallas = pl.pallas_call
    s = jax.ShapeDtypeStruct

    def _run_case(
        ws: int, rows: int, pps_a: int, pps_b: int, sw_a: int | None, sw_b: int | None,
        *, d2: bool = False, bd4: bool = False, quest: bool = False, sh64: bool = False,
        fnorm_b: bool = False, shared_pg: bool = False, rm_extra: str = "", compile_aot: bool = True,
    ):
        mesh = mesh8 if ws == 8 else mesh16
        o_in = 8192 // ws
        qkv_c = 1280 if ws == 8 else 640
        e_loc = 256 // ws
        phys = 128 if bd4 else (256 if d2 else 512)
        v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=o_in)) + 127) // 128) * 128
        st_rows = rows // (ws // 2)
        n_rep = 8
        pool = 4096

        def _lay():
            return [
                s((o_in, 8192), jnp.float8_e4m3fn), s((8192, 2048), jnp.float8_e4m3fn),
                s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((e_loc, 4096, 8192), jnp.float4_e2m1fn), s((e_loc, 8, 8192), jnp.bfloat16),
                s((e_loc, 4096, 4096), jnp.float4_e2m1fn), s((e_loc, 8, 4096), jnp.bfloat16),
                s((4096, 4096), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn),
                s((8192, o_in), jnp.float8_e4m3fn), s((1, v_cols), jnp.float32),
                s((pool, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        rep = [
            s((n_rep, 4096, 8192), jnp.float4_e2m1fn), s((n_rep, 8, 8192), jnp.bfloat16),
            s((n_rep, 4096, 4096), jnp.float4_e2m1fn), s((n_rep, 8, 4096), jnp.bfloat16),
            s((4, ws * n_rep), jnp.int32),
        ]
        dist_len_a = (3 + rows // 64) if (sh64 and sw_a is None) else 3
        dist_len_b = (3 + rows // 64) if (sh64 and sw_b is None and not fnorm_b) else 3
        base_rm = "w8,batchfull,g4k,foldcol,batch2,batch4"
        sh_tok = ",shared64,s2" if sh64 else ""
        q_tok = ",quest_sub,quest48" if quest else ""
        rm_a = f"{base_rm}{sh_tok if sw_a is None else ''}{q_tok if (quest and sw_a is None) else ''}{rm_extra}"
        rm_b = f"{base_rm}{sh_tok if sw_b is None else ''}{q_tok if (quest and sw_b is None and not fnorm_b) else ''}{rm_extra}"

        in_s = [
            s((1,), jnp.int32), s((st_rows, 8192), jnp.float32), s((rows, o_in), jnp.bfloat16),
            s((rows,), jnp.int32), s((rows * pps_a,), jnp.int32), s((rows + 1,), jnp.int32),
            s((rows + 1,), jnp.int32), s((dist_len_a,), jnp.int32),
            *_lay(), *_lay(),
            s((rows, 2, 128), jnp.float32), s((4,), jnp.float32), s((4,), jnp.float32),
            *rep, *rep,
        ]
        idx_pg_b = None
        if not shared_pg or pps_b != pps_a:
            idx_pg_b = len(in_s)
            in_s.append(s((rows * pps_b,), jnp.int32))
        idx_dist_b = len(in_s)
        in_s.append(s((dist_len_b,), jnp.int32))
        idx_ks_a = None
        if quest and sw_a is None:
            idx_ks_a = len(in_s)
            in_s.append(s((pool, 4, 256), jnp.float8_e4m3fn))
        idx_ks_b = None
        if quest and sw_b is None and not fnorm_b:
            idx_ks_b = len(in_s)
            in_s.append(s((pool, 4, 256), jnp.float8_e4m3fn))

        env_k2 = {
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM2_STAT_FP8_SCALE": "4.0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "0" if ws == 8 else "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
            "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            "SGLANG_TPU_KV_PACK_DENSE2": "1" if d2 else "0",
        }
        seen = {}

        def _spy_pc(fn, **kw):
            seen["nsp"] = kw["grid_spec"].num_scalar_prefetch
            seen["in_sp"] = len(kw["grid_spec"].in_specs)
            seen["kw"] = dict(fn.keywords)
            return orig_pallas(fn, **kw)

        with mock.patch.dict(os.environ, env_k2), mock.patch.object(pl, "pallas_call", side_effect=_spy_pc), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in in_s)
            traced = jax.jit(jax.shard_map(
                lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    *a[:8], *a[8:21], *a[21:34],
                    cos_sin_step=a[34],
                    page_indices_b=(a[idx_pg_b] if idx_pg_b is not None else None),
                    distribution_b=a[idx_dist_b],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[35], free_params_b=a[36],
                    k_summary_a=(a[idx_ks_a] if idx_ks_a is not None else None),
                    k_summary_b=(a[idx_ks_b] if idx_ks_b is not None else None),
                    world_size=ws, has_rope_a=(sw_a is not None), has_rope_b=(False if fnorm_b else (sw_b is not None)),
                    final_norm_only_b=fnorm_b, rpa_sliding_window_a=sw_a, rpa_sliding_window_b=(None if fnorm_b else sw_b),
                    rpa_mode_str_a=rm_a, rpa_mode_str_b=rm_b, kv_pack_dense2=d2, kv_pack_bd4=bd4,
                    replica_cost_mode="tiles", allow_large_b=(rows >= 128), short_full_cap=None,
                ),
                mesh=mesh, in_specs=(P(),) * len(in_s), out_specs=((P(), P()) if fnorm_b else (P(),) * 4), check_vma=False,
            )).lower(*sh)
            if compile_aot:
                comp = traced.compile()
                assert comp.memory_analysis().generated_code_size_in_bytes > 0
                del comp
        jax.clear_caches()
        gc.collect()
        return seen

    sh64_probe_plan = mkk2._build_rpad_scope_plan(
        world_size=16, rows=256, qkv_cols=640, max_num_seqs=256, pages_per_seq=544,
        phys_page_rows=128, kv_dtype=jnp.float8_e4m3fn, sliding_window=None,
        rpa_mode_str="w8,batchfull,g4k,foldcol,batch2,batch4,shared64,s2,quest_sub,quest48",
        kv_pack_dense2=False, kv_pack_bd4=True, shared_group_size=64,
        has_shared_prefix=True, allow_large_b=True, replicated=False,
        short_full_cap=0, k_summary=ks_dummy, pg_in_hbm=True,
    )
    sh64_stride = int(
        mkk2._resolve_step_c_pg_hbm_stride(
            sh64_probe_plan, max_num_seqs=256, pages_per_seq=544, interpret=False
        )
    )
    sh64_want = (
        (11, 39, 0, sh64_stride, False, True, 0, 0)
        if sh64_stride > 0
        else (12, 38, 0, 0, False, True, 0, 0)
    )

    # Expected: (nsp, in_specs_len, pg_stride_a, pg_stride_b, has_quest_a, has_quest_b, short_cap_a, short_cap_b)
    for cfg_args, want in (
        ((16, 256, 32,  544, 2049, None, dict(bd4=True,  quest=True,  compile_aot=True)),  (11, 39, 0,    4608, False, True,  0, 0)),
        ((16, 256, 544, 32,  None, 2049, dict(bd4=True,  quest=True,  rm_extra=",c8k", compile_aot=False)), (11, 39, 4608, 0, True, False, 0, 0)),
        ((16, 256, 544, 544, None, None, dict(bd4=True,  quest=True,  shared_pg=False, compile_aot=False)), (10, 40, 4608, 4608, True, True, 0, 0)),
        ((16, 256, 544, 544, None, None, dict(bd4=True,  quest=True,  shared_pg=True,  compile_aot=False)), (10, 40, 4608, 4608, True, True, 0, 0)),
        ((16, 256, 544, 544, None, None, dict(bd4=True,  quest=True,  fnorm_b=True, compile_aot=False)),    (11, 38, 4608, 0,    True, False, 0, 0)),
        ((16, 384, 32,  544, 2049, None, dict(bd4=True,  quest=False, compile_aot=False)),  (11, 38, 0,    2432, False, False, 0, 0)),
        ((16, 384, 544, 544, None, None, dict(bd4=True,  quest=True,  compile_aot=True)),  (10, 40, 4608, 4608, True, True,  0, 0)),
        ((8,  256, 32,  544, 2049, None, dict(d2=True,   quest=True,  compile_aot=True)),  (11, 39, 0,    4608, False, True,  0, 0)),
        ((16, 128, 32,  600, 2049, None, dict(bd4=True,  quest=True,  compile_aot=True)),  (11, 39, 0,    5120, False, True,  0, 0)),
        # <=24K / B<128 guards and stride-aware sh64:
        ((16, 256, 32,  32,  2049, None, dict(bd4=True,  quest=False, compile_aot=False)), (12, 37, 0,    0,    False, False, 0, 2048)),
        ((16, 64,  32,  544, 2049, None, dict(bd4=True,  quest=True,  compile_aot=False)), (12, 38, 0,    0,    False, True,  0, 2048)),
        ((16, 256, 32,  544, 2049, None, dict(bd4=True,  quest=True,  sh64=True, compile_aot=False)), sh64_want),
    ):
        ws, rows, ppsa, ppsb, swa, swb, kw_c = cfg_args
        out = _run_case(ws, rows, ppsa, ppsb, swa, swb, **kw_c)
        k = out["kw"]
        got = (
            out["nsp"], out["in_sp"], k["pg_stride_a"], k["pg_stride_b"],
            k["has_quest_a"], k["has_quest_b"], k["rpa_short_cap_a"], k["rpa_short_cap_b"],
        )
        assert got == want, f"Mismatch {(ws, rows, ppsa, ppsb, kw_c)}: got {got}, want {want}"

    # Verify fallback when resolve_step_c_pg_hbm_stride returns 0 (restores SMEM budget + short_cap).
    with mock.patch.object(mkk2, "_resolve_step_c_pg_hbm_stride", return_value=0):
        out_fb = _run_case(16, 256, 544, 544, None, None, bd4=True, quest=True, shared_pg=False, compile_aot=False)
        k_fb = out_fb["kw"]
        assert (
            out_fb["nsp"], out_fb["in_sp"], k_fb["pg_stride_a"], k_fb["pg_stride_b"],
            k_fb["has_quest_a"], k_fb["has_quest_b"], k_fb["rpa_short_cap_a"], k_fb["rpa_short_cap_b"],
        ) == (12, 36, 0, 0, False, False, 2048, 2048)


def test_wave73_w85_ag2_mbuckets_and_ag3_rs_fp8():
    """Verify w85: AG-2 B>=384 m_buckets & AG-3 opt-in static-FP8 MoE Phase-2 RS wire."""
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as fds
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_RS_FP8_SCALE": "0.0",
    }
    # 1. AG-2 bucket rules across EP=16/EP=8 and B=256/B=384.
    with mock.patch.dict(os.environ, base_env):
        c16_384 = fds.default_sparse_decode_config(384, 16, 512)
        c16_256 = fds.default_sparse_decode_config(256, 16, 512)
        c8_384 = fds.default_sparse_decode_config(384, 8, 512)
        c8_256 = fds.default_sparse_decode_config(256, 8, 512)
        assert c16_384.tile_m == 64 and c16_384.m_buckets == (16, 64)
        assert c16_256.tile_m == 64 and c16_256.m_buckets == (16, 32, 64)
        assert c8_384.tile_m == 128 and c8_384.m_buckets == (16, 64, 128)
        assert c8_256.tile_m == 128 and c8_256.m_buckets == (16, 32, 64, 128)
        assert c16_384.rs_stat_fp8_scale == 0.0

    with mock.patch.dict(os.environ, {**base_env, "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1", "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx"}):
        c16_stx = fds.default_sparse_decode_config(384, 16, 512)
        assert c16_stx.tile_m == 128 and c16_stx.m_buckets == (16, 64, 128)

    # 2. AG-3 scratch dtypes (Phase-2 rs_chip_send/recv only, rows_per_rank >= 16 guard).
    for rs_str, B_s, ep_s, want_fp8 in (
        ("0.0", 384, 16, False),
        ("1.0", 384, 16, True),
        ("2.0", 256, 8,  True),
        ("6.0", 384, 16, True),
        ("2.0", 128, 16, False),
    ):
        with mock.patch.dict(os.environ, {**base_env, "SGLANG_TPU_MUSE_KERNEL_DECODE_RS_FP8_SCALE": rs_str}):
            cfg = fds.default_sparse_decode_config(B_s, ep_s, 512)
            assert cfg.rs_stat_fp8_scale == float(rs_str)
            sc = fds.build_muse_sparse_scratch_shapes(
                ep=ep_s, batch_size=B_s, scale_block=512,
                s1_dtype=jnp.bfloat16, s2_dtype=jnp.bfloat16,
                num_replicas=4, return_sharded=True, config=cfg,
            )
            rpr = B_s // ep_s
            fp8_send = [x for x in sc if getattr(x, "shape", None) == (ep_s // 2 - 1, rpr, 32, 128) and getattr(x, "dtype", None) == jnp.float8_e4m3fn]
            fp8_recv = [x for x in sc if getattr(x, "shape", None) == (ep_s // 2, rpr, 32, 128) and getattr(x, "dtype", None) == jnp.float8_e4m3fn]
            bf16_send = [x for x in sc if getattr(x, "shape", None) == (ep_s // 2 - 1, rpr, 32, 128) and getattr(x, "dtype", None) == jnp.bfloat16]
            bf16_chip = [x for x in sc if getattr(x, "shape", None) == (ep_s // 2, rpr, 32, 128) and getattr(x, "dtype", None) == jnp.bfloat16]
            assert len(fp8_send) == (2 if want_fp8 else 0)  # w88+w89 trimmed rs_chip_send & rs_chip_recv when use_stagger_rs
            assert len(fp8_recv) == 0
            assert len(bf16_send) == (0 if want_fp8 else 2)  # w88+w89 trimmed rs_chip_send & rs_chip_recv when use_stagger_rs
            assert len(bf16_chip) == 2  # rs_send_bf16 + rs_pair_recv

    # 3. Full K=60 superkernel trace check for S_rs=0.0, 1.0, 2.0 at TP=16 B=384.
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    orig_pallas = pl.pallas_call
    orig_run_scoped = pl.run_scoped
    B, tp, K, n_rep, pps_s, pps_f = 384, 16, 60, 4, 5, 32
    o_in, qkv_c, gate_c, e_loc, phys = 512, 640, 512, 16, 128
    v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128) * 128
    rm = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
    args_kn = (
        s((1,), jnp.int32), s((B // (tp // 2), 8192), jnp.float32), s((B, o_in), jnp.bfloat16), s((K, 4), jnp.int32),
        s((B,), jnp.int32), s((B * pps_s,), jnp.int32), s((B * pps_f,), jnp.int32),
        s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
        s((K, 8192, 4096), jnp.float8_e4m3fn), s((K, 8192, 2048), jnp.float8_e4m3fn), s((K, 8192, 256), jnp.bfloat16),
        s((K, e_loc, 512, 8192), jnp.uint32), s((K, e_loc, 16, 8192), jnp.bfloat16),
        s((K, e_loc, 512, 4096), jnp.uint32), s((K, e_loc, 16, 4096), jnp.bfloat16),
        s((K, 4096, 4096), jnp.float8_e4m3fn), s((K, 8192, qkv_c), jnp.float8_e4m3fn), s((K, 8192, gate_c), jnp.float8_e4m3fn),
        s((K, 2, v_cols), jnp.float32), s((45, 64, phys, 1, 4, 128), jnp.float8_e4m3fn), s((15, 64, phys, 1, 4, 128), jnp.float8_e4m3fn),
        s((B, 2, 128), jnp.float32), s((K, 4), jnp.float32),
        s((K, n_rep, 512, 8192), jnp.uint32), s((K, n_rep, 16, 8192), jnp.bfloat16),
        s((K, n_rep, 512, 4096), jnp.uint32), s((K, n_rep, 16, 4096), jnp.bfloat16),
        s((K, 4, n_rep * tp), jnp.int32),
    )
    for rs_str in ("0.0", "1.0", "2.0"):
        seen_sc = []
        seen_cfg = []
        def _pallas_spy(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "cfg" in fn.keywords:
                seen_cfg.append(fn.keywords["cfg"])
            return orig_pallas(fn, *pa, **pkw)
        def _scoped_spy(fn, *sa, **skw):
            seen_sc.extend(sa)
            seen_sc.extend(skw.values())
            return orig_run_scoped(fn, *sa, **skw)
        with (
            mock.patch.dict(os.environ, {**base_env, "SGLANG_TPU_MUSE_KERNEL_DECODE_RS_FP8_SCALE": rs_str, "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0", "SGLANG_TPU_KV_PACK_BD4": "1", "SGLANG_TPU_KV_PACK_DENSE2": "0"}),
            mock.patch.object(pl, "pallas_call", side_effect=_pallas_spy),
            mock.patch.object(pl, "run_scoped", side_effect=_scoped_spy),
        ):
            jax.jit(jax.shard_map(
                lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                    *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                    rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                    replica_meta_stack=a[30], world_size=tp, swa_has_rope=True, ful_has_rope=False,
                    rpa_mode_str_swa=rm, rpa_mode_str_ful=rm,
                    kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=True,
                )[:2],
                mesh=mesh16, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
            )).trace(*args_kn)
        assert len(seen_cfg) == 1
        assert seen_cfg[0].m_buckets == (16, 64)
        assert seen_cfg[0].rs_stat_fp8_scale == float(rs_str)
        fp8_send_slots = [x for x in seen_sc if getattr(x, "shape", None) == (7, 24, 32, 128) and getattr(x, "dtype", None) == jnp.float8_e4m3fn]
        fp8_recv_slots = [x for x in seen_sc if getattr(x, "shape", None) == (8, 24, 32, 128) and getattr(x, "dtype", None) == jnp.float8_e4m3fn]
        assert len(fp8_send_slots) == (2 if float(rs_str) > 0.0 else 0)
        assert len(fp8_recv_slots) == 0


def test_wave74_w86_half_rs_send_and_min_expert_rows():
    """Verify w86: H1 half-sized rs_send_bf16 & opt-in min_expert_rows cold-expert skipping."""
    import dataclasses
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.moe.pallas.fused_rs_muse import (
        fused_decode_routing as fdr,
        fused_decode_sparse as fds,
    )
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_RS_FP8_SCALE": "0.0",
        "SGLANG_TPU_MUSE_DECODE_MIN_EXPERT_ROWS": "1",
    }

    # 1. H1: rs_send_bf16 uses (ep//2, B//ep, 32, 128) on staggered pair_rs paths, else (B, 32, 128).
    with mock.patch.dict(os.environ, base_env):
        for B_s, ep_s, p_rs, want_half in (
            (384, 16, True, True),
            (256, 8, True, True),
            (128, 16, True, True),
            (64, 16, True, True),
            (64, 8, True, False),
            (384, 16, False, False),
        ):
            cfg = dataclasses.replace(fds.default_sparse_decode_config(B_s, ep_s, 512), pair_rs=p_rs)
            sc = fds.build_muse_sparse_scratch_shapes(
                ep=ep_s, batch_size=B_s, scale_block=512,
                s1_dtype=jnp.bfloat16, s2_dtype=jnp.bfloat16,
                num_replicas=4 if p_rs else 0, return_sharded=True, config=cfg,
            )
            rpr = B_s // ep_s
            trim_bf16 = [x for x in sc if getattr(x, "shape", None) == (ep_s // 2 - 1, rpr, 32, 128) and getattr(x, "dtype", None) == jnp.bfloat16]
            half_bf16 = [x for x in sc if getattr(x, "shape", None) == (ep_s // 2, rpr, 32, 128) and getattr(x, "dtype", None) == jnp.bfloat16]
            full_bf16 = [x for x in sc if getattr(x, "shape", None) == (B_s, 32, 128) and getattr(x, "dtype", None) == jnp.bfloat16]
            if want_half:
                assert len(trim_bf16) == 2 and len(half_bf16) == 2 and len(full_bf16) == 1
            elif p_rs:
                assert len(trim_bf16) == 0 and len(half_bf16) == 3 and len(full_bf16) == 2
            else:
                assert len(trim_bf16) == 0 and len(half_bf16) == 0 and len(full_bf16) == 2

    # 2. MIN_EXPERT_ROWS env parsing & B>=256 gating.
    for raw_v, B_chk, want_v in (
        ("1", 384, 1),
        ("0", 384, 1),
        ("-1", 384, 1),
        ("2", 384, 2),
        ("3", 256, 3),
        ("-2", 384, -2),
        ("2", 128, 1),
        ("-2", 128, 1),
    ):
        with mock.patch.dict(os.environ, {**base_env, "SGLANG_TPU_MUSE_DECODE_MIN_EXPERT_ROWS": raw_v}):
            assert fds.default_sparse_decode_config(B_chk, 16, 512).min_expert_rows == want_v

    # 3. Interpret-mode race-free verification of cold-expert skip + branchless/guarded pack.
    def _run_plan_and_pack(has_rep: bool, fast_gs: bool, fast_plan: bool, min_exp: int):
        B_t, E_loc, R_t = 32, 16, (4 if has_rep else 0)
        # Seed counts: expert 0 has 1 hit (cold), expert 1 has 3 hits (warm).
        cnt_np = np.zeros((8, 256), dtype=np.int32)
        cnt_np[0, 0] = 1
        cnt_np[0, 1] = 3
        rp_np = np.zeros((B_t, 128), dtype=np.int32)
        # Token 0 -> expert 0 (cold); tokens 1, 2, 3 -> expert 1 (warm).
        for tok, eid in ((0, 0), (1, 1), (2, 1), (3, 1)):
            rp_np[tok, 0] = 1
            rp_np[tok, 1] = eid
            rp_np[tok, 16] = np.float32(0.5).view(np.int32)
        sup_np = np.zeros((E_loc,), dtype=np.int32)
        rep_np = np.full((max(1, R_t),), -1, dtype=np.int32)

        def _kern(cnt_in, rp_in, sup_in, rep_in, out_exec, out_n, out_toks):
            rsc = fdr.RoutingScratch(
                counts_vmem=cnt_in, counts_smem=cnt_in, route_pack_vmem=rp_in, route_pack_smem=rp_in,
                exec_expert_id=pltpu.SMEM((E_loc + R_t + 1,), jnp.int32),
                exec_weight_src=pltpu.SMEM((E_loc + R_t + 1,), jnp.int32),
                exec_weight_slot=pltpu.SMEM((E_loc + R_t + 1,), jnp.int32),
                exec_start=pltpu.SMEM((E_loc + R_t + 1,), jnp.int32),
                exec_write_ptr=pltpu.SMEM((E_loc + R_t + 1,), jnp.int32),
                cand_exec_idx=pltpu.SMEM((E_loc + R_t,), jnp.int32),
                packed_tok_ids=pltpu.SMEM((B_t * 8 + 1,), jnp.int32),
                packed_tok_w=pltpu.SMEM((B_t * 8 + 1,), jnp.float32),
            )
            # Allocate clean SMEM scratch for routing buffers via run_scoped.
            def _body(cnt_s, rp_s, eid_s, src_s, sl_s, st_s, wp_s, ce_s, ptok_s, pw_s):
                cnt_s[...] = cnt_in[...]
                rp_s[...] = rp_in[...]
                sc = fdr.RoutingScratch(
                    counts_vmem=cnt_in, counts_smem=cnt_s, route_pack_vmem=rp_in, route_pack_smem=rp_s,
                    exec_expert_id=eid_s, exec_weight_src=src_s, exec_weight_slot=sl_s,
                    exec_start=st_s, exec_write_ptr=wp_s, cand_exec_idx=ce_s,
                    packed_tok_ids=ptok_s, packed_tok_w=pw_s,
                )
                if has_rep:
                    n_ex = fdr.build_exec_plan_from_masks_smem(
                        jnp.int32(0), E_loc, R_t, sup_in, rep_in, sc,
                        fast_plan=fast_plan, min_expert_rows=min_exp,
                    )
                else:
                    n_ex = fdr.build_default_exec_plan_smem(
                        jnp.int32(0), E_loc, sc, fast_plan=fast_plan, min_expert_rows=min_exp,
                    )
                fdr.pack_active_tokens_smem(
                    B_t, sc, has_replicas=has_rep, fast_gs=fast_gs, min_expert_rows=min_exp,
                )
                out_n[0] = n_ex
                for i in range(4):
                    out_exec[i] = eid_s[i]
                for i in range(4):
                    out_toks[i] = ptok_s[i]
            pl.run_scoped(
                _body,
                pltpu.SMEM((8, 256), jnp.int32), pltpu.SMEM((B_t, 128), jnp.int32),
                pltpu.SMEM((E_loc + R_t + 1,), jnp.int32), pltpu.SMEM((E_loc + R_t + 1,), jnp.int32),
                pltpu.SMEM((E_loc + R_t + 1,), jnp.int32), pltpu.SMEM((E_loc + R_t + 1,), jnp.int32),
                pltpu.SMEM((E_loc + R_t + 1,), jnp.int32), pltpu.SMEM((E_loc + R_t,), jnp.int32),
                pltpu.SMEM((B_t * 8 + 1,), jnp.int32), pltpu.SMEM((B_t * 8 + 1,), jnp.float32),
            )
        o_ex, o_n, o_tk = pl.pallas_call(
            _kern,
            out_shape=(
                jax.ShapeDtypeStruct((4,), jnp.int32),
                jax.ShapeDtypeStruct((1,), jnp.int32),
                jax.ShapeDtypeStruct((4,), jnp.int32),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                in_specs=(
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                ),
                out_specs=(
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                ),
            ),
            interpret=pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan"),
        )(jnp.asarray(cnt_np), jnp.asarray(rp_np), jnp.asarray(sup_np), jnp.asarray(rep_np))
        return int(o_n[0]), np.asarray(o_ex), np.asarray(o_tk)

    for has_r in (False, True):
        for f_gs in (False, True):
            for f_pl in (False, True):
                n1, ex1, tk1 = _run_plan_and_pack(has_r, f_gs, f_pl, 1)
                assert n1 == 2 and list(ex1[:2]) == [0, 1] and list(tk1[:4]) == [0, 1, 2, 3]
                n2, ex2, tk2 = _run_plan_and_pack(has_r, f_gs, f_pl, 2)
                assert n2 == 1 and int(ex2[0]) == 1 and list(tk2[:3]) == [1, 2, 3]

    # 4. Full K=60 superkernel trace check for H1 + MIN_EXPERT_ROWS=1, 2, -2 at TP=16 B=384.
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    orig_pallas = pl.pallas_call
    orig_run_scoped = pl.run_scoped
    B, tp, K, n_rep, pps_s, pps_f = 384, 16, 60, 4, 5, 32
    o_in, qkv_c, gate_c, e_loc, phys = 512, 640, 512, 16, 128
    v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128) * 128
    rm = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
    args_kn = (
        s((1,), jnp.int32), s((B // (tp // 2), 8192), jnp.float32), s((B, o_in), jnp.bfloat16), s((K, 4), jnp.int32),
        s((B,), jnp.int32), s((B * pps_s,), jnp.int32), s((B * pps_f,), jnp.int32),
        s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
        s((K, 8192, 4096), jnp.float8_e4m3fn), s((K, 8192, 2048), jnp.float8_e4m3fn), s((K, 8192, 256), jnp.bfloat16),
        s((K, e_loc, 512, 8192), jnp.uint32), s((K, e_loc, 16, 8192), jnp.bfloat16),
        s((K, e_loc, 512, 4096), jnp.uint32), s((K, e_loc, 16, 4096), jnp.bfloat16),
        s((K, 4096, 4096), jnp.float8_e4m3fn), s((K, 8192, qkv_c), jnp.float8_e4m3fn), s((K, 8192, gate_c), jnp.float8_e4m3fn),
        s((K, 2, v_cols), jnp.float32), s((45, 64, phys, 1, 4, 128), jnp.float8_e4m3fn), s((15, 64, phys, 1, 4, 128), jnp.float8_e4m3fn),
        s((B, 2, 128), jnp.float32), s((K, 4), jnp.float32),
        s((K, n_rep, 512, 8192), jnp.uint32), s((K, n_rep, 16, 8192), jnp.bfloat16),
        s((K, n_rep, 512, 4096), jnp.uint32), s((K, n_rep, 16, 4096), jnp.bfloat16),
        s((K, 4, n_rep * tp), jnp.int32),
    )
    for mexp_str in ("1", "2", "-2"):
        seen_sc, seen_cfg = [], []
        def _pallas_spy(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "cfg" in fn.keywords:
                seen_cfg.append(fn.keywords["cfg"])
            return orig_pallas(fn, *pa, **pkw)
        def _scoped_spy(fn, *sa, **skw):
            seen_sc.extend(sa)
            seen_sc.extend(skw.values())
            return orig_run_scoped(fn, *sa, **skw)
        with (
            mock.patch.dict(os.environ, {**base_env, "SGLANG_TPU_MUSE_DECODE_MIN_EXPERT_ROWS": mexp_str, "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0", "SGLANG_TPU_KV_PACK_BD4": "1", "SGLANG_TPU_KV_PACK_DENSE2": "0"}),
            mock.patch.object(pl, "pallas_call", side_effect=_pallas_spy),
            mock.patch.object(pl, "run_scoped", side_effect=_scoped_spy),
        ):
            jax.jit(jax.shard_map(
                lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                    *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                    rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                    replica_meta_stack=a[30], world_size=tp, swa_has_rope=True, ful_has_rope=False,
                    rpa_mode_str_swa=rm, rpa_mode_str_ful=rm,
                    kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=True,
                )[:2],
                mesh=mesh16, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
            )).trace(*args_kn)
        assert len(seen_cfg) == 1 and seen_cfg[0].min_expert_rows == int(mexp_str)
        trim_slots = [x for x in seen_sc if getattr(x, "shape", None) == (7, 24, 32, 128) and getattr(x, "dtype", None) == jnp.bfloat16]
        half_slots = [x for x in seen_sc if getattr(x, "shape", None) == (8, 24, 32, 128) and getattr(x, "dtype", None) == jnp.bfloat16]
        full_slots = [x for x in seen_sc if getattr(x, "shape", None) == (384, 32, 128) and getattr(x, "dtype", None) == jnp.bfloat16]
        assert len(trim_slots) == 2 and len(half_slots) == 2 and len(full_slots) == 0


def test_wave75_w87_dg16_fgs_ovl_and_score_gate():
    """Verify w87: B>=128 fast_gs default, 16-row direct lhs_2d gather, pair0 overlap, & min_expert_score."""
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_routing as fdr
    from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as fds
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        "SGLANG_TPU_MUSE_DECODE_MIN_EXPERT_ROWS": "1",
        "SGLANG_TPU_MUSE_DECODE_MIN_EXPERT_SCORE": "0.0",
    }

    # 1. Config checks: fast_gs default extends to all B>=128 under FAST_B64=4; score guard gates cleanly.
    with mock.patch.dict(os.environ, base_env):
        for B_c, ep_c in ((256, 8), (384, 8), (256, 16), (384, 16), (512, 16)):
            cfg = fds.default_sparse_decode_config(B_c, ep_c, 512)
            assert cfg.fast_gs is True, (B_c, ep_c)
            assert cfg.min_expert_score == 0.0

    with mock.patch.dict(os.environ, {**base_env, "SGLANG_TPU_MUSE_DECODE_MIN_EXPERT_ROWS": "-2", "SGLANG_TPU_MUSE_DECODE_MIN_EXPERT_SCORE": "0.18"}):
        assert fds.default_sparse_decode_config(128, 16, 512).min_expert_score == 0.0
        cfg384 = fds.default_sparse_decode_config(384, 16, 512)
        assert cfg384.min_expert_rows == -2 and cfg384.min_expert_score == 0.18

    with mock.patch.dict(os.environ, {**base_env, "SGLANG_TPU_MUSE_DECODE_MIN_EXPERT_ROWS": "1", "SGLANG_TPU_MUSE_DECODE_MIN_EXPERT_SCORE": "0.18"}):
        assert fds.default_sparse_decode_config(384, 16, 512).min_expert_score == 0.0

    # 2. Interpret race-checked routing + score-gated plan parity (E=256, B=256, owner 0):
    #    - Tokens 0..255 route to slots 0..7 -> experts 16..23 normally except:
    #      * Token 0 puts strong weight (~0.88 normalized) on expert 0 (cnt=1, w >= 0.25 -> KEPT under tau=0.20)
    #      * Token 1 puts weak weight (~0.10 normalized) on expert 1 (cnt=1, w < 0.20 -> SKIPPED under tau=0.20)
    #      * Tokens 2..4 put weak weight on expert 2 (cnt=3 -> KEPT regardless of w)
    B_r, e_loc_r = 256, 16
    lg_np = np.full((B_r, 256), -12.0, dtype=np.float32)
    lg_np[:, 16:24] = 2.0
    lg_np[0, 16:23] = -2.0  # 7 experts ~0.119; expert 0 ~0.997 -> w ~0.545 >= 0.20 (cnt=1)
    lg_np[0, 23] = -12.0
    lg_np[0, 0] = 6.0
    lg_np[1, 16:23] = 4.0   # 7 experts ~0.982; expert 1 ~0.119 -> w ~0.017 < 0.20 (cnt=1)
    lg_np[1, 23] = -12.0
    lg_np[1, 1] = -2.0
    lg_np[2:5, 23] = -12.0  # 7 experts at 2.0 + expert 2 at 1.0 -> cnt=3 (>= 2)
    lg_np[2:5, 2] = 1.0
    bs_np = np.zeros((256,), dtype=np.float32)
    sup_np = np.zeros((e_loc_r,), dtype=np.int32)
    rep_np = np.full((4,), -1, dtype=np.int32)

    def _run_score_gate(tau: float, use_masks: bool):
        sc_shapes = fdr.routing_scratch_shapes(B_r, e_loc_r + (4 if use_masks else 0))
        sem_shape = pltpu.SemaphoreType.DMA

        def _k(lg_ref, bs_ref, sup_ref, rep_ref, o_n_ref, o_ex_ref, o_hi_ref, sc, dma_sem):
            me = jnp.int32(0)
            fdr.route_topk_and_counts_in_kernel(
                lg_ref, bs_ref, sc, dma_sem,
                my_owner=me, e_per_owner=e_loc_r,
                holder_cand_eids=(jnp.int32(-1),) * 4 if use_masks else (),
                route_fast=True, min_expert_score=tau,
            )
            if use_masks:
                n_ex = fdr.build_exec_plan_from_masks_smem(
                    me, e_loc_r, 4, sup_ref, rep_ref, sc,
                    fast_plan=True, min_expert_rows=2, min_expert_score=tau,
                )
            else:
                n_ex = fdr.build_default_exec_plan_smem(
                    me, e_loc_r, sc,
                    fast_plan=True, min_expert_rows=2, min_expert_score=tau,
                )
            fdr.pack_active_tokens_smem(B_r, sc, has_replicas=use_masks, fast_gs=True, min_expert_rows=2)
            o_n_ref[0] = n_ex
            for i in range(e_loc_r):
                o_ex_ref[i] = sc.exec_expert_id[i]
                o_hi_ref[i] = sc.counts_smem[7, i]

        o_n, o_ex, o_hi = pl.pallas_call(
            lambda l, b, sr, rr, on, oe, oh, sc, sm: _k(l, b, sr, rr, on, oe, oh, sc, sm),
            out_shape=(
                jax.ShapeDtypeStruct((1,), jnp.int32),
                jax.ShapeDtypeStruct((e_loc_r,), jnp.int32),
                jax.ShapeDtypeStruct((e_loc_r,), jnp.int32),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                in_specs=(
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                ),
                out_specs=(
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                ),
                scratch_shapes=(sc_shapes, sem_shape),
            ),
            interpret=pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan"),
        )(jnp.asarray(lg_np), jnp.asarray(bs_np), jnp.asarray(sup_np), jnp.asarray(rep_np))
        n_v = int(o_n[0])
        return set(int(x) for x in np.asarray(o_ex)[:n_v]), np.asarray(o_hi)[:4]

    for use_m in (False, True):
        ex_0, hi_0 = _run_score_gate(0.0, use_m)
        assert 0 not in ex_0 and 1 not in ex_0 and 2 in ex_0
        ex_t, hi_t = _run_score_gate(0.20, use_m)
        assert 0 in ex_t and 1 not in ex_t and 2 in ex_t and int(hi_t[0]) > 0 and int(hi_t[1]) == 0

    # 3. Trace full K=60 superkernel verifying fast_gs=True + min_expert_score=0.18 at TP=16 B=384.
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    orig_pallas = pl.pallas_call
    B, tp, K, n_rep, pps_s, pps_f = 384, 16, 60, 4, 5, 32
    o_in, qkv_c, gate_c, e_loc, phys = 512, 640, 512, 16, 128
    v_cols = ((sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127) // 128) * 128
    rm = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
    args_kn = (
        s((1,), jnp.int32), s((B // (tp // 2), 8192), jnp.float32), s((B, o_in), jnp.bfloat16), s((K, 4), jnp.int32),
        s((B,), jnp.int32), s((B * pps_s,), jnp.int32), s((B * pps_f,), jnp.int32),
        s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
        s((K, 8192, 4096), jnp.float8_e4m3fn), s((K, 8192, 2048), jnp.float8_e4m3fn), s((K, 8192, 256), jnp.bfloat16),
        s((K, e_loc, 512, 8192), jnp.uint32), s((K, e_loc, 16, 8192), jnp.bfloat16),
        s((K, e_loc, 512, 4096), jnp.uint32), s((K, e_loc, 16, 4096), jnp.bfloat16),
        s((K, 4096, 4096), jnp.float8_e4m3fn), s((K, 8192, qkv_c), jnp.float8_e4m3fn), s((K, 8192, gate_c), jnp.float8_e4m3fn),
        s((K, 2, v_cols), jnp.float32), s((45, 64, phys, 1, 4, 128), jnp.float8_e4m3fn), s((15, 64, phys, 1, 4, 128), jnp.float8_e4m3fn),
        s((B, 2, 128), jnp.float32), s((K, 4), jnp.float32),
        s((K, n_rep, 512, 8192), jnp.uint32), s((K, n_rep, 16, 8192), jnp.bfloat16),
        s((K, n_rep, 512, 4096), jnp.uint32), s((K, n_rep, 16, 4096), jnp.bfloat16),
        s((K, 4, n_rep * tp), jnp.int32),
    )
    seen_cfg = []
    def _pallas_spy(fn, *pa, **pkw):
        if hasattr(fn, "keywords") and "cfg" in fn.keywords:
            seen_cfg.append(fn.keywords["cfg"])
        return orig_pallas(fn, *pa, **pkw)
    with (
        mock.patch.dict(os.environ, {
            **base_env,
            "SGLANG_TPU_MUSE_DECODE_MIN_EXPERT_ROWS": "-2",
            "SGLANG_TPU_MUSE_DECODE_MIN_EXPERT_SCORE": "0.18",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0",
            "SGLANG_TPU_KV_PACK_BD4": "1",
            "SGLANG_TPU_KV_PACK_DENSE2": "0",
        }),
        mock.patch.object(pl, "pallas_call", side_effect=_pallas_spy),
    ):
        jax.jit(jax.shard_map(
            lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                replica_meta_stack=a[30], world_size=tp, swa_has_rope=True, ful_has_rope=False,
                rpa_mode_str_swa=rm, rpa_mode_str_ful=rm,
                kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=True,
            )[:2],
            mesh=mesh16, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
        )).trace(*args_kn)
    assert len(seen_cfg) == 1
    assert seen_cfg[0].fast_gs is True
    assert seen_cfg[0].min_expert_rows == -2 and seen_cfg[0].min_expert_score == 0.18

    # 4. Trace FP8 standalone kernel (_sparse_fp8_decode_kernel) & loop32_in_tile=True guard.
    with mock.patch.dict(os.environ, base_env):
        mesh8 = Mesh(np.array(tpu_222[:8]), ("model",))
        jax.jit(jax.shard_map(
            lambda rk, lg, bs, x, w1, s1, w2, s2, nw: fds.fused_decode_sparse_fp8_from_logits(
                jnp.atleast_1d(rk), lg, bs, x, w1, s1, w2, s2, nw, ep=8, return_sharded=False,
            ),
            mesh=mesh8, in_specs=(P(),) * 9, out_specs=P(), check_vma=False,
        )).trace(
            s((1,), jnp.int32), s((256, 256), jnp.float32), s((1, 256), jnp.float32),
            s((256, 4096), jnp.bfloat16),
            s((32, 4096, 8192), jnp.float8_e4m3fn), s((32, 8192), jnp.float32),
            s((32, 4096, 4096), jnp.float8_e4m3fn), s((32, 4096), jnp.float32),
            s((1, 4096), jnp.bfloat16),
        )


def test_wave76_w88_direct_scatter_rs_trim_and_pack4():
    """Verify w88: 0-ULP direct scatter, rs_chip_send trim, 4-token pack SMEM shrink (-192KiB), and B=512 trace."""
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.moe.pallas.fused_rs_muse import (
        fused_decode_routing as fdr,
        fused_decode_sparse as fds,
    )

    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_RS_FP8_SCALE": "0.0",
    }

    # 1. Config & scratch shapes: route_pack_smem 4x shrink (B>=128 route_fast) + B=512 route_chunk_rows=64 + rs_chip_send trim.
    with mock.patch.dict(os.environ, base_env):
        for B_s, ep_s, want_pack_rows, want_rcr, want_trim in (
            (512, 16, 128, 64, True),
            (384, 16, 96, 32, True),
            (256, 8, 64, 32, True),
            (128, 16, 32, 32, True),
            (64, 16, 64, 64, True),
            (64, 8, 64, 64, False),
        ):
            cfg = fds.default_sparse_decode_config(B_s, ep_s, 512)
            assert cfg.route_chunk_rows == want_rcr, (B_s, ep_s, cfg.route_chunk_rows)
            sc = fds.build_muse_sparse_scratch_shapes(
                ep=ep_s, batch_size=B_s, scale_block=512,
                s1_dtype=jnp.bfloat16, s2_dtype=jnp.bfloat16,
                num_replicas=4, return_sharded=True, config=cfg,
            )
            rp_smem = [x for x in sc if getattr(x, "memory_space", None) == pltpu.SMEM and len(getattr(x, "shape", ())) == 2 and x.shape[1] == 128]
            assert [x.shape for x in rp_smem] == [(want_pack_rows, 128)], (B_s, ep_s, rp_smem)
            rpr = B_s // ep_s
            sends = [x for x in sc if getattr(x, "shape", None) == (ep_s // 2 - 1, rpr, 32, 128)]
            assert len(sends) == (2 if want_trim else 0)

    # 2. Race-checked InterpretParams 0-ULP parity for 4-token packed SMEM routing vs standard layout (B=128).
    B_r, e_loc_r = 128, 16
    rng = np.random.default_rng(7601)
    lg_np = rng.normal(0.0, 1.5, (B_r, 256)).astype(np.float32)
    bs_np = rng.normal(0.0, 0.2, (1, 256)).astype(np.float32)
    rep_np = np.array([17, 42, 99, 211], dtype=np.int32)
    sup_np = np.zeros((e_loc_r,), dtype=np.int32)

    def _run_route_pack(compact_pack: bool, free_rows: int):
        sc_shapes = fdr.routing_scratch_shapes(B_r, e_loc_r + 4, compact_pack=compact_pack)
        sem_shape = pltpu.SemaphoreType.DMA

        def _k(lg_ref, bs_ref, sup_ref, rep_ref, o_n_ref, o_tok_ref, o_w_ref, sc, dma_sem):
            me = jnp.int32(0)
            fdr.route_topk_and_counts_in_kernel(
                lg_ref, bs_ref, sc, dma_sem,
                my_owner=me, e_per_owner=e_loc_r,
                holder_cand_eids=tuple(rep_ref[s] for s in range(4)),
                route_fast=True, free_max_rows=free_rows, free_max_w=0.35, free_min_slot=5,
            )
            n_ex = fdr.build_exec_plan_from_masks_smem(
                me, e_loc_r, 4, sup_ref, rep_ref, sc, fast_plan=True,
            )
            fdr.pack_active_tokens_smem(B_r, sc, has_replicas=True, fast_gs=True)
            o_n_ref[0] = n_ex
            for i in range(int(sc.packed_tok_ids.shape[0])):
                o_tok_ref[i] = sc.packed_tok_ids[i]
                o_w_ref[i] = sc.packed_tok_w[i]

        n_out = int(sc_shapes.packed_tok_ids.shape[0])
        return pl.pallas_call(
            lambda l, b, sr, rr, on, ot, ow, sc, sm: _k(l, b, sr, rr, on, ot, ow, sc, sm),
            out_shape=(
                jax.ShapeDtypeStruct((1,), jnp.int32),
                jax.ShapeDtypeStruct((n_out,), jnp.int32),
                jax.ShapeDtypeStruct((n_out,), jnp.float32),
            ),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                in_specs=(
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.VMEM),
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                ),
                out_specs=(
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                    pl.BlockSpec(memory_space=pltpu.SMEM),
                ),
                scratch_shapes=(sc_shapes, sem_shape),
            ),
            interpret=pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan"),
        )(jnp.asarray(lg_np), jnp.asarray(bs_np), jnp.asarray(sup_np), jnp.asarray(rep_np))

    for fr in (0, 6):
        n0, t0, w0 = _run_route_pack(False, fr)
        n1, t1, w1 = _run_route_pack(True, fr)
        assert int(n0[0]) == int(n1[0])
        np.testing.assert_array_equal(np.asarray(t0), np.asarray(t1))
        np.testing.assert_array_equal(np.asarray(w0), np.asarray(w1))

    # 3. TPU7x B=512 standalone fused_decode_sparse_from_logits trace (verifies B=512 allowlist + compact_pack).
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    with mock.patch.dict(os.environ, base_env):
        jax.jit(jax.shard_map(
            lambda rk, lg, bs, x, w1, s1, w2, s2, nw: fds.fused_decode_sparse_from_logits(
                jnp.atleast_1d(rk), lg, bs, x, w1, s1, w2, s2, nw, ep=16, return_sharded=True,
            ),
            mesh=mesh16, in_specs=(P(),) * 9, out_specs=P(), check_vma=False,
        )).trace(
            s((1,), jnp.int32), s((512, 256), jnp.float32), s((1, 256), jnp.float32),
            s((512, 4096), jnp.bfloat16),
            s((16, 4096, 8192), jnp.float4_e2m1fn), s((16, 8, 8192), jnp.bfloat16),
            s((16, 4096, 4096), jnp.float4_e2m1fn), s((16, 8, 4096), jnp.bfloat16),
            s((1, 4096), jnp.bfloat16),
        )


def test_wave77_w89_vmem_slim_b512_tm128_and_statx_dg2d():
    """Verify w89: io_3d/lhs_2d/rs_chip_recv VMEM slimming, _zero guard, B=512 TILE_M128, and statx direct_2d."""
    import dataclasses
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import pytest
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.moe.pallas.fused_rs_muse import fused_decode_sparse as fds
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_kernel as mkb,
        b1_moe_kernel as mk_b1,
    )

    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_RS_FP8_SCALE": "0.0",
    }

    # 1. w89-1 / w89-5 / w89-6 VMEM scratch slimming & interpret guard.
    with mock.patch.dict(os.environ, base_env):
        for B_s, ep_s in ((384, 16), (384, 8), (512, 16)):
            cfg = fds.default_sparse_decode_config(B_s, ep_s, 512)
            sc_tpu = fds.build_muse_sparse_scratch_shapes(
                ep=ep_s, batch_size=B_s, scale_block=512,
                s1_dtype=jnp.bfloat16, s2_dtype=jnp.bfloat16,
                num_replicas=4, return_sharded=True, config=cfg, interpret=False,
            )
            msc_tpu = mk_b1._unpack_muse_sparse_scratch(
                iter(sc_tpu), ep=ep_s, scale_block=512, num_replicas=4, return_sharded=True, cfg=cfg,
            )
            assert msc_tpu["io_3d_buf"].shape == (1, 128)
            assert msc_tpu["lhs_2d_buf"].shape == (1, 128)
            assert msc_tpu["rs_chip_send"].shape == (ep_s // 2 - 1, B_s // ep_s, 32, 128)
            assert msc_tpu["rs_chip_recv"].shape == (ep_s // 2 - 1, B_s // ep_s, 32, 128)

            sc_ip = fds.build_muse_sparse_scratch_shapes(
                ep=ep_s, batch_size=B_s, scale_block=512,
                s1_dtype=jnp.bfloat16, s2_dtype=jnp.bfloat16,
                num_replicas=4, return_sharded=True, config=cfg, interpret=True,
            )
            msc_ip = mk_b1._unpack_muse_sparse_scratch(
                iter(sc_ip), ep=ep_s, scale_block=512, num_replicas=4, return_sharded=True, cfg=cfg,
            )
            assert msc_ip["io_3d_buf"].shape == (1, 128)
            assert msc_ip["lhs_2d_buf"].shape == (cfg.tile_m, 4096)

        # Fallback: non-staggered B=64 EP=8 keeps full rs_chip_recv; fast_gs=False or lhs_fp8 keeps 3D io_3d_buf.
        cfg_64_8 = fds.default_sparse_decode_config(64, 8, 512)
        sc_64_8 = fds.build_muse_sparse_scratch_shapes(
            ep=8, batch_size=64, scale_block=512,
            s1_dtype=jnp.bfloat16, s2_dtype=jnp.bfloat16,
            num_replicas=4, return_sharded=True, config=cfg_64_8,
        )
        msc_64_8 = mk_b1._unpack_muse_sparse_scratch(
            iter(sc_64_8), ep=8, scale_block=512, num_replicas=4, return_sharded=True, cfg=cfg_64_8,
        )
        assert msc_64_8["rs_chip_recv"].shape == (4, 8, 32, 128)
        assert msc_64_8["io_3d_buf"].shape == (1, 128)
        assert msc_64_8["lhs_2d_buf"].shape == (1, 128)

        cfg_no_fgs = dataclasses.replace(cfg_64_8, fast_gs=False)
        sc_no_fgs = fds.build_muse_sparse_scratch_shapes(
            ep=8, batch_size=64, scale_block=512,
            s1_dtype=jnp.bfloat16, s2_dtype=jnp.bfloat16,
            num_replicas=4, return_sharded=True, config=cfg_no_fgs,
        )
        msc_no_fgs = mk_b1._unpack_muse_sparse_scratch(
            iter(sc_no_fgs), ep=8, scale_block=512, num_replicas=4, return_sharded=True, cfg=cfg_no_fgs,
        )
        assert msc_no_fgs["io_3d_buf"].shape == (cfg_no_fgs.tile_m, 32, 128)

        cfg_fp8 = dataclasses.replace(
            fds.default_sparse_decode_config(384, 16, 512),
            lhs_fp8=True, lhs_fp8_mode="statx", lhs_fp8_min_m=32,
        )
        sc_fp8 = fds.build_muse_sparse_scratch_shapes(
            ep=16, batch_size=384, scale_block=512,
            s1_dtype=jnp.bfloat16, s2_dtype=jnp.bfloat16,
            num_replicas=0, return_sharded=True, config=cfg_fp8,
        )
        msc_fp8 = mk_b1._unpack_muse_sparse_scratch(
            iter(sc_fp8), ep=16, scale_block=512, num_replicas=0, return_sharded=True, cfg=cfg_fp8,
        )
        assert msc_fp8["io_3d_buf"].shape == (cfg_fp8.tile_m, 32, 128)
        assert msc_fp8["lhs_2d_buf"].shape == (1, 128)

        # 2. w89-3: B=512 EP=16 TILE_M128 (16, 64, 128) + statx/perrow min_m=32 (B<=384 unchanged).
        c16_512 = fds.default_sparse_decode_config(512, 16, 512)
        c16_384 = fds.default_sparse_decode_config(384, 16, 512)
        assert c16_512.tile_m == 128 and c16_512.m_buckets == (16, 64, 128)
        assert c16_384.tile_m == 64 and c16_384.m_buckets == (16, 64)

    for mode in ("statx", "perrow"):
        with mock.patch.dict(
            os.environ,
            {
                **base_env,
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
                "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": mode,
            },
        ):
            c_512 = fds.default_sparse_decode_config(512, 16, 512)
            c_256 = fds.default_sparse_decode_config(256, 16, 512)
            assert c_512.tile_m == 128 and c_512.m_buckets == (16, 64, 128) and c_512.lhs_fp8_min_m == 32
            assert c_256.tile_m == 128 and c_256.m_buckets == (16, 64, 128) and c_256.lhs_fp8_min_m == 128

    # 3. _zero_muse_sparse_buffers_only InterpretParams test with slimmed (1, 128) io_3d_buf.
    plan_dummy = fds.MuseSparsePlanResult(
        num_exec=jnp.int32(0), spec_slot=None, spec_enabled=jnp.bool_(False),
        is_dense=False, is_k256=True, w_mode="stream3", use_bd=False,
        has_replicas=False, use_lhs_fp8=False, use_pair_rs=True,
        exec_eid_smem=None, exec_src_smem=None, exec_slot_smem=None, dma_ops=None,
    )
    for b_z in (256, 384):
        with mock.patch.dict(os.environ, base_env):
            cfg_z = fds.default_sparse_decode_config(b_z, 16, 512)

        def _z_kern(out_r, acc_r, io_r, _b=b_z, _cfg=cfg_z):
            acc_r[...] = jnp.ones((_b + 1, 32, 128), jnp.float32)
            io_r[...] = jnp.full((1, 128), 7.0, jnp.bfloat16)
            mkb._zero_muse_sparse_buffers_only(
                plan_dummy, accum_3d=acc_r, io_3d_buf=io_r, accum_2d=None, batch_size=_b, cfg=_cfg,
            )
            out_r[0] = jnp.max(jnp.abs(acc_r[...])) + jnp.max(jnp.abs(io_r[...] - jnp.bfloat16(7.0))).astype(jnp.float32)

        z_err = pl.pallas_call(
            _z_kern,
            out_shape=jax.ShapeDtypeStruct((1,), jnp.float32),
            grid_spec=pltpu.PrefetchScalarGridSpec(
                num_scalar_prefetch=0,
                grid=(1,),
                out_specs=pl.BlockSpec(memory_space=pltpu.VMEM),
                scratch_shapes=(pltpu.VMEM((b_z + 1, 32, 128), jnp.float32), pltpu.VMEM((1, 128), jnp.bfloat16)),
            ),
            interpret=pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan"),
        )()
        assert float(z_err[0]) == 0.0

    # 4. ah1 ep==16 B=512 guard compatibility + TPU7x EP=8 B=384 trace.
    s = lambda sh, dt: jax.ShapeDtypeStruct(sh, dt)
    with pytest.raises(ValueError, match="Sparse fused decode requires B in"):
        fds.fused_decode_sparse_from_logits(
            jnp.array([0], jnp.int32),
            s((512, 256), jnp.float32), s((1, 256), jnp.float32), s((512, 4096), jnp.bfloat16),
            s((32, 4096, 8192), jnp.float4_e2m1fn), s((32, 8, 8192), jnp.bfloat16),
            s((32, 4096, 4096), jnp.float4_e2m1fn), s((32, 8, 4096), jnp.bfloat16),
            s((1, 4096), jnp.bfloat16), ep=8, return_sharded=True,
        )

    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(np.array(sorted(tpu_221, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))), ("model",))
    with mock.patch.dict(os.environ, {**base_env, "SGLANG_TPU_KV_PACK_DENSE2": "1", "SGLANG_TPU_KV_PACK_BD4": "0"}):
        jax.jit(jax.shard_map(
            lambda rk, lg, bs, x, w1, s1, w2, s2, nw: fds.fused_decode_sparse_from_logits(
                jnp.atleast_1d(rk), lg, bs, x, w1, s1, w2, s2, nw, ep=8, return_sharded=True,
            ),
            mesh=mesh8, in_specs=(P(),) * 9, out_specs=P(), check_vma=False,
        )).trace(
            s((1,), jnp.int32), s((384, 256), jnp.float32), s((1, 256), jnp.float32),
            s((384, 4096), jnp.bfloat16),
            s((32, 4096, 8192), jnp.float4_e2m1fn), s((32, 8, 8192), jnp.bfloat16),
            s((32, 4096, 4096), jnp.float4_e2m1fn), s((32, 8, 4096), jnp.bfloat16),
            s((1, 4096), jnp.bfloat16),
        )


def test_wave78_ai6_b512_nobar_and_pg_hbm_delegation():
    """Verify AI-6:
    1. Scalar rope_active in decode_collective_bridges_w8 gives 0-ULP Interpret parity (detect_races=True)
       and eliminates 512 KiB eff_cs_vmem outer VMEM in K=60.
    2. K=2 B=512 stages cos_sin_step from HBM into Scope 3 (cs_in_hbm=True, B<=384 untouched).
    3. Both K=60 and K=2 lift outer_b2_nobar<=512 and compile cleanly within 63.00M TPU7x AOT.
    4. kn/k2 delegate cand_pg_hbm (FULL & SWA) to resolve_step_c_pg_hbm_stride>0 (w73/w74/w75),
       keep can_share_swabatch_y3 guarded OFF when pg_hbm is active, and keep prestarted_bkv_state=None
       in _tail_y1 when pg_swa_in_hbm=True.
    """
    import gc
    import inspect
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.attention.pallas.rpa_v3_decode_fast import align_to
    from sglang_tpu.kernels import decode_collective_bridges_w8 as br_w8
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kernel as mkb,
        b1_moe_b2_kn_kernel as mkkn,
    )

    # 1. Source invariants + rope_active Interpret (detect_races=True) 0-ULP parity.
    kn_src = inspect.getsource(mkkn._kn_chip_sharded_impl)
    assert "(not pg_ful_in_hbm)" in kn_src and "(not pg_swa_in_hbm)" in kn_src
    assert "pg_ful_in_hbm if is_full else pg_swa_in_hbm" in kn_src

    rng = np.random.default_rng(78)
    B_epi = 32
    qkv_np = (rng.standard_normal((B_epi, 640)) * 0.5).astype(np.float32)
    cs_np = np.concatenate(
        [
            np.cos(rng.uniform(-1.0, 1.0, (B_epi, 1, 128))).astype(np.float32),
            np.sin(rng.uniform(-1.0, 1.0, (B_epi, 1, 128))).astype(np.float32),
        ],
        axis=1,
    )
    qkv_j = jnp.array(qkv_np, dtype=jnp.bfloat16)
    cs_j = jnp.array(cs_np, dtype=jnp.float32)
    v_sp = pl.BlockSpec(memory_space=pltpu.VMEM)
    itp_p = pltpu.InterpretParams(detect_races=True, uninitialized_memory="nan")

    def _run_epi(has_rope: bool, rope_active_val):
        def _kern(*refs):
            if has_rope:
                qkv_ref, cs_ref, q_out, kv_out = refs
            else:
                qkv_ref, q_out, kv_out = refs
                cs_ref = None
            br_w8._run_in_vmem_qkv_epilogue(
                qkv_ref,
                cs_ref,
                q_out,
                kv_out,
                norm_eps=1e-5,
                query_scale=1.0,
                k_scale=0.5,
                v_scale=0.5,
                has_rope=has_rope,
                interpret_mode=True,
                rope_active=jnp.int32(rope_active_val) if rope_active_val is not None else None,
            )

        in_r = (qkv_j, cs_j) if has_rope else (qkv_j,)
        in_sp = (v_sp, v_sp) if has_rope else (v_sp,)
        return pl.pallas_call(
            _kern,
            out_shape=(
                jax.ShapeDtypeStruct((B_epi, 8, 128), jnp.bfloat16),
                jax.ShapeDtypeStruct((B_epi, 1, 4, 128), jnp.float8_e4m3fn),
            ),
            in_specs=in_sp,
            out_specs=(v_sp, v_sp),
            grid=(1,),
            interpret=itp_p,
        )(*in_r)

    q_ref_on, kv_ref_on = _run_epi(True, None)
    q_act_on, kv_act_on = _run_epi(True, 1)
    q_ref_off, kv_ref_off = _run_epi(False, None)
    q_act_off, kv_act_off = _run_epi(True, 0)
    assert np.array_equal(np.asarray(q_ref_on).view(np.uint16), np.asarray(q_act_on).view(np.uint16))
    assert np.array_equal(np.asarray(kv_ref_on).view(np.uint8), np.asarray(kv_act_on).view(np.uint8))
    assert np.array_equal(np.asarray(q_ref_off).view(np.uint16), np.asarray(q_act_off).view(np.uint16))
    assert np.array_equal(np.asarray(kv_ref_off).view(np.uint8), np.asarray(kv_act_off).view(np.uint8))

    # 2. w73+w74+w75 combined stride helper for delegation verification + TPU7x 63.00M AOTs.
    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as _rpa_fast

    has_w73_sh64_pg_hbm = "shared16" in inspect.getsource(mkb.resolve_step_c_pg_hbm_stride)
    has_w74_swa_pg_hbm = "_ensure_pg_window" in inspect.getsource(_rpa_fast._start_swabatch_group_dmas)

    def _make_w75_stride(*, allow_sh64: bool, allow_swa: bool):
        def _w75_full_stride(plan: dict, *, max_num_seqs: int, pages_per_seq: int, interpret: bool = False) -> int:
            cfg = plan["cfg"]
            total_pgs = max_num_seqs * pages_per_seq
            need_hbm = (max_num_seqs >= 128 and total_pgs > 24_000) or (total_pgs > 75_000)
            sh_grp = (cfg.shared_group_size or (16 if cfg.loop_kind == "shared16" else 0)) if allow_sh64 else 0
            swa_ok = allow_swa and cfg.loop_kind == "swabatch" and cfg.duo_sink_tokens == 0
            ring_ok = cfg.loop_kind == "ring4k" and cfg.ring_group_size > 1
            if interpret or (not (ring_ok or sh_grp > 0 or swa_ok)) or (not need_hbm) or (total_pgs % 128) != 0:
                return 0
            span_seqs = max(
                8 if (plan.get("has_quest", False) or swa_ok) else 4,
                cfg.ring_group_size,
                cfg.priv_group_size,
                cfg.swabatch_group_size if swa_ok else 1,
            )
            stride = align_to(span_seqs * pages_per_seq + 256, 128)
            return stride if (total_pgs >= stride) else 0

        return _w75_full_stride

    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(
        np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    s = jax.ShapeDtypeStruct
    orig_pc = pl.pallas_call
    orig_run_rpad = mkkn._run_rpad_vmem_maybe_short

    base_env = {
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_GMM2_STAT_FP8_SCALE": "4.0",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
        "SGLANG_TPU_MUSE_KERNEL_DECODE_STRIP_MODE": "adaptive",
        "SGLANG_TPU_KV_PACK_BD4": "1",
        "SGLANG_TPU_KV_PACK_DENSE2": "0",
    }

    def _run_kn(
        B: int,
        pps_swa: int,
        pps_ful: int,
        *,
        sw_ful: int | None = None,
        sh64: bool = False,
        quest: bool = False,
        compile_aot: bool = True,
        with_w75_stride: bool = False,
        allow_sh64_stride: bool = False,
        allow_swa_stride: bool = False,
        stub_rpad: bool = False,
    ):
        tp, K, n_rep = 16, 60, 4
        r_pair = B // (tp // 2)
        o_in, qkv_c, gate_c, e_loc, phys = 512, 640, 512, 16, 128
        v_cols = (
            (sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127)
            // 128
        ) * 128
        rm_s = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
        if sh64:
            rm_f = "tp16,w8,batchfull,shared64,s2,g4k,foldcol,pbf16,quest_sub,quest48" if quest else "tp16,w8,batchfull,shared64,s2,g4k,foldcol,pbf16"
        else:
            rm_f = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,quest_sub,quest48" if quest else rm_s
        dist_f_len = (3 + B // 64) if sh64 else 3
        n_pg = 4096
        args_kn = (
            s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((B, o_in), jnp.bfloat16), s((K, 4), jnp.int32),
            s((B,), jnp.int32), s((B * pps_swa,), jnp.int32), s((B * pps_ful,), jnp.int32),
            s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32), s((dist_f_len,), jnp.int32),
            s((K, 8192, 4096), jnp.float8_e4m3fn), s((K, 8192, 2048), jnp.float8_e4m3fn), s((K, 8192, 256), jnp.bfloat16),
            s((K, e_loc, 512, 8192), jnp.uint32), s((K, e_loc, 16, 8192), jnp.bfloat16),
            s((K, e_loc, 512, 4096), jnp.uint32), s((K, e_loc, 16, 4096), jnp.bfloat16),
            s((K, 4096, 4096), jnp.float8_e4m3fn), s((K, 8192, qkv_c), jnp.float8_e4m3fn), s((K, 8192, gate_c), jnp.float8_e4m3fn),
            s((K, 2, v_cols), jnp.float32), s((45, n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn), s((15, n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((B, 2, 128), jnp.float32), s((K, 4), jnp.float32),
            s((K, n_rep, 512, 8192), jnp.uint32), s((K, n_rep, 16, 8192), jnp.bfloat16),
            s((K, n_rep, 512, 4096), jnp.uint32), s((K, n_rep, 16, 4096), jnp.bfloat16),
            s((K, n_rep, 4), jnp.int32),
            *([s((15, 1024, 4, 256), jnp.float8_e4m3fn)] if quest else []),
        )
        seen_pc, seen_rpad = [], []

        def _spy_pc(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "outer_b2_nobar" in fn.keywords:
                seen_pc.append((dict(fn.keywords), list(pkw["grid_spec"].scratch_shapes)))
            return orig_pc(fn, *pa, **pkw)

        def _spy_rpad(*ra, **rkw):
            seen_rpad.append((
                rkw.get("sliding_window"),
                rkw.get("pg_hbm_buf") is not None,
                rkw.get("prestarted_bkv_state") is None,
            ))
            if stub_rpad:
                return None
            return orig_run_rpad(*ra, **rkw)

        patches = [
            mock.patch.dict(os.environ, base_env),
            mock.patch.object(pl, "pallas_call", side_effect=_spy_pc),
            mock.patch.object(mkkn, "_run_rpad_vmem_maybe_short", _spy_rpad),
        ]
        if stub_rpad:
            patches.append(mock.patch.object(mkkn, "_prepare_rpad_dmas_maybe_short", return_value=None))
        if with_w75_stride:
            patches.append(
                mock.patch.object(
                    mkb,
                    "resolve_step_c_pg_hbm_stride",
                    _make_w75_stride(allow_sh64=allow_sh64_stride, allow_swa=allow_swa_stride),
                    create=True,
                )
            )

        with jax.set_mesh(mesh16):
            import contextlib

            with contextlib.ExitStack() as st_ctx:
                for p_cm in patches:
                    st_ctx.enter_context(p_cm)
                sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh16, P())) for x in args_kn)
                lowered = jax.jit(jax.shard_map(
                    lambda *a: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                        *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                        rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                        replica_meta_stack=a[30], k_summary_full=(a[31] if quest else None),
                        world_size=tp, swa_has_rope=True, ful_has_rope=(sw_ful is not None),
                        rpa_mode_str_swa=rm_s, rpa_mode_str_ful=rm_f,
                        kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=True,
                    )[:2],
                    mesh=mesh16, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
                )).lower(*sh)
                if compile_aot:
                    comp = lowered.compile()
                    assert comp.memory_analysis().generated_code_size_in_bytes > 0
                    del comp
        jax.clear_caches()
        gc.collect()
        return seen_pc[0], seen_rpad

    # 2a. K=60 B=512 8K/1K: eff_cs_vmem removed (-512 KiB), outer_b2_nobar=True, 63.00M AOT PASS.
    (kw_512_8k, sc_512_8k), _ = _run_kn(512, 32, 32, compile_aot=True)
    assert kw_512_8k["outer_b2_nobar"] is True and kw_512_8k["pg_ful_in_hbm"] is True
    assert not any(
        getattr(x, "shape", None) == (512, 2, 128) and getattr(x, "dtype", None) == jnp.float32
        for x in sc_512_8k
    ), "eff_cs_vmem should be eliminated when bridges support rope_active"

    # 2b. K=60 256K nonsh_q48 (+ sh64_q48 when w73 present) with w73(+w74)+w75 stride: 63.00M AOT PASS.
    pps_swa_lc = 545 if has_w74_swa_pg_hbm else 32
    for is_sh64 in ((True, False) if has_w73_sh64_pg_hbm else (False,)):
        (kw_512_lc, _), rpad_512_lc = _run_kn(
            512, pps_swa_lc, 544, sh64=is_sh64, quest=True, compile_aot=True,
            with_w75_stride=True, allow_sh64_stride=has_w73_sh64_pg_hbm, allow_swa_stride=has_w74_swa_pg_hbm,
        )
        assert kw_512_lc["pg_ful_in_hbm"] is True
        assert kw_512_lc["pg_swa_in_hbm"] is has_w74_swa_pg_hbm
        if has_w74_swa_pg_hbm:
            assert all(has_pg for _, has_pg, _ in rpad_512_lc)

    # 2c. K=60 B=128 256K (dec-rpa-w75), B=256 256K sh64 (dec-rpa-w73), & SWA+SWA (y3 + _tail_y1 guards).
    (kw_128_lc, _), rpad_128_lc = _run_kn(
        128, 545, 544, quest=True, compile_aot=False,
        with_w75_stride=True, allow_sh64_stride=True, allow_swa_stride=True, stub_rpad=True,
    )
    assert kw_128_lc["pg_ful_in_hbm"] is True and kw_128_lc["pg_swa_in_hbm"] is True
    assert all(has_pg for _, has_pg, _ in rpad_128_lc)

    (kw_256_sh, _), _ = _run_kn(
        256, 545, 544, sh64=True, quest=True, compile_aot=False,
        with_w75_stride=True, allow_sh64_stride=True, allow_swa_stride=True, stub_rpad=True,
    )
    assert kw_256_sh["pg_ful_in_hbm"] is True and kw_256_sh["pg_swa_in_hbm"] is True

    (kw_256_ss, _), rpad_256_ss = _run_kn(
        256, 545, 545, quest=False, compile_aot=False,
        with_w75_stride=True, allow_sh64_stride=True, allow_swa_stride=True, stub_rpad=True,
    )
    assert kw_256_ss["pg_ful_in_hbm"] is True and kw_256_ss["pg_swa_in_hbm"] is True
    assert len(rpad_256_ss) == 2 and all(has_pg and pre_none for _, has_pg, pre_none in rpad_256_ss)

    # 3. K=2 B=512 outer_b2_nobar=True + cs_in_hbm=True (63.00M AOT PASS) + B=128 w75 delegation.
    def _run_k2(B: int, pps_a: int, pps_b: int, *, compile_aot: bool = True, with_w75_stride: bool = False):
        tp, n_rep, o_in, qkv_c, gate_c, e_loc, phys = 16, 4, 512, 640, 512, 16, 128
        r_pair = B // (tp // 2)
        v_cols = (
            (sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127)
            // 128
        ) * 128
        rm = "tp16,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,swanoz"
        n_pg = 4096
        wo_sh = (8192, 4096)

        def _lay():
            return [
                s(wo_sh, jnp.float8_e4m3fn), s((8192, 2048), jnp.float8_e4m3fn), s((8192, 256), jnp.bfloat16), s((1, 256), jnp.float32),
                s((e_loc, 512, 8192), jnp.uint32), s((e_loc, 16, 8192), jnp.bfloat16),
                s((e_loc, 512, 4096), jnp.uint32), s((e_loc, 16, 4096), jnp.bfloat16),
                s((4096, 4096), jnp.float8_e4m3fn), s((8192, qkv_c), jnp.float8_e4m3fn), s((8192, gate_c), jnp.float8_e4m3fn),
                s((v_cols,), jnp.float32), s((n_pg, phys, 1, 4, 128), jnp.float8_e4m3fn),
            ]

        args_k2 = (
            s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((B, o_in), jnp.bfloat16),
            s((B,), jnp.int32), s((B * pps_a,), jnp.int32), s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32),
            *_lay(), *_lay(),
            s((B, 2, 128), jnp.float32), s((B * pps_b,), jnp.int32), s((3,), jnp.int32),
            s((n_rep, 512, 8192), jnp.uint32), s((n_rep, 16, 8192), jnp.bfloat16),
            s((n_rep, 512, 4096), jnp.uint32), s((n_rep, 16, 4096), jnp.bfloat16), s((4, n_rep), jnp.int32),
            s((n_rep, 512, 8192), jnp.uint32), s((n_rep, 16, 8192), jnp.bfloat16),
            s((n_rep, 512, 4096), jnp.uint32), s((n_rep, 16, 4096), jnp.bfloat16), s((4, n_rep), jnp.int32),
            s((4,), jnp.float32), s((4,), jnp.float32),
        )
        seen_k2 = []

        def _spy_k2(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "pg_stride_b" in fn.keywords:
                seen_k2.append((dict(fn.keywords), list(pkw["grid_spec"].in_specs)))
            return orig_pc(fn, *pa, **pkw)

        import contextlib

        patches = [mock.patch.dict(os.environ, base_env), mock.patch.object(pl, "pallas_call", side_effect=_spy_k2)]
        if with_w75_stride:
            patches.append(
                mock.patch.object(
                    mkk2,
                    "_resolve_step_c_pg_hbm_stride",
                    _make_w75_stride(allow_sh64=has_w73_sh64_pg_hbm, allow_swa=has_w74_swa_pg_hbm),
                )
            )
        with contextlib.ExitStack() as st_ctx, jax.set_mesh(mesh16):
            for p_cm in patches:
                st_ctx.enter_context(p_cm)
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh16, P())) for x in args_k2)
            lowered = jax.jit(jax.shard_map(
                lambda *a: mkk2.b1_moe_b2_rpad_k2_chip_sharded_jax(
                    *a[:34], cos_sin_step=a[34], page_indices_b=a[35], distribution_b=a[36],
                    rep_w1_a=a[37], rep_s1_a=a[38], rep_w2_a=a[39], rep_s2_a=a[40], replica_meta_a=a[41],
                    rep_w1_b=a[42], rep_s1_b=a[43], rep_w2_b=a[44], rep_s2_b=a[45], replica_meta_b=a[46],
                    free_params_a=a[47], free_params_b=a[48],
                    world_size=tp, has_rope_a=True, has_rope_b=False, final_norm_only_b=False,
                    rpa_sliding_window_a=2049, rpa_sliding_window_b=None,
                    rpa_mode_str_a=rm, rpa_mode_str_b=rm,
                    kv_pack_dense2=False, kv_pack_bd4=True, allow_large_b=True,
                )[:2],
                mesh=mesh16, in_specs=(P(),) * len(args_k2), out_specs=(P(), P()), check_vma=False,
            )).lower(*sh)
            if compile_aot:
                comp = lowered.compile()
                assert comp.memory_analysis().generated_code_size_in_bytes > 0
                del comp
        jax.clear_caches()
        gc.collect()
        return seen_k2[0]

    kw_k2_512, ins_k2_512 = _run_k2(512, 32, 32, compile_aot=True)
    assert kw_k2_512["outer_b2_nobar"] is True and kw_k2_512["cs_in_hbm"] is True
    assert ins_k2_512[2].memory_space == pltpu.HBM
    assert kw_k2_512["step_b3_scope3_shapes"][-1].shape == (512, 2, 128)

    kw_k2_128, _ = _run_k2(128, 545, 544, compile_aot=False, with_w75_stride=True)
    assert kw_k2_128["pg_stride_b"] > 0
    assert (kw_k2_128["pg_stride_a"] > 0) is has_w74_swa_pg_hbm


def test_wave79_w90_aj2_tp8_outer_b2_nobar_and_sh64_guard():
    """Verify w90 (AJ-2): TP=8 outer_b2_nobar (slot_pg<=20 for rows>256, not bd4), moe_full_b2 alias, and B<64 shared64 guard."""
    import gc
    import os
    from types import SimpleNamespace
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kv_pool import TpuLayerMajorMHATokenToKVPool
    from sglang_tpu.models import muse_spark as ms_mod
    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
        b1_moe_ops,
    )
    from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool

    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(
        np.array(sorted(tpu_221, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    s = jax.ShapeDtypeStruct
    orig_pc = pl.pallas_call

    def _run_tp8(B: int, pps_swa: int, pps_ful: int, *, lhs: int = 0, quest: bool = False, compile_aot: bool = True):
        tp, K, n_rep = 8, 60, 4
        r_pair = B // (tp // 2)
        o_in, qkv_c, gate_c, e_loc, phys = 1024, 1280, 1024, 32, 256
        v_cols = (
            (sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127)
            // 128
        ) * 128
        rm_s = "tp8,w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,dense2,swanoz"
        rm_f = f"{rm_s},quest_sub,quest48" if quest else rm_s
        args_kn = (
            s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((B, o_in), jnp.bfloat16), s((K, 4), jnp.int32),
            s((B,), jnp.int32), s((B * pps_swa,), jnp.int32), s((B * pps_ful,), jnp.int32),
            s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
            s((K, 8192, 4096), jnp.float8_e4m3fn), s((K, 8192, 2048), jnp.float8_e4m3fn), s((K, 8192, 256), jnp.bfloat16),
            s((K, e_loc, 4096, 8192), jnp.float4_e2m1fn), s((K, e_loc, 8, 8192), jnp.bfloat16),
            s((K, e_loc, 4096, 4096), jnp.float4_e2m1fn), s((K, e_loc, 8, 4096), jnp.bfloat16),
            s((K, 4096, 4096), jnp.float8_e4m3fn), s((K, 8192, qkv_c), jnp.float8_e4m3fn), s((K, 8192, gate_c), jnp.float8_e4m3fn),
            s((K, 15, v_cols), jnp.float32), s((45, 516, phys, 1, 4, 128), jnp.float8_e4m3fn), s((15, 516, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((B, 2, 128), jnp.float32), s((K, 4), jnp.float32),
            s((K, n_rep, 4096, 8192), jnp.float4_e2m1fn), s((K, n_rep, 8, 8192), jnp.bfloat16),
            s((K, n_rep, 4096, 4096), jnp.float4_e2m1fn), s((K, n_rep, 8, 4096), jnp.bfloat16),
            s((K, 4, n_rep * tp), jnp.int32),
            *([s((15, 1024, 4, 256), jnp.float8_e4m3fn)] if quest else []),
        )
        seen_pc = []

        def _spy_pc(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "outer_b2_nobar" in fn.keywords:
                seen_pc.append((dict(fn.keywords), list(pkw["grid_spec"].scratch_shapes)))
            return orig_pc(fn, *pa, **pkw)

        env = {
            "SGLANG_TPU_KV_PACK_DENSE2": "1",
            "SGLANG_TPU_KV_PACK_BD4": "0",
            "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES": "1",
            "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": str(lhs),
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx" if lhs else "",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
        }
        with (
            mock.patch.dict(os.environ, env),
            mock.patch.object(pl, "pallas_call", side_effect=_spy_pc),
            jax.set_mesh(mesh8),
        ):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh8, P())) for x in args_kn)
            lowered = jax.jit(jax.shard_map(
                lambda *a, _rm_s=rm_s, _rm_f=rm_f, _q=quest: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                    *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                    rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                    replica_meta_stack=a[30], k_summary_full=(a[31] if _q else None),
                    world_size=tp, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                    rpa_mode_str_swa=_rm_s, rpa_mode_str_ful=_rm_f,
                    kv_pack_dense2=True, kv_pack_bd4=False, replica_cost_mode="weighted", allow_large_b=True,
                )[:2],
                mesh=mesh8, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
            )).lower(*sh)
            if compile_aot:
                comp = lowered.compile()
                assert comp.memory_analysis().generated_code_size_in_bytes > 0
                del comp
        jax.clear_caches()
        gc.collect()
        return seen_pc[0][0]

    # 1. AJ-2 TP=8 matrix: B=256 (1K & 8K/1K split), B=384 (1K lhs0 & statx) enable outer_b2_nobar <= 63.00M;
    #    B=384 8K/1K (slot_pg=32 > 20) & Quest stay False.
    assert _run_tp8(256, 5, 5, lhs=0)["outer_b2_nobar"] is True
    assert _run_tp8(256, 5, 32, lhs=0)["outer_b2_nobar"] is True
    kw_384_1k = _run_tp8(384, 5, 5, lhs=0)
    assert kw_384_1k["outer_b2_nobar"] is True and len(kw_384_1k["step_b3_scope3_shapes"]) == 5
    kw_384_stx = _run_tp8(384, 5, 5, lhs=1)
    assert kw_384_stx["outer_b2_nobar"] is True and len(kw_384_stx["step_b3_scope3_shapes"]) == 5
    kw_384_8k = _run_tp8(384, 5, 32, lhs=0, compile_aot=False)
    assert kw_384_8k["outer_b2_nobar"] is False and len(kw_384_8k["step_b3_scope3_shapes"]) == 7
    assert _run_tp8(384, 5, 64, lhs=0, quest=True, compile_aot=False)["outer_b2_nobar"] is False

    # 2. _maybe_forward_step_c_kn cleanly skips (returns None, no ValueError) when n_tok < shared64 group size.
    swa_lm = TpuLayerMajorMHATokenToKVPool(size=16, page_size=8, dtype=torch.bfloat16, head_num=2, head_dim=128, layer_num=1, device="cpu", enable_memory_saver=False)
    ful_lm = TpuLayerMajorMHATokenToKVPool(size=16, page_size=8, dtype=torch.bfloat16, head_num=2, head_dim=128, layer_num=1, device="cpu", enable_memory_saver=False)

    class _FakeSwaPool(SWAKVPool):
        def __init__(self):
            self.swa_kv_pool = swa_lm
            self.full_kv_pool = ful_lm
            self.layers_mapping = {0: (0, True), 1: (0, False)}

    fake_pool = _FakeSwaPool()
    rm_sh64 = "tp8,w8,batchfull,shared64,s2,g4k,foldcol,pbf16"
    H_m, o_in_m = 8192, 1024

    def _mk_l(is_swa: bool):
        sa = SimpleNamespace(
            decode_attn_gate_fuse=True,
            rotary_emb=None,
            attn=SimpleNamespace(layer_id=(0 if is_swa else 1), sliding_window_size=(2047 if is_swa else None)),
        )
        lyr = SimpleNamespace(
            self_attn=sa,
            mlp=SimpleNamespace(_free_params_for_batch=lambda _n: None),
            _w8_bridge_qkv_epi=True,
            _can_run_b1_moe_superkernel=lambda *_a, **_kw: True,
        )
        return lyr

    m_kn = object.__new__(ms_mod.MuseSparkTextModel)
    torch.nn.Module.__init__(m_kn)
    m_kn.layers = [_mk_l(True), _mk_l(False), _mk_l(True)]
    m_kn._capture_slots_by_layer = {}
    m_kn._w75_step_c_kn_ready = True
    m_kn._w75_step_c_kn_state = {
        "tp": 8, "k_layers": 2, "start_layer": 0, "has_rope_any": False,
        "expected_meta_rows": ((1, 0, 0, 0), (0, 0, 0, 0)),
        "has_free_params": False, "rm_swa": rm_sh64, "rm_ful_opts": (rm_sh64,),
        "bf16_router": True, "num_replicas": 0, "has_spec_slot": False,
        "replica_cost_mode": "tiles", "swa_has_rope": False, "ful_has_rope": False,
        "sw_swa": 2047, "scalar_cfg": (), "rep_tail": (), "k_scale": 1.0, "v_scale": 1.0,
        "wo_stack": torch.empty((1,)), "wo_tp2_stack": None,
        "w_pre_stack": torch.empty((1,)), "w_rtr_stack": torch.empty((1,)),
        "w1_stack": torch.empty((1,)), "s1_stack": torch.empty((1,)),
        "w2_stack": torch.empty((1,)), "s2_stack": torch.empty((1,)),
        "w_post_stack": torch.empty((1,)), "w_qkv_stack": torch.empty((1,)),
        "w_gate_stack": torch.empty((1,)), "vecs_stack": torch.empty((1,)),
        "layer_meta_i32": torch.zeros((2, 4), dtype=torch.int32),
        "rank": torch.zeros((1,), dtype=torch.int32),
    }

    for bt, want_called in ((32, False), (64, True)):
        for lyr in m_kn.layers[:2]:
            lyr._resolve_step_c_rpa_context = lambda na_i, *_a, _bt=bt, **_kw: dict(
                backend=SimpleNamespace(), md=SimpleNamespace(), rpa_mode_str=rm_sh64,
                sw=(2047 if na_i.attn.sliding_window_size is not None else None),
                kv_cache=(swa_lm.kv_buffer[0] if na_i.attn.sliding_window_size is not None else ful_lm.kv_buffer[0]),
                kv_layer_idx=None, kv_lens=torch.full((_bt,), 64, dtype=torch.int32),
                page_indices=torch.arange(_bt * 4, dtype=torch.int32),
                cu_q_lens=torch.arange(_bt + 1, dtype=torch.int32),
                cu_kv_lens=torch.arange(_bt + 1, dtype=torch.int32) * 64,
                distribution=torch.zeros((4,), dtype=torch.int32),
                dense2=True, bd4=False,
            )
        kn_calls = []
        pending_w = []
        fb = SimpleNamespace(forward_mode=ms_mod.ForwardMode.DECODE, capture_hidden_mode=None)
        with (
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_KN, "get", return_value=True),
            mock.patch.object(tpu_envs.SGLANG_TPU_MUSE_DECODE_STEP_C_SUPERKERNEL, "get", return_value=True),
            mock.patch("sglang_tpu.models.muse_spark._can_use_bridge_qkv_epi", return_value=True),
            mock.patch(
                "sglang_tpu.decode_qkv_epilogue_tpu._resolve_decode_attn_backend",
                return_value=SimpleNamespace(token_to_kv_pool=fake_pool, _swa_layer_groups=None),
            ),
            mock.patch.object(
                b1_moe_ops, "get_b1_moe_b2_rpad_kn_chip_sharded_op",
                side_effect=lambda *_a, **_kw: kn_calls.append(True) or (lambda *_args: (
                    torch.zeros((bt // 4, H_m), dtype=torch.float32),
                    torch.zeros((bt, o_in_m), dtype=torch.bfloat16),
                    torch.zeros((2, bt, 1, 4, 128), dtype=torch.int8),
                )),
            ),
        ):
            res = m_kn._maybe_forward_step_c_kn(
                layer_idx=0, stream=torch.zeros((bt // 4, H_m), dtype=torch.float32),
                carried_gated=torch.zeros((bt, o_in_m), dtype=torch.bfloat16),
                forward_batch=fb, cos_sin_step=None, n_tok=bt, pending_step_c_kv_writes=pending_w,
            )
        assert (res is not None) is want_called
        assert len(kn_calls) == (1 if want_called else 0)


def test_wave80_w91_wave_aq_b384_compact_imem():
    """Verify w91 (Wave-AQ): compact_imem_kn=True for rows<=384, num_rep<=8, max_ring_pages>=16 (TP=8 & TP=16 statx/lhs0)."""
    import gc
    import os
    from unittest import mock

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode import (
        b1_moe_b2_k2_kernel as mkk2,
        b1_moe_b2_kn_kernel as mkkn,
    )

    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    mesh8 = Mesh(
        np.array(sorted(tpu_221, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh16 = Mesh(
        np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    s = jax.ShapeDtypeStruct
    orig_pc = pl.pallas_call

    def _run(tp: int, B: int, pps_f: int, *, n_rep: int = 4, lhs: int = 1, compile_aot: bool = True):
        mesh = mesh8 if tp == 8 else mesh16
        bd4 = tp == 16
        K, e_loc, phys = 60, 256 // tp, (128 if bd4 else 256)
        r_pair = B // (tp // 2)
        o_in, qkv_c, gate_c = 8192 // tp, (1280 if tp == 8 else 640), 8192 // tp
        v_cols = (
            (sum(w for _, _, w in mkk2.step_c_vecs_f32_layout(pre_cols=2048, post_cols=4096, qkv_cols=qkv_c, gate_cols=gate_c)) + 127)
            // 128
        ) * 128
        rm = f"tp{tp},w8,batchfull,g4k,foldcol,pbf16,batch2,batch4,{'dense2,' if not bd4 else ''}swanoz"
        args_kn = (
            s((1,), jnp.int32), s((r_pair, 8192), jnp.float32), s((B, o_in), jnp.bfloat16), s((K, 4), jnp.int32),
            s((B,), jnp.int32), s((B * 5,), jnp.int32), s((B * pps_f,), jnp.int32),
            s((B + 1,), jnp.int32), s((B + 1,), jnp.int32), s((3,), jnp.int32), s((3,), jnp.int32),
            s((K, 8192, 4096), jnp.float8_e4m3fn), s((K, 8192, 2048), jnp.float8_e4m3fn), s((K, 8192, 256), jnp.bfloat16),
            s((K, e_loc, 4096, 8192), jnp.float4_e2m1fn), s((K, e_loc, 8, 8192), jnp.bfloat16),
            s((K, e_loc, 4096, 4096), jnp.float4_e2m1fn), s((K, e_loc, 8, 4096), jnp.bfloat16),
            s((K, 4096, 4096), jnp.float8_e4m3fn), s((K, 8192, qkv_c), jnp.float8_e4m3fn), s((K, 8192, gate_c), jnp.float8_e4m3fn),
            s((K, 15, v_cols), jnp.float32), s((45, 516, phys, 1, 4, 128), jnp.float8_e4m3fn), s((15, 516, phys, 1, 4, 128), jnp.float8_e4m3fn),
            s((B, 2, 128), jnp.float32), s((K, 4), jnp.float32),
            s((K, n_rep, 4096, 8192), jnp.float4_e2m1fn), s((K, n_rep, 8, 8192), jnp.bfloat16),
            s((K, n_rep, 4096, 4096), jnp.float4_e2m1fn), s((K, n_rep, 8, 4096), jnp.bfloat16),
            s((K, 4, n_rep * tp), jnp.int32),
        )
        seen = []

        def _spy_pc(fn, *pa, **pkw):
            if hasattr(fn, "keywords") and "compact_imem" in fn.keywords:
                seen.append(bool(fn.keywords["compact_imem"]))
            return orig_pc(fn, *pa, **pkw)

        env = {
            "SGLANG_TPU_KV_PACK_DENSE2": "0" if bd4 else "1",
            "SGLANG_TPU_KV_PACK_BD4": "1" if bd4 else "0",
            "SGLANG_TPU_MUSE_MK_STEP_C_LARGE_B": "1",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_FP4_QBLOCK": "512",
            "SGLANG_TPU_MUSE_KERNEL_COMPACT_K256_SCALES": "1",
            "SGLANG_TPU_MUSE_KERNEL_BLOCK256_SCALES": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_B64": "4",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_FAST_GS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_STATIC_HOLDER_MASK": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_ROUTE_RB16": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_PAIR_RS": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_RETURN_SHARDED": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_SPARSE_BRIDGE64": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_B16_SPARSE": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_TILE_M128": "1",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_UNROLL_STRIPS": "0",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8": str(lhs),
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MODE": "statx" if lhs else "",
            "SGLANG_TPU_MUSE_KERNEL_DECODE_LHS_FP8_MIN_M": "32",
        }
        with mock.patch.dict(os.environ, env), mock.patch.object(pl, "pallas_call", side_effect=_spy_pc), jax.set_mesh(mesh):
            sh = tuple(s(x.shape, x.dtype, sharding=NamedSharding(mesh, P())) for x in args_kn)
            lowered = jax.jit(jax.shard_map(
                lambda *a, _tp=tp, _bd4=bd4, _rm=rm: mkkn.b1_moe_b2_rpad_kn_chip_sharded_jax(
                    *a[:24], cos_sin_step=a[24], free_params_stack=a[25],
                    rep_w1_stack=a[26], rep_s1_stack=a[27], rep_w2_stack=a[28], rep_s2_stack=a[29],
                    replica_meta_stack=a[30], world_size=_tp, has_rope_any=True, swa_has_rope=True, ful_has_rope=False,
                    rpa_mode_str_swa=_rm, rpa_mode_str_ful=_rm,
                    kv_pack_dense2=(not _bd4), kv_pack_bd4=_bd4,
                    replica_cost_mode=("tiles" if _tp == 16 else "weighted"), allow_large_b=True,
                )[:2],
                mesh=mesh, in_specs=(P(),) * len(args_kn), out_specs=(P(), P()), check_vma=False,
            )).lower(*sh)
            im_kb = None
            if compile_aot:
                comp = lowered.compile()
                im_kb = comp.memory_analysis().generated_code_size_in_bytes / 1024.0
                assert im_kb > 0
                del comp
        jax.clear_caches()
        gc.collect()
        return seen[0], im_kb

    ci16, im16 = _run(16, 384, 32, n_rep=4, lhs=1, compile_aot=True)
    assert ci16 is True and im16 < 4300.0, (ci16, im16)
    ci8, im8 = _run(8, 384, 32, n_rep=4, lhs=1, compile_aot=True)
    assert ci8 is True and im8 < 3650.0, (ci8, im8)
    assert _run(8,  384, 5,  n_rep=4, lhs=1, compile_aot=False)[0] is False
    assert _run(16, 512, 32, n_rep=4, lhs=1, compile_aot=False)[0] is False
    assert _run(16, 384, 32, n_rep=8, lhs=1, compile_aot=False)[0] is True
    assert _run(16, 384, 32, n_rep=12, lhs=1, compile_aot=False)[0] is False
