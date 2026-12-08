"""Unit tests for Wave-23 fused L0 decode-edge optimizations (`embed_l0_rpad_kernel.py`)."""

import ast
from pathlib import Path

import numpy as np


def test_dec_edge_embed_l0_rpad_module_invariants():
    """Verify pep563=False, zero raw os.environ, and valid AST on embed_l0_rpad_kernel.py."""
    kernel_path = (
        Path(__file__).resolve().parents[5]
        / "sglang_tpu"
        / "muse_megakernel"
        / "decode"
        / "embed_l0_rpad_kernel.py"
    )
    src = kernel_path.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(kernel_path))
    has_future_annotations = any(
        isinstance(node, ast.ImportFrom)
        and node.module == "__future__"
        and any(alias.name == "annotations" for alias in node.names)
        for node in ast.walk(tree)
    )
    assert not has_future_annotations, "Pallas/JAX kernel module must keep pep563=False"
    assert "os.environ" not in src


def test_dec_edge_embed_l0_rpad_interpret_extended_shapes():
    """Verify pipelined 16-row lookup (`tail_len=4`, `any_hit=False`) & half-col XOR=1 Scope 1 under on_wait+races+nan."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpad
    from sglang_tpu.kernels import decode_collective_bridges_w8 as dcb8
    from sglang_tpu.muse_megakernel.decode.embed_l0_rpad_kernel import (
        embed_l0_rpad_chip_sharded_jax,
        embed_l0_rpad_replicated_b16_jax,
    )

    cpu_devs = jax.devices("cpu")
    if len(cpu_devs) < 8:
        return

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

    for B, is_rep, v_shard, cluster_tail in (
        (128, False, 20, False),  # r_pair=32 path + tail_len=4 + empty-hit 16-row groups
        (384, False, 20, False),  # r_pair=96 B=384 path + tail_len=4 + empty-hit groups
        (8, True, 20, True),      # replicated B=8 + tail_len=4 + sparse-rank any_hit=False
        (16, True, 20, True),     # replicated B=16 + tail_len=4 + sparse-rank any_hit=False
    ):
        rng = np.random.default_rng(20262300 + B + v_shard)
        if cluster_tail:
            # Force all tokens onto ranks 0 & 7 (tail rows included) so ranks 1..6 test any_hit=False.
            ids_np = np.where(
                np.arange(B) % 2 == 0,
                rng.integers(v_shard - 4, v_shard, size=(B,)),
                7 * v_shard + rng.integers(v_shard - 4, v_shard, size=(B,)),
            ).astype(np.int32)
        else:
            ids_np = rng.integers(0, ws * v_shard, size=(B,), dtype=np.int32)
            # Zero out tokens in rows 16..31 belonging to rank 3 to exercise mixed hit/miss groups.
            ids_np[16:32] = rng.integers(0, 2 * v_shard, size=(16,), dtype=np.int32)
            ids_np[0] = v_shard - 1
            ids_np[1] = 3 * v_shard + (v_shard - 4)
            ids_np[2] = 7 * v_shard + (v_shard - 1)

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
        kv_c = jnp.asarray(
            rng.standard_normal((B * 2, 256, 1, 4, 128)) * 0.05,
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
                inv1 = jax.lax.rsqrt(
                    jnp.mean(st_r * st_r, axis=-1, keepdims=True) + 1e-5
                )
                ain = ((st_r * inv1) * gain[None, :]).astype(jnp.bfloat16)
            else:
                st_r, ain = dcb8.decode_vocab_embed_chip_sharded_jax(
                    ids, emb, gain, world_size=ws, embed_eps=1e-5, l0_eps=1e-5,
                    l0_scale_input=False, interpret=ip,
                )
            qkv_r = (
                jnp.matmul(ain.astype(jnp.float32), wq.astype(jnp.float32))
                * sq[None, :]
            ).astype(jnp.bfloat16)
            g_r = (
                jnp.matmul(ain.astype(jnp.float32), wg.astype(jnp.float32))
                * sg[None, :]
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
                mode_str=rmode, kv_pack_dense2=True, gate=g_r, out_norm_eps=1e-5,
                fused_out_pack=2, prepared_inputs=True, interpret=True,
            )
            return st_r, out_r, kv_e

        def _fus(ids, emb, gain, wq, sq, wg, sg, kvc, kl, pi, cq, ckv, dt, csin):
            fn = (
                embed_l0_rpad_replicated_b16_jax
                if is_rep
                else embed_l0_rpad_chip_sharded_jax
            )
            return fn(
                ids, emb, gain, wq, sq, wg, sg, kvc, kl, pi, cq, ckv, dt, csin,
                world_size=ws, embed_eps=1e-5, l0_eps=1e-5, l0_scale_input=False,
                qkv_norm_eps=1e-5, query_scale=1.0, k_scale=1.0, v_scale=1.0,
                rpa_sm_scale=0.125, rpa_sliding_window=2048, rpa_k_scale=1.0,
                rpa_v_scale=1.0, rpa_out_norm_eps=1e-5, rpa_mode_str=rmode,
                kv_pack_dense2=True, kv_pack_bd4=False, skip_kv_write=True,
                interpret=ip,
            )

        out_sp = (P() if is_rep else P("model", None), P(), P())
        args = (
            ids_j, emb_bf16, l0_gain, w_qkv, s_qkv, w_gate, s_gate,
            kv_c, kvl, pidx, cuq, cukv, dist, cs,
        )
        r_st, r_g, r_kv = jax.jit(
            jax.shard_map(
                _ref, mesh=mesh_cpu, in_specs=in_sp, out_specs=out_sp, check_vma=False
            )
        )(*args)
        f_st, f_g, f_kv = jax.jit(
            jax.shard_map(
                _fus, mesh=mesh_cpu, in_specs=in_sp, out_specs=out_sp, check_vma=False
            )
        )(*args)
        assert (
            np.max(np.abs(np.asarray(r_st, np.float32) - np.asarray(f_st, np.float32)))
            == 0.0
        )
        rf = np.asarray(r_g, np.float64).ravel()
        ff = np.asarray(f_g, np.float64).ravel()
        g_cos = float(np.dot(rf, ff) / (np.linalg.norm(rf) * np.linalg.norm(ff) + 1e-30))
        assert g_cos > 0.99999, f"Fused L0 gated_cos={g_cos} for B={B}, rep={is_rep}"
        assert np.array_equal(
            np.asarray(r_kv).view(np.uint8), np.asarray(f_kv).view(np.uint8)
        )


def test_dec_edge_embed_l0_rpad_full_b_grid_tpu7x_aot():
    """Compile real Muse Spark hidden=8192 shapes across TP=8 (2x2x1) and TP=16 (2x2x2) B=8..256."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode.embed_l0_rpad_kernel import (
        embed_l0_rpad_chip_sharded_jax,
        embed_l0_rpad_replicated_b16_jax,
    )

    tpu_221 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu").devices
    tpu_222 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu").devices
    mesh8 = Mesh(
        np.array(sorted(tpu_221, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )
    mesh16 = Mesh(
        np.array(sorted(tpu_222, key=lambda d: (d.coords[2], d.coords[1], d.coords[0], d.core_on_chip))),
        ("model",),
    )

    hidden = 8192
    for ws, mesh, v_sh, cases in (
        (
            8,
            mesh8,
            25256,
            (
                (8, True, False, False, "w8,s4,c2048,coal,noz,pbf16,batchfull,b4"),
                (16, True, True, False, "w8,s4,c2048,coal,noz,pbf16,batchfull,b4"),
                (64, False, True, False, "w8,s4,c2048,coal,noz,pbf16,batchfull,b4"),
                (128, False, True, False, "w8,s4,c2048,coal,noz,pbf16,batchfull,b4"),
                (256, False, True, False, "w8,s3,c2048,coal,noz,pbf16,batchfull,b2"),
                (256, False, False, False, "w8,s2,c2048,coal,noz,pbf16,batchfull,b2"),
                (384, False, True, False, "w8,s2,c2048,coal,noz,pbf16,batchfull,b2"),
                (384, False, False, False, "w8,s2,c2048,coal,noz,pbf16,batchfull,b2"),
            ),
        ),
        (
            16,
            mesh16,
            12628,
            (
                (8, True, True, False, "w8,s4,c2048,coal,noz,pbf16,batchfull,b4"),
                (16, True, True, False, "w8,s4,c2048,coal,noz,pbf16,batchfull,b4"),
                (64, False, True, False, "w8,s4,c2048,coal,noz,pbf16,batchfull,b4"),
                (128, False, True, False, "w8,s4,c2048,coal,noz,pbf16,batchfull,b4"),
                (256, False, False, True, "w8,s3,c2048,coal,noz,pbf16,batchfull,b2"),
                (384, False, False, True, "w8,s2,c2048,coal,noz,pbf16,batchfull,b2"),
                (384, False, False, False, "w8,s2,c2048,coal,noz,pbf16,batchfull,b2"),
            ),
        ),
    ):
        qkv_c = 1280 if ws == 8 else 640
        gate_c = 1024 if ws == 8 else 512
        for B, is_rep, d2, bd4, rmode in cases:
            phys = 128 if bd4 else (256 if d2 else 512)
            shapes = (
                jax.ShapeDtypeStruct((B,), jnp.int32),
                jax.ShapeDtypeStruct((v_sh, hidden), jnp.bfloat16),
                jax.ShapeDtypeStruct((hidden,), jnp.float32),
                jax.ShapeDtypeStruct((hidden, qkv_c), jnp.float8_e4m3fn),
                jax.ShapeDtypeStruct((qkv_c,), jnp.float32),
                jax.ShapeDtypeStruct((hidden, gate_c), jnp.float8_e4m3fn),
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
            fn = (
                embed_l0_rpad_replicated_b16_jax
                if is_rep
                else embed_l0_rpad_chip_sharded_jax
            )
            sm = jax.jit(
                jax.shard_map(
                    lambda *a, _fn=fn, _ws=ws, _rm=rmode, _d2=d2, _bd4=bd4: _fn(
                        *a[:14], layer_idx=a[14], world_size=_ws,
                        rpa_sliding_window=2049, rpa_mode_str=_rm,
                        kv_pack_dense2=_d2, kv_pack_bd4=_bd4, skip_kv_write=True,
                    ),
                    mesh=mesh, in_specs=(P(),) * len(shapes), out_specs=(P(), P(), P()),
                    check_vma=False,
                )
            )
            assert (
                sm.trace(*shapes).lower(lowering_platforms=("tpu",)).compile()
                is not None
            )


def test_dec_edge_w2_tp16_b64_r8_half_xor1_interpret():
    """Verify world_size=16 B=64 (r_pair=8 half-col XOR=1 via emb_3d_buf, tail_len=4) under on_wait+races+nan."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.attention.pallas import rpa_v3_decode_fast as rpad
    from sglang_tpu.kernels import decode_collective_bridges_w8 as dcb8
    from sglang_tpu.muse_megakernel.decode.embed_l0_rpad_kernel import (
        embed_l0_rpad_chip_sharded_jax,
    )

    cpu_devs = jax.devices("cpu")
    if len(cpu_devs) < 16:
        return

    mesh_cpu = Mesh(np.array(cpu_devs[:16]), ("model",))
    ip = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )
    ws, hidden, B, v_shard = 16, 1024, 64, 20
    qkv_c, gate_c = 640, 512
    in_sp = (
        P(), P("model", None), P(), P("model", None), P(), P("model", None), P(),
        P(), P(), P(), P(), P(), P(), P(),
    )
    rmode = "w8,s2,c2048,coal,noz,pbf16,batchfull,b2"

    rng = np.random.default_rng(20262464)
    ids_np = rng.integers(0, ws * v_shard, size=(B,), dtype=np.int32)
    ids_np[0] = v_shard - 1
    ids_np[1] = 7 * v_shard + (v_shard - 4)
    ids_np[2] = 15 * v_shard + (v_shard - 1)

    emb_bf16 = jnp.asarray(
        rng.standard_normal((ws * v_shard, hidden)) * 0.1, dtype=jnp.bfloat16
    )
    l0_gain = jnp.asarray(rng.uniform(0.8, 1.2, (hidden,)), dtype=jnp.float32)
    w_qkv = jnp.asarray(
        rng.standard_normal((ws * hidden, qkv_c)) * 0.05, dtype=jnp.float8_e4m3fn
    )
    s_qkv = jnp.full((qkv_c,), 0.02, dtype=jnp.float32)
    w_gate = jnp.asarray(
        rng.standard_normal((ws * hidden, gate_c)) * 0.05, dtype=jnp.float8_e4m3fn
    )
    s_gate = jnp.full((gate_c,), 0.02, dtype=jnp.float32)
    cs = jnp.asarray(rng.standard_normal((B, 2, 128)) * 0.5, dtype=jnp.float32)
    kv_c = jnp.asarray(
        rng.standard_normal((B * 2, 256, 1, 4, 128)) * 0.05,
        dtype=jnp.float8_e4m3fn,
    )
    kvl = jnp.full((B,), 64, dtype=jnp.int32)
    pidx = jnp.arange(B * 2, dtype=jnp.int32)
    cuq = jnp.arange(B + 1, dtype=jnp.int32)
    cukv = jnp.arange(B + 1, dtype=jnp.int32) * 64
    dist = jnp.asarray([B, B, B], dtype=jnp.int32)
    ids_j = jnp.asarray(ids_np, dtype=jnp.int32)

    def _ref(ids, emb, gain, wq, sq, wg, sg, kvc, kl, pi, cq, ckv, dt, csin):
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
            q_e[:, :8, :].reshape(1, B, 4, 2, 128),
            kv_e, None, kvc, kl, pi, cq, ckv, dt,
            sm_scale=0.125, sliding_window=2048, k_scale=1.0, v_scale=1.0,
            mode_str=rmode, kv_pack_dense2=True, gate=g_r, out_norm_eps=1e-5,
            fused_out_pack=2, prepared_inputs=True, interpret=True,
        )
        return st_r, out_r, kv_e

    def _fus(ids, emb, gain, wq, sq, wg, sg, kvc, kl, pi, cq, ckv, dt, csin):
        return embed_l0_rpad_chip_sharded_jax(
            ids, emb, gain, wq, sq, wg, sg, kvc, kl, pi, cq, ckv, dt, csin,
            world_size=ws, embed_eps=1e-5, l0_eps=1e-5, l0_scale_input=False,
            qkv_norm_eps=1e-5, query_scale=1.0, k_scale=1.0, v_scale=1.0,
            rpa_sm_scale=0.125, rpa_sliding_window=2048, rpa_k_scale=1.0,
            rpa_v_scale=1.0, rpa_out_norm_eps=1e-5, rpa_mode_str=rmode,
            kv_pack_dense2=True, kv_pack_bd4=False, skip_kv_write=True,
            interpret=ip,
        )

    out_sp = (P("model", None), P(), P())
    args = (
        ids_j, emb_bf16, l0_gain, w_qkv, s_qkv, w_gate, s_gate,
        kv_c, kvl, pidx, cuq, cukv, dist, cs,
    )
    r_st, r_g, r_kv = jax.jit(
        jax.shard_map(_ref, mesh=mesh_cpu, in_specs=in_sp, out_specs=out_sp, check_vma=False)
    )(*args)
    f_st, f_g, f_kv = jax.jit(
        jax.shard_map(_fus, mesh=mesh_cpu, in_specs=in_sp, out_specs=out_sp, check_vma=False)
    )(*args)
    assert np.max(np.abs(np.asarray(r_st, np.float32) - np.asarray(f_st, np.float32))) == 0.0
    rf = np.asarray(r_g, np.float64).ravel()
    ff = np.asarray(f_g, np.float64).ravel()
    g_cos = float(np.dot(rf, ff) / (np.linalg.norm(rf) * np.linalg.norm(ff) + 1e-30))
    assert g_cos > 0.99999, f"Fused TP=16 B=64 gated_cos={g_cos}"
    assert np.array_equal(np.asarray(r_kv).view(np.uint8), np.asarray(f_kv).view(np.uint8))


def test_w28_w8_tp16_r8_ici_pipe_and_edge_aot():
    """Verify TP=16 r_pair=8 ICI-pipelined packing Interpret parity + TP=8/16 edge AOT IMEM."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.kernels import decode_collective_bridges_w8 as dcb8
    from sglang_tpu.muse_megakernel.decode.embed_l0_rpad_kernel import (
        embed_l0_rpad_chip_sharded_jax,
        embed_l0_rpad_replicated_b16_jax,
    )

    devs = jax.devices("cpu")
    if len(devs) < 16:
        return

    ip = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )
    in_sp = (
        P(), P("model", None), P(), P("model", None), P(), P("model", None), P(),
        P(), P(), P(), P(), P(), P(), P(),
    )

    # 1. Eager Interpret parity for r_pair=8, r_pair=16 (cpre_split), and replicated_b16.
    for ws, B, is_rep, bd4, qkv_c, gate_c, rmode in (
        (8, 32, False, False, 1280, 1024, "w8,c1024,batchfull,dyn4k"),
        (8, 64, False, False, 1280, 1024, "w8,c1024,batchfull,dyn4k"),
        (16, 16, True, True, 640, 512, "tp16"),
        (16, 64, False, True, 640, 512, "tp16"),
        (16, 128, False, True, 640, 512, "tp16"),
    ):
        mesh_cpu = Mesh(np.array(devs[:ws]), ("model",))
        hidden, v_shard = 1024, 20
        rng = np.random.default_rng(20262800 + ws + B)
        ids_np = rng.integers(0, ws * v_shard, size=(B,), dtype=np.int32)
        ids_np[0] = v_shard - 1
        ids_np[1] = (ws - 1) * v_shard + (v_shard - 3)
        emb_bf16 = jnp.asarray(
            rng.standard_normal((ws * v_shard, hidden)) * 0.1, dtype=jnp.bfloat16
        )
        l0_gain = jnp.asarray(rng.uniform(0.8, 1.2, (hidden,)), dtype=jnp.float32)
        w_qkv = jnp.asarray(
            rng.standard_normal((ws * hidden, qkv_c)) * 0.05, dtype=jnp.float8_e4m3fn
        )
        s_qkv = jnp.full((qkv_c,), 0.02, dtype=jnp.float32)
        w_gate = jnp.asarray(
            rng.standard_normal((ws * hidden, gate_c)) * 0.05, dtype=jnp.float8_e4m3fn
        )
        s_gate = jnp.full((gate_c,), 0.02, dtype=jnp.float32)
        cs = jnp.asarray(rng.standard_normal((B, 2, 128)) * 0.5, dtype=jnp.float32)
        phys = 128 if bd4 else 512
        kv_c = jnp.asarray(
            rng.standard_normal((B * 4, phys, 1, 4, 128)) * 0.05,
            dtype=jnp.float8_e4m3fn,
        )
        kvl = jnp.full((B,), 64, dtype=jnp.int32)
        pidx = jnp.arange(B * 4, dtype=jnp.int32)
        cuq = jnp.arange(B + 1, dtype=jnp.int32)
        cukv = jnp.arange(B + 1, dtype=jnp.int32) * 64
        dist = jnp.asarray([B, B, B], dtype=jnp.int32)
        ids_j = jnp.asarray(ids_np, dtype=jnp.int32)
        args = (
            ids_j, emb_bf16, l0_gain, w_qkv, s_qkv, w_gate, s_gate,
            kv_c, kvl, pidx, cuq, cukv, dist, cs,
        )
        fn = embed_l0_rpad_replicated_b16_jax if is_rep else embed_l0_rpad_chip_sharded_jax
        out_sp = (P(), P(), P()) if is_rep else (P("model", None), P(), P())

        def _fus(ids, emb, gain, wq, sq, wg, sg, kvc, kl, pi, cq, ckv, dt, csin):
            return fn(
                ids, emb, gain, wq, sq, wg, sg, kvc, kl, pi, cq, ckv, dt, csin,
                world_size=ws, embed_eps=1e-5, l0_eps=1e-5, l0_scale_input=False,
                qkv_norm_eps=1e-5, query_scale=1.0, k_scale=1.0, v_scale=1.0,
                rpa_sm_scale=0.125, rpa_sliding_window=2049, rpa_k_scale=1.0,
                rpa_v_scale=1.0, rpa_out_norm_eps=1e-5, rpa_mode_str=rmode,
                kv_pack_dense2=False, kv_pack_bd4=bd4, skip_kv_write=True,
                interpret=ip,
            )

        def _ref_s1(ids, emb, gain, wq, sq, wg, sg, kvc, kl, pi, cq, ckv, dt, csin):
            if is_rep:
                return dcb8.decode_vocab_embed_norm_jax(
                    ids, emb, world_size=ws, norm_eps=1e-5, interpret=ip
                )
            st_r, _ = dcb8.decode_vocab_embed_chip_sharded_jax(
                ids, emb, gain, world_size=ws, embed_eps=1e-5, l0_eps=1e-5,
                l0_scale_input=False, interpret=ip,
            )
            return st_r

        f_st, f_g, f_kv = jax.jit(
            jax.shard_map(_fus, mesh=mesh_cpu, in_specs=in_sp, out_specs=out_sp, check_vma=False)
        )(*args)
        r_st = jax.jit(
            jax.shard_map(_ref_s1, mesh=mesh_cpu, in_specs=in_sp, out_specs=out_sp[0], check_vma=False)
        )(*args)
        assert np.max(np.abs(np.asarray(r_st, np.float32) - np.asarray(f_st, np.float32))) == 0.0
        assert np.all(np.isfinite(np.asarray(f_g, np.float32)))
        assert np.all(np.isfinite(np.asarray(f_kv, np.float32)))

    # 2. Offline TPU7x AOT checks across TP=8 and TP=16 edge shapes (<= 3.3 MB IMEM).
    topo8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu")
    topo16 = topologies.get_topology_desc("tpu7x:2x2x2", platform="tpu")
    for ws, topo, B, is_rep, d2, bd4, qkv_c, gate_c, rmode in (
        (8, topo8, 32, False, False, False, 1280, 1024, "w8,c1024,batchfull,dyn4k"),
        (8, topo8, 32, False, True, False, 1280, 1024, "w8,c1024,batchfull,dyn4k"),
        (8, topo8, 64, False, False, False, 1280, 1024, "w8,c1024,batchfull,dyn4k"),
        (16, topo16, 16, True, False, True, 640, 512, "tp16"),
        (16, topo16, 64, False, False, False, 640, 512, "tp16"),
        (16, topo16, 64, False, False, True, 640, 512, "tp16"),
        (16, topo16, 128, False, False, True, 640, 512, "tp16"),
        (16, topo16, 256, False, False, True, 640, 512, "tp16"),
    ):
        mesh = Mesh(np.array(topo.devices), ("model",))
        hidden, v_shard, phys = 8192, 32, (128 if bd4 else (256 if d2 else 512))
        fn = embed_l0_rpad_replicated_b16_jax if is_rep else embed_l0_rpad_chip_sharded_jax
        out_sp = (P(), P(), P()) if is_rep else (P("model", None), P(), P())
        shapes = (
            jax.ShapeDtypeStruct((B,), jnp.int32),
            jax.ShapeDtypeStruct((ws * v_shard, hidden), jnp.bfloat16),
            jax.ShapeDtypeStruct((hidden,), jnp.float32),
            jax.ShapeDtypeStruct((ws * hidden, qkv_c), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((qkv_c,), jnp.float32),
            jax.ShapeDtypeStruct((ws * hidden, gate_c), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((gate_c,), jnp.float32),
            jax.ShapeDtypeStruct((B * 4, phys, 1, 4, 128), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((B,), jnp.int32),
            jax.ShapeDtypeStruct((B * 4,), jnp.int32),
            jax.ShapeDtypeStruct((B + 1,), jnp.int32),
            jax.ShapeDtypeStruct((B + 1,), jnp.int32),
            jax.ShapeDtypeStruct((3,), jnp.int32),
            jax.ShapeDtypeStruct((B, 2, 128), jnp.float32),
        )
        with jax.set_mesh(mesh):
            comp = jax.jit(
                jax.shard_map(
                    lambda *xs: fn(
                        *xs[:-1], cos_sin_step=xs[-1], world_size=ws,
                        rpa_sliding_window=2049, rpa_mode_str=rmode,
                        kv_pack_dense2=d2, kv_pack_bd4=bd4, skip_kv_write=True,
                    ),
                    mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False,
                )
            ).lower(*shapes).compile(compiler_options={})
        ma = comp.memory_analysis()
        imem_kb = getattr(ma, "generated_code_size_in_bytes", 0) / 1024.0
        assert 0.0 < imem_kb < 3300.0, f"Unexpected IMEM {imem_kb:.1f}KB for ws={ws} B={B}"


def test_w30_tp8_b512_l0_edge():
    """Verify AN-3 TP=8 B=512 fused L0 Interpret parity and TPU7x 2x2x1 AOT IMEM."""
    import jax
    from jax import lax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.muse_megakernel.decode.embed_l0_rpad_kernel import (
        embed_l0_rpad_chip_sharded_jax,
    )

    devs = jax.devices("cpu")
    if len(devs) >= 8:
        ws, B, hidden, v_shard, phys = 8, 512, 1024, 20, 256
        mesh_cpu = Mesh(np.array(devs[:ws]), ("model",))
        ip = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            uninitialized_memory="nan",
        )
        in_sp = (
            P(), P("model", None), P(), P("model", None), P(), P("model", None), P(),
            P(), P(), P(), P(), P(), P(), P(),
        )
        out_sp = (P("model", None), P(), P())
        rng = np.random.default_rng(20263001)
        ids_np = rng.integers(0, ws * v_shard, size=(B,), dtype=np.int32)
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
        kv_c = jnp.asarray(
            rng.standard_normal((B * 4, phys, 1, 4, 128)) * 0.05,
            dtype=jnp.float8_e4m3fn,
        )
        kvl = jnp.full((B,), 64, dtype=jnp.int32)
        pidx = jnp.arange(B * 4, dtype=jnp.int32)
        cuq = jnp.arange(B + 1, dtype=jnp.int32)
        cukv = jnp.arange(B + 1, dtype=jnp.int32) * 64
        dist = jnp.asarray([B, B, B], dtype=jnp.int32)
        ids_j = jnp.asarray(ids_np, dtype=jnp.int32)
        args = (
            ids_j, emb_bf16, l0_gain, w_qkv, s_qkv, w_gate, s_gate,
            kv_c, kvl, pidx, cuq, cukv, dist, cs,
        )

        def _fus(ids, emb, gain, wq, sq, wg, sg, kvc, kl, pi, cq, ckv, dt, csin):
            return embed_l0_rpad_chip_sharded_jax(
                ids, emb, gain, wq, sq, wg, sg, kvc, kl, pi, cq, ckv, dt, csin,
                world_size=ws, embed_eps=1e-5, l0_eps=1e-5, l0_scale_input=False,
                qkv_norm_eps=1e-5, query_scale=1.0, k_scale=1.0, v_scale=1.0,
                rpa_sm_scale=0.125, rpa_sliding_window=2049,
                rpa_mode_str="w8,batchfull,g4k,foldcol,pbf16,batch2,swanoz",
                kv_pack_dense2=True, kv_pack_bd4=False, skip_kv_write=True,
                interpret=ip,
            )

        def _ref(i, e):
            x = e[i].astype(jnp.float32)
            return (
                x * lax.rsqrt(jnp.mean(x * x, axis=-1, keepdims=True) + jnp.float32(1e-5))
            ).astype(jnp.bfloat16).astype(jnp.float32)

        with jax.set_mesh(mesh_cpu):
            f_st, f_g, f_kv = jax.jit(
                jax.shard_map(_fus, mesh=mesh_cpu, in_specs=in_sp, out_specs=out_sp, check_vma=False)
            )(*args)
        st_ref = np.asarray(jax.jit(_ref)(ids_j, emb_bf16), np.float32)
        st_np = np.asarray(f_st, np.float32).reshape(4, 2, 128, hidden)
        assert np.max(np.abs(st_np[:, 0] - st_np[:, 1])) == 0.0
        assert np.max(np.abs(st_np[:, 0].reshape(B, hidden) - st_ref)) < 2e-2
        assert np.all(np.isfinite(np.asarray(f_g, np.float32)))
        assert np.all(np.isfinite(np.asarray(f_kv, np.float32)))

    topo8 = topologies.get_topology_desc("tpu7x:2x2x1", platform="tpu")
    mesh8 = Mesh(np.array(topo8.devices), ("model",))
    in_sp = (
        P(), P("model", None), P(), P("model", None), P(), P("model", None), P(),
        P(), P(), P(), P(), P(), P(), P(),
    )
    out_sp = (P("model", None), P(), P())
    shapes = (
        jax.ShapeDtypeStruct((512,), jnp.int32),
        jax.ShapeDtypeStruct((8 * 32, 8192), jnp.bfloat16),
        jax.ShapeDtypeStruct((8192,), jnp.float32),
        jax.ShapeDtypeStruct((8 * 8192, 1280), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1280,), jnp.float32),
        jax.ShapeDtypeStruct((8 * 8192, 1024), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((1024,), jnp.float32),
        jax.ShapeDtypeStruct((512 * 4, 256, 1, 4, 128), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((512,), jnp.int32),
        jax.ShapeDtypeStruct((512 * 4,), jnp.int32),
        jax.ShapeDtypeStruct((513,), jnp.int32),
        jax.ShapeDtypeStruct((513,), jnp.int32),
        jax.ShapeDtypeStruct((3,), jnp.int32),
        jax.ShapeDtypeStruct((512, 2, 128), jnp.float32),
    )
    for rmode in ("w8,batchfull,g4k,foldcol,pbf16,batch2,swanoz", "w8,c1024,batchfull,dyn4k"):
        with jax.set_mesh(mesh8):
            comp = jax.jit(
                jax.shard_map(
                    lambda *xs, _m=rmode: embed_l0_rpad_chip_sharded_jax(
                        *xs[:-1], cos_sin_step=xs[-1], world_size=8,
                        rpa_sliding_window=2049, rpa_mode_str=_m,
                        kv_pack_dense2=True, kv_pack_bd4=False, skip_kv_write=True,
                    ),
                    mesh=mesh8, in_specs=in_sp, out_specs=out_sp, check_vma=False,
                )
            ).lower(*shapes).compile(compiler_options={})
        ma = comp.memory_analysis()
        imem_kb = getattr(ma, "generated_code_size_in_bytes", 0) / 1024.0
        assert 0.0 < imem_kb < 3300.0, f"Unexpected IMEM {imem_kb:.1f}KB for TP=8 B=512 mode={rmode}"


def test_w32_8row_vocab_gather():
    """Verify Wave-32 8-row vocab gather across tail_len in {0, 2, 4, 6} (on_wait+races) and TPU7x B=64 AOT."""
    import jax
    import jax.numpy as jnp
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.kernels import decode_collective_bridges_w8 as dcb8
    from sglang_tpu.muse_megakernel.decode.embed_l0_rpad_kernel import (
        embed_l0_rpad_chip_sharded_jax,
        embed_l0_rpad_replicated_b16_jax,
    )

    devs = jax.devices("cpu")
    if len(devs) >= 8:
        ws, hidden = 8, 1024
        mesh_cpu = Mesh(np.array(devs[:ws]), ("model",))
        ip = pltpu.InterpretParams(
            dma_execution_mode="on_wait",
            detect_races=True,
            uninitialized_memory="nan",
        )
        in_sp = (
            P(), P("model", None), P(), P("model", None), P(), P("model", None), P(),
            P(), P(), P(), P(), P(), P(), P(),
        )
        out_sp = (P("model", None), P(), P())
        out_rep = (P(), P(), P())
        rmode = "w8,batchfull,g4k,foldcol,pbf16,batch2,swanoz"
        for B, is_rep, v_shard in (
            (64, False, 16),  # tail_len=0, min v_shard=16
            (64, False, 18),  # tail_len=2
            (64, False, 22),  # tail_len=6
            (8, True, 18),    # replicated B=8 + tail_len=2
        ):
            rng = np.random.default_rng(20263200 + B + v_shard)
            ids_np = rng.integers(0, ws * v_shard, size=(B,), dtype=np.int32)
            ids_np[0] = v_shard - 1
            ids_np[-1] = ws * v_shard - 1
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
            kv_c = jnp.asarray(
                rng.standard_normal((B * 2, 256, 1, 4, 128)) * 0.05,
                dtype=jnp.float8_e4m3fn,
            )
            kvl = jnp.full((B,), 64, dtype=jnp.int32)
            pidx = jnp.arange(B * 2, dtype=jnp.int32)
            cuq = jnp.arange(B + 1, dtype=jnp.int32)
            cukv = jnp.arange(B + 1, dtype=jnp.int32) * 64
            dist = jnp.asarray([B, B, B], dtype=jnp.int32)
            ids_j = jnp.asarray(ids_np, dtype=jnp.int32)
            args = (
                ids_j, emb_bf16, l0_gain, w_qkv, s_qkv, w_gate, s_gate,
                kv_c, kvl, pidx, cuq, cukv, dist, cs,
            )

            def _fus(ids, emb, gain, wq, sq, wg, sg, kvc, kl, pi, cq, ckv, dt, csin):
                fn = embed_l0_rpad_replicated_b16_jax if is_rep else embed_l0_rpad_chip_sharded_jax
                return fn(
                    ids, emb, gain, wq, sq, wg, sg, kvc, kl, pi, cq, ckv, dt, csin,
                    world_size=ws, embed_eps=1e-5, l0_eps=1e-5, l0_scale_input=False,
                    qkv_norm_eps=1e-5, query_scale=1.0, k_scale=1.0, v_scale=1.0,
                    rpa_sm_scale=0.125, rpa_sliding_window=2049, rpa_mode_str=rmode,
                    kv_pack_dense2=True, kv_pack_bd4=False, skip_kv_write=True,
                    interpret=ip,
                )

            def _ref_st(ids, emb):
                if is_rep:
                    return dcb8.decode_vocab_embed_norm_jax(
                        ids, emb, world_size=ws, norm_eps=1e-5, interpret=ip
                    )
                st_r, _ = dcb8.decode_vocab_embed_chip_sharded_jax(
                    ids, emb, l0_gain, world_size=ws, embed_eps=1e-5, l0_eps=1e-5,
                    l0_scale_input=False, interpret=ip,
                )
                return st_r

            with jax.set_mesh(mesh_cpu):
                f_st, f_g, f_kv = jax.jit(
                    jax.shard_map(
                        _fus,
                        mesh=mesh_cpu,
                        in_specs=in_sp,
                        out_specs=(out_rep if is_rep else out_sp),
                        check_vma=False,
                    )
                )(*args)
                r_st = jax.jit(
                    jax.shard_map(
                        _ref_st,
                        mesh=mesh_cpu,
                        in_specs=(P(), P("model", None)),
                        out_specs=(P() if is_rep else P("model", None)),
                        check_vma=False,
                    )
                )(ids_j, emb_bf16)
            assert np.max(np.abs(np.asarray(f_st, np.float32) - np.asarray(r_st, np.float32))) == 0.0
            assert np.all(np.isfinite(np.asarray(f_g, np.float32)))
            assert np.all(np.isfinite(np.asarray(f_kv, np.float32)))
        jax.clear_caches()

    for ws, topo_name, d2, bd4, phys, qkv_c, gate_c in (
        (8, "tpu7x:2x2x1", True, False, 256, 1280, 1024),
        (16, "tpu7x:2x2x2", False, True, 128, 640, 512),
    ):
        topo = topologies.get_topology_desc(topo_name, platform="tpu")
        mesh = Mesh(np.array(topo.devices), ("model",))
        in_sp = (
            P(), P("model", None), P(), P("model", None), P(), P("model", None), P(),
            P(), P(), P(), P(), P(), P(), P(),
        )
        out_sp = (P("model", None), P(), P())
        shapes = (
            jax.ShapeDtypeStruct((64,), jnp.int32),
            jax.ShapeDtypeStruct((ws * 32, 8192), jnp.bfloat16),
            jax.ShapeDtypeStruct((8192,), jnp.float32),
            jax.ShapeDtypeStruct((ws * 8192, qkv_c), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((qkv_c,), jnp.float32),
            jax.ShapeDtypeStruct((ws * 8192, gate_c), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((gate_c,), jnp.float32),
            jax.ShapeDtypeStruct((64 * 2, phys, 1, 4, 128), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((64,), jnp.int32),
            jax.ShapeDtypeStruct((64 * 2,), jnp.int32),
            jax.ShapeDtypeStruct((65,), jnp.int32),
            jax.ShapeDtypeStruct((65,), jnp.int32),
            jax.ShapeDtypeStruct((3,), jnp.int32),
            jax.ShapeDtypeStruct((64, 2, 128), jnp.float32),
        )
        with jax.set_mesh(mesh):
            comp = jax.jit(
                jax.shard_map(
                    lambda *xs: embed_l0_rpad_chip_sharded_jax(
                        *xs[:-1], cos_sin_step=xs[-1], world_size=ws,
                        rpa_sliding_window=2049, rpa_mode_str="w8,batchfull,g4k,foldcol,pbf16,batch2,swanoz",
                        kv_pack_dense2=d2, kv_pack_bd4=bd4, skip_kv_write=True,
                    ),
                    mesh=mesh, in_specs=in_sp, out_specs=out_sp, check_vma=False,
                )
            ).lower(*shapes).compile(compiler_options={})
        imem_kb = getattr(comp.memory_analysis(), "generated_code_size_in_bytes", 0) / 1024.0
        assert 0.0 < imem_kb < 1100.0, f"Unexpected IMEM {imem_kb:.1f}KB for ws={ws} B=64"
        jax.clear_caches()
