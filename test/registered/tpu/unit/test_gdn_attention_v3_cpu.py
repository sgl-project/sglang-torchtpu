"""Chip-free checks of the vendored Pallas fused Conv1D + GDN kernel.

VMEM accounting and tile selection on an abstract TPU7x mesh, the batched
recurrent GDN/KDA contraction on the CPU backend, and CPU interpret-mode DMA
race detection on the state pipeline. None of them touches a TPU, so they run
in the CPU stage-a job; the kernel-vs-reference checks stay in
test_gdn_attention_v3.py.

Usage:
    JAX_PLATFORMS=cpu python test/registered/tpu/unit/test_gdn_attention_v3_cpu.py
"""

from __future__ import annotations

import sys
import unittest

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=120, suite="stage-a-test-tpu-cpu")

import jax
import jax.numpy as jnp
import numpy as np
from test_gdn_attention_v3 import _active_state_slots, _has_jax, _reachable_tile_batches


class TestGDNTileSelection(CustomTestCase):
    """CPU-runnable tests for VMEM accounting, tile selection, and solver block sizes."""

    def _with_tpu7x_mesh(self, fn):
        try:
            device = jax.sharding.AbstractDevice(
                device_kind="TPU7x", num_cores=1, platform="tpu"
            )
        except TypeError:
            device = jax.sharding.AbstractDevice(device_kind="TPU7x", num_cores=1)
        mesh = jax.sharding.AbstractMesh(
            axis_sizes=(1,),
            axis_names=("x",),
            abstract_device=device,
        )
        with jax.sharding.use_abstract_mesh(mesh):
            return fn()

    def test_qwen3_5_397b_parallelism_tile_selection(self):
        """Tile selection across Qwen3.5-397B TP8, DP4TP2, and DP8 topologies."""
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.attention.pallas.gdn import config, tiling

        def _check():
            num_lanes = pltpu.get_tpu_info().num_lanes
            d_k = d_v = 128
            kernel_size = 4
            vmem_64m = 64 * 1024 * 1024
            limit_w1 = config.GDNConfig.get_vmem_limit_bytes(
                1, vmem_capacity_bytes=vmem_64m
            )
            limit_w4 = config.GDNConfig.get_vmem_limit_bytes(
                4, vmem_capacity_bytes=vmem_64m
            )
            self.assertEqual(limit_w1, int(0.80 * vmem_64m))
            self.assertEqual(limit_w4, int(0.90 * vmem_64m))

            for n_kq, n_v, state_dt, w_sz, expected in (
                # TP8 (2, 8): decode T=8, prefill C=128
                (2, 8, jnp.float32, 1, (8, 128)),
                (2, 8, jnp.float32, 4, (8, 128)),
                (2, 8, jnp.bfloat16, 1, (8, 128)),
                # DP4TP2 (8, 32): decode T=4 at W=1, T=2 at W=4, prefill C=128
                (8, 32, jnp.float32, 1, (4, 128)),
                (8, 32, jnp.float32, 4, (2, 128)),
                (8, 32, jnp.bfloat16, 4, (4, 128)),
                # DP8 (16, 64): decode T=2 at W=1, T=1 at W=4, prefill C=64 in f32 & bf16
                (16, 64, jnp.float32, 1, (2, 64)),
                (16, 64, jnp.float32, 4, (1, 64)),
                (16, 64, jnp.bfloat16, 1, (2, 64)),
            ):
                dim = 2 * n_kq * d_k + n_v * d_v
                got = tiling.get_tile_sizes(
                    batch_size=512,
                    num_seqs=64,
                    padded_batch_size=512,
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                    conv_state_dim_size=dim,
                    act_out_dtype=jnp.dtype(jnp.bfloat16),
                    recurrent_state_dtype=jnp.dtype(state_dt),
                    num_lanes=num_lanes,
                    decode_vmem_limit_bytes=limit_w4 if w_sz > 1 else limit_w1,
                    mixed_vmem_limit_bytes=limit_w1,
                    window_size=w_sz,
                    attention_mode=config.AttentionMode.GDN,
                )
                self.assertEqual(got, expected)

        self._with_tpu7x_mesh(_check)

    def test_gdn_vmem_declared_bytes_matches_create_allocs(self):
        """Declared VMEM bytes equal create_allocs + scratch + weights to 0 B."""
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.attention.pallas.gdn import config, memory_ref, tiling

        def _check():
            num_lanes = pltpu.get_tpu_info().num_lanes
            d_k = d_v = 128
            kernel_size = 4
            dummy_arr_dt = jnp.dtype(jnp.float32)
            dummy_out_dt = jnp.dtype(jnp.bfloat16)

            for n_kq, n_v, tile_sz, is_decode, w_sz, rec_dt, out_bufs in (
                (2, 8, 8, True, 1, jnp.float32, 2),
                (2, 8, 8, True, 4, jnp.float32, 2),
                (8, 32, 4, True, 1, jnp.float32, 2),
                (16, 64, 2, True, 1, jnp.bfloat16, 2),
                # Single-buffered state outputs (attention-DP KDA verify).
                (64, 64, 1, True, 4, jnp.float32, 1),
                (2, 8, 128, False, 1, jnp.float32, 2),
                (16, 64, 64, False, 1, jnp.float32, 2),
            ):
                dim = 2 * n_kq * d_k + n_v * d_v
                aligned_dim = tiling.align_to(dim, num_lanes)
                cfg = config.GDNConfig(
                    mode=(
                        config.GDNMode.BATCHED if is_decode else config.GDNMode.PER_SEQ
                    ),
                    dtypes=config.Dtypes(
                        act_in=jnp.dtype(jnp.float32),
                        act_out=jnp.dtype(jnp.bfloat16),
                        compute=jnp.dtype(jnp.float32),
                        recurrent_state=jnp.dtype(rec_dt),
                        conv_state=jnp.dtype(jnp.float32),
                    ),
                    batch_size=tile_sz,
                    dim_size=aligned_dim,
                    kernel_size=kernel_size,
                    tile_size=tile_sz,
                    num_kq_heads=n_kq,
                    num_v_heads=n_v,
                    kq_head_dim=d_k,
                    v_head_dim=d_v,
                    num_buffers=2,
                    state_out_buffers=out_bufs,
                    window_size=w_sz,
                    attention_mode=config.AttentionMode.GDN,
                )
                dummy_meta = memory_ref.MetadataRef(
                    num_tiles=None,
                    p_id_to_s_idx=None,
                    p_id_to_r_base=None,
                    p_id_to_r_size=None,
                    p_id_is_first_tile=None,
                    p_id_is_last_tile=None,
                    s_idx_has_initial_state=None,
                    s_idx_to_state_indices=None,
                    s_idx_to_read_offset=None,
                )
                allocs = memory_ref.create_allocs(
                    metadata_ref=dummy_meta,
                    qkv_ref=dummy_arr_dt,
                    b_ref=dummy_arr_dt,
                    a_ref=dummy_arr_dt,
                    out_ref=dummy_out_dt,
                    conv_state_ref=dummy_arr_dt,
                    recurrent_state_ref=jnp.dtype(rec_dt),
                    cfg=cfg,
                )
                declared_allocs_bytes = sum(
                    int(np.prod(a.window_ref.shape))
                    * jnp.dtype(a.window_ref.dtype).itemsize
                    for a in allocs
                    if a.window_ref is not None
                )
                scratch_shapes = cfg.get_scratch_shape_dict()
                declared_scratch_bytes = sum(
                    int(np.prod(s.shape)) * 4
                    for s in scratch_shapes.values()
                    if s is not None
                )
                weights_bytes = (kernel_size + 1) * aligned_dim * 4 + (
                    2 * tiling.align_to(n_v, num_lanes) * 4
                )
                total_declared = (
                    declared_allocs_bytes + declared_scratch_bytes + weights_bytes
                )
                vmem_declared = tiling.get_vmem_declared_bytes(
                    tile_b=cfg.seq_tile_size,
                    chunk_sz=cfg.chunk_size,
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                    act_out_bytes=2,
                    rec_state_bytes=jnp.dtype(rec_dt).itemsize,
                    num_lanes=num_lanes,
                    conv_state_dim_size=aligned_dim,
                    is_decode=is_decode,
                    window_size=w_sz,
                    attention_mode=config.AttentionMode.GDN,
                    state_out_buffers=out_bufs,
                )
                self.assertEqual(vmem_declared, total_declared)

        self._with_tpu7x_mesh(_check)

    def test_tile_sizes_with_split_state_slots_at_w1(self):
        """Split state in/out slots (state_slots = 1 + W = 2 at W=1) are counted."""
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.attention.pallas.gdn import config, tiling

        def _check():
            num_lanes = pltpu.get_tpu_info().num_lanes
            d_k = d_v = 128
            kernel_size = 4
            n_kq, n_v = 16, 64
            dim = 2 * n_kq * d_k + n_v * d_v
            vmem_64m = 64 * 1024 * 1024
            limit_w1 = config.GDNConfig.get_vmem_limit_bytes(
                1, vmem_capacity_bytes=vmem_64m
            )
            # At n_v=64, 1 sequence in f32 uses 2 state slots * 2 buffers = 16 MiB
            # for recurrent state alone; T=4 would exceed the 51.20 MiB W=1 limit,
            # and decode_tile_target(64, 64) = 2 fits within limit_w1.
            dec_tile, mix_tile = tiling.get_tile_sizes(
                batch_size=64,
                num_seqs=64,
                padded_batch_size=64,
                n_kq=n_kq,
                n_v=n_v,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                conv_state_dim_size=dim,
                act_out_dtype=jnp.dtype(jnp.bfloat16),
                recurrent_state_dtype=jnp.dtype(jnp.float32),
                num_lanes=num_lanes,
                decode_vmem_limit_bytes=limit_w1,
                mixed_vmem_limit_bytes=limit_w1,
                window_size=1,
                attention_mode=config.AttentionMode.GDN,
            )
            self.assertEqual((dec_tile, mix_tile), (2, 64))

        self._with_tpu7x_mesh(_check)

    def test_kda_vmem_and_tile_sizes_across_parallelism(self):
        """KDA VMEM accounting, tile picks, and solver block sizes across TP/DP/MTP."""
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.attention.pallas.gdn import config, memory_ref, tiling

        def _check():
            num_lanes = pltpu.get_tpu_info().num_lanes
            d_k = d_v = 128
            kernel_size = 4
            vmem_64m = 64 * 1024 * 1024
            limit_w1 = config.GDNConfig.get_vmem_limit_bytes(
                1, vmem_capacity_bytes=vmem_64m
            )
            limit_w4 = config.GDNConfig.get_vmem_limit_bytes(
                4, vmem_capacity_bytes=vmem_64m
            )

            # 1. Kimi-Linear-48B DP8/TP1 (n_kq=32, n_v=32), C=128 in f32 is
            # 59,884,032 B (> 51.20 MiB), so dynamic tiling selects (4, 64).
            dim_32 = 2 * 32 * d_k + 32 * d_v
            est_kda_c128 = tiling.get_vmem_estimate_bytes(
                tile_b=1,
                chunk_sz=128,
                n_kq=32,
                n_v=32,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                act_out_bytes=2,
                rec_state_bytes=4,
                num_lanes=num_lanes,
                conv_state_dim_size=dim_32,
                is_decode=False,
                window_size=1,
                attention_mode=config.AttentionMode.KDA,
            )
            self.assertEqual(est_kda_c128, 59_884_032)
            self.assertGreater(est_kda_c128, limit_w1)

            dp8_dec, dp8_mix = tiling.get_tile_sizes(
                batch_size=128,
                num_seqs=64,
                padded_batch_size=128,
                n_kq=32,
                n_v=32,
                d_k=d_k,
                d_v=d_v,
                kernel_size=kernel_size,
                conv_state_dim_size=dim_32,
                act_out_dtype=jnp.dtype(jnp.bfloat16),
                recurrent_state_dtype=jnp.dtype(jnp.float32),
                num_lanes=num_lanes,
                decode_vmem_limit_bytes=limit_w1,
                mixed_vmem_limit_bytes=limit_w1,
                window_size=1,
                attention_mode=config.AttentionMode.KDA,
            )
            self.assertEqual((dp8_dec, dp8_mix), (4, 64))

            # 2. Tile picks across served KDA head configs (W=1, W=4, W=8).
            # Once n_v >= HEADS_PER_GROUP (8), KDA caps prefill chunks at
            # MAX_KDA_FULL_GROUP_CHUNK (64) where the intra-chunk pipeline saturates.
            for n_kq, n_v, w_sz, expected in (
                (3, 3, 1, (16, 128)),
                (3, 3, 4, (16, 128)),
                (3, 3, 8, (8, 128)),
                (12, 12, 1, (8, 64)),
                (12, 12, 4, (4, 64)),
                (12, 12, 8, (2, 64)),
                (4, 4, 1, (16, 128)),
                (4, 4, 4, (16, 128)),
                (4, 4, 8, (8, 128)),
                (32, 32, 1, (4, 64)),
                (32, 32, 4, (2, 64)),
                (32, 32, 8, (1, 64)),
            ):
                dim = 2 * n_kq * d_k + n_v * d_v
                got = tiling.get_tile_sizes(
                    batch_size=512,
                    num_seqs=64,
                    padded_batch_size=512,
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                    conv_state_dim_size=dim,
                    act_out_dtype=jnp.dtype(jnp.bfloat16),
                    recurrent_state_dtype=jnp.dtype(jnp.float32),
                    num_lanes=num_lanes,
                    decode_vmem_limit_bytes=limit_w4 if w_sz > 1 else limit_w1,
                    mixed_vmem_limit_bytes=limit_w1,
                    window_size=w_sz,
                    attention_mode=config.AttentionMode.KDA,
                )
                self.assertEqual(got, expected)

            # 3. Verify triangular_block_size across served KDA and GDN head counts.
            for mode, n_v, expected_block in (
                (config.AttentionMode.KDA, 3, 16),
                (config.AttentionMode.KDA, 4, 16),
                (config.AttentionMode.KDA, 12, 8),
                (config.AttentionMode.KDA, 32, 8),
                (config.AttentionMode.GDN, 8, 16),
                (config.AttentionMode.GDN, 16, 8),
                (config.AttentionMode.GDN, 24, 4),
                (config.AttentionMode.GDN, 32, 4),
                (config.AttentionMode.GDN, 64, 2),
            ):
                cfg_b = config.GDNConfig(
                    mode=config.GDNMode.PER_SEQ,
                    dtypes=config.Dtypes(
                        act_in=jnp.dtype(jnp.float32),
                        act_out=jnp.dtype(jnp.bfloat16),
                        compute=jnp.dtype(jnp.float32),
                        recurrent_state=jnp.dtype(jnp.float32),
                        conv_state=jnp.dtype(jnp.float32),
                    ),
                    batch_size=64,
                    dim_size=3 * n_v * d_k,
                    kernel_size=kernel_size,
                    tile_size=64,
                    num_kq_heads=n_v,
                    num_v_heads=n_v,
                    kq_head_dim=d_k,
                    v_head_dim=d_v,
                    attention_mode=mode,
                )
                self.assertEqual(cfg_b.triangular_block_size, expected_block)

            # 4. Declared VMEM bytes for KDA match create_allocs + scratch + weights.
            dummy_arr_dt = jnp.dtype(jnp.float32)
            dummy_out_dt = jnp.dtype(jnp.bfloat16)
            for n_kq, n_v, tile_sz, is_decode, w_sz in (
                (3, 3, 16, True, 4),
                (12, 12, 4, True, 4),
                (4, 4, 16, True, 4),
                (32, 32, 2, True, 4),
                (32, 32, 64, False, 1),
            ):
                dim = 2 * n_kq * d_k + n_v * d_v
                aligned_dim = tiling.align_to(dim, num_lanes)
                cfg = config.GDNConfig(
                    mode=(
                        config.GDNMode.BATCHED if is_decode else config.GDNMode.PER_SEQ
                    ),
                    dtypes=config.Dtypes(
                        act_in=jnp.dtype(jnp.float32),
                        act_out=jnp.dtype(jnp.bfloat16),
                        compute=jnp.dtype(jnp.float32),
                        recurrent_state=jnp.dtype(jnp.float32),
                        conv_state=jnp.dtype(jnp.float32),
                    ),
                    batch_size=tile_sz,
                    dim_size=aligned_dim,
                    kernel_size=kernel_size,
                    tile_size=tile_sz,
                    num_kq_heads=n_kq,
                    num_v_heads=n_v,
                    kq_head_dim=d_k,
                    v_head_dim=d_v,
                    num_buffers=2,
                    window_size=w_sz,
                    attention_mode=config.AttentionMode.KDA,
                )
                dummy_meta = memory_ref.MetadataRef(
                    num_tiles=None,
                    p_id_to_s_idx=None,
                    p_id_to_r_base=None,
                    p_id_to_r_size=None,
                    p_id_is_first_tile=None,
                    p_id_is_last_tile=None,
                    s_idx_has_initial_state=None,
                    s_idx_to_state_indices=None,
                    s_idx_to_read_offset=None,
                )
                allocs = memory_ref.create_allocs(
                    metadata_ref=dummy_meta,
                    qkv_ref=dummy_arr_dt,
                    b_ref=dummy_arr_dt,
                    a_ref=dummy_arr_dt,
                    out_ref=dummy_out_dt,
                    conv_state_ref=dummy_arr_dt,
                    recurrent_state_ref=dummy_arr_dt,
                    cfg=cfg,
                )
                declared_allocs_bytes = sum(
                    int(np.prod(a.window_ref.shape))
                    * jnp.dtype(a.window_ref.dtype).itemsize
                    for a in allocs
                    if a.window_ref is not None
                )
                scratch_shapes = cfg.get_scratch_shape_dict()
                declared_scratch_bytes = sum(
                    int(np.prod(s.shape)) * 4
                    for s in scratch_shapes.values()
                    if s is not None
                )
                weights_bytes = (kernel_size + 1) * aligned_dim * 4 + (
                    tiling.align_to(n_v, num_lanes)
                    + tiling.align_to(n_v * d_k, num_lanes)
                ) * 4
                total_declared = (
                    declared_allocs_bytes + declared_scratch_bytes + weights_bytes
                )
                vmem_declared = tiling.get_vmem_declared_bytes(
                    tile_b=cfg.seq_tile_size,
                    chunk_sz=cfg.chunk_size,
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                    act_out_bytes=2,
                    rec_state_bytes=4,
                    num_lanes=num_lanes,
                    conv_state_dim_size=aligned_dim,
                    is_decode=is_decode,
                    window_size=w_sz,
                    attention_mode=config.AttentionMode.KDA,
                )
                self.assertEqual(vmem_declared, total_declared)

        self._with_tpu7x_mesh(_check)

    def test_reachable_tile_batches_active_slot_indexing(self):
        """Reachable-tile batches and active slot indexing match a NumPy gather oracle across W=1 and W=4."""
        for window, num_spec_tokens in ((1, 0), (4, 3)):
            batches = self._with_tpu7x_mesh(
                lambda w=window: _reachable_tile_batches(2, 8, jnp.bfloat16, w)
            )
            self.assertGreater(len(batches), 0)
            batch = batches[0]
            max_reqs = batch["max_reqs"]
            lengths = batch["lengths"]
            distribution = jnp.asarray(batch["distribution"], dtype=jnp.int32)
            num_valid_seqs = int(distribution[2])
            state_indices = jnp.arange(1, max_reqs + 1, dtype=jnp.int32) * window
            active_slots = _active_state_slots(
                state_indices=state_indices,
                distribution=distribution,
                lengths=lengths,
                num_valid_seqs=num_valid_seqs,
                num_spec_tokens=num_spec_tokens,
            )
            self.assertIsInstance(active_slots, jax.Array)
            self.assertEqual(active_slots.dtype, jnp.int32)
            expected = (
                [window + t for t in range(window)] + [2 * window]
                if num_spec_tokens > 0
                else [1, 2]
            )
            self.assertEqual(active_slots.tolist(), expected)
            num_blocks = max_reqs * window + 2
            conv = jnp.arange(num_blocks * 3 * 16, dtype=jnp.bfloat16).reshape(
                num_blocks, 3, 16
            )
            rec = jnp.arange(num_blocks * 2 * 4 * 4, dtype=jnp.float32).reshape(
                num_blocks, 2, 4, 4
            )
            np.testing.assert_array_equal(
                np.asarray(conv[active_slots]),
                np.asarray(conv)[np.asarray(expected)],
            )
            np.testing.assert_array_equal(
                np.asarray(rec[active_slots]),
                np.asarray(rec)[np.asarray(expected)],
            )

    def test_mixed_tile_size_power_of_two_and_radix_cap(self):
        """GDN triangular_block_size is always a power of two and mixed_tile_size respects max_mixed_tile_size."""
        importlib = __import__("importlib")
        pltpu = importlib.import_module("jax.experimental.pallas.tpu")
        config = importlib.import_module("sglang_tpu.attention.pallas.gdn.config")
        tiling = importlib.import_module("sglang_tpu.attention.pallas.gdn.tiling")

        def _check():
            dtypes = config.Dtypes(
                act_in=jnp.dtype(jnp.float32),
                act_out=jnp.dtype(jnp.bfloat16),
                compute=jnp.dtype(jnp.float32),
                recurrent_state=jnp.dtype(jnp.float32),
                conv_state=jnp.dtype(jnp.float32),
            )
            for mode in (config.AttentionMode.GDN, config.AttentionMode.KDA):
                for n_v in range(1, 65):
                    cfg = config.GDNConfig(
                        mode=config.GDNMode.PER_SEQ,
                        dtypes=dtypes,
                        batch_size=128,
                        dim_size=3 * n_v * 128,
                        kernel_size=4,
                        tile_size=64,
                        num_kq_heads=n_v,
                        num_v_heads=n_v,
                        kq_head_dim=128,
                        v_head_dim=128,
                        attention_mode=mode,
                    )
                    b = cfg.triangular_block_size
                    self.assertIn(b, (2, 4, 8, 16))
                    self.assertEqual(cfg.chunk_size % b, 0)

            num_lanes = pltpu.get_tpu_info().num_lanes
            vmem_limit = config.GDNConfig.get_vmem_limit_bytes(1)
            for max_cap, expected_full, expected_resumed, expected_short in (
                (None, 128, 80, 48),
                (128, 128, 80, 48),
                (64, 64, 64, 48),
            ):
                _, mix_full = tiling.get_tile_sizes(
                    batch_size=193,
                    num_seqs=1,
                    padded_batch_size=208,
                    n_kq=2,
                    n_v=4,
                    d_k=128,
                    d_v=128,
                    kernel_size=4,
                    conv_state_dim_size=2 * 2 * 128 + 4 * 128,
                    act_out_dtype=jnp.dtype(jnp.bfloat16),
                    recurrent_state_dtype=jnp.dtype(jnp.float32),
                    num_lanes=num_lanes,
                    decode_vmem_limit_bytes=vmem_limit,
                    mixed_vmem_limit_bytes=vmem_limit,
                    max_mixed_tile_size=max_cap,
                )
                _, mix_resumed = tiling.get_tile_sizes(
                    batch_size=65,
                    num_seqs=1,
                    padded_batch_size=80,
                    n_kq=2,
                    n_v=4,
                    d_k=128,
                    d_v=128,
                    kernel_size=4,
                    conv_state_dim_size=2 * 2 * 128 + 4 * 128,
                    act_out_dtype=jnp.dtype(jnp.bfloat16),
                    recurrent_state_dtype=jnp.dtype(jnp.float32),
                    num_lanes=num_lanes,
                    decode_vmem_limit_bytes=vmem_limit,
                    mixed_vmem_limit_bytes=vmem_limit,
                    max_mixed_tile_size=max_cap,
                )
                _, mix_short = tiling.get_tile_sizes(
                    batch_size=40,
                    num_seqs=1,
                    padded_batch_size=48,
                    n_kq=2,
                    n_v=4,
                    d_k=128,
                    d_v=128,
                    kernel_size=4,
                    conv_state_dim_size=2 * 2 * 128 + 4 * 128,
                    act_out_dtype=jnp.dtype(jnp.bfloat16),
                    recurrent_state_dtype=jnp.dtype(jnp.float32),
                    num_lanes=num_lanes,
                    decode_vmem_limit_bytes=vmem_limit,
                    mixed_vmem_limit_bytes=vmem_limit,
                    max_mixed_tile_size=max_cap,
                )
                self.assertEqual(mix_full, expected_full)
                self.assertEqual(mix_resumed, expected_resumed)
                self.assertEqual(mix_short, expected_short)

        self._with_tpu7x_mesh(_check)

    def test_tiling_vmem_limit_and_chunk_divisibility_guards(self):
        """Calibrated VMEM cap, clip_mixed_tile_size, and solver divisibility asserts."""
        from unittest import mock

        from sglang_tpu.attention.pallas.gdn import (
            compute_gdn,
            compute_kda,
            config,
            tiling,
        )

        # Calibrated VMEM cap clamps larger-VMEM chips to 64 MiB * fraction.
        def _check_calibrated():
            cap_64m = config.GDNConfig.CALIBRATED_VMEM_CAPACITY_BYTES
            self.assertEqual(
                config.GDNConfig.get_tiling_vmem_limit_bytes(1),
                int(config.GDNConfig.DEFAULT_VMEM_FRACTION * cap_64m),
            )
            with mock.patch.object(
                config.GDNConfig,
                "get_vmem_limit_bytes",
                side_effect=lambda w=1, vmem_capacity_bytes=None: int(
                    (
                        config.GDNConfig.WINDOWED_VMEM_FRACTION
                        if w > 1
                        else config.GDNConfig.DEFAULT_VMEM_FRACTION
                    )
                    * (
                        128 * 1024 * 1024
                        if vmem_capacity_bytes is None
                        else vmem_capacity_bytes
                    )
                ),
            ):
                self.assertEqual(
                    config.GDNConfig.get_tiling_vmem_limit_bytes(1),
                    int(config.GDNConfig.DEFAULT_VMEM_FRACTION * cap_64m),
                )
                self.assertEqual(
                    config.GDNConfig.get_tiling_vmem_limit_bytes(4),
                    int(config.GDNConfig.WINDOWED_VMEM_FRACTION * cap_64m),
                )

        self._with_tpu7x_mesh(_check_calibrated)

        # clip_mixed_tile_size rounds non-aligned sizes down to a power of two,
        # while preserving 16-aligned multiples when align=16.
        for mixed, batch, align, expected in (
            (64, 24, None, 16),
            (64, 48, None, 32),
            (128, 80, None, 64),
            (128, 80, 16, 80),
            (128, 48, 16, 48),
            (64, 24, 16, 16),
            (128, 12, 16, 8),
            (128, 1, 16, 1),
        ):
            self.assertEqual(
                tiling.clip_mixed_tile_size(mixed, batch, align=align), expected
            )

        # Non-dividing triangular block size fails loudly in both GDN and KDA.
        with jax.default_device(jax.devices("cpu")[0]):
            t = jnp.tril(jnp.ones((2, 128, 128), dtype=jnp.float32))
            with self.assertRaisesRegex(AssertionError, "divisible"):
                compute_gdn.invert_triangular_matrix(t, block_size=5)

            kda_bad_cfg = config.GDNConfig(
                mode=config.GDNMode.PER_SEQ,
                dtypes=config.Dtypes(
                    act_in=jnp.dtype(jnp.bfloat16),
                    act_out=jnp.dtype(jnp.bfloat16),
                    compute=jnp.dtype(jnp.float32),
                    recurrent_state=jnp.dtype(jnp.float32),
                    conv_state=jnp.dtype(jnp.bfloat16),
                ),
                batch_size=24,
                dim_size=2 * 2 * 128 + 8 * 128,
                kernel_size=4,
                tile_size=24,
                num_kq_heads=2,
                num_v_heads=8,
                kq_head_dim=128,
                v_head_dim=128,
                attention_mode=config.AttentionMode.KDA,
            )
            self.assertEqual(kda_bad_cfg.triangular_block_size, 16)
            with self.assertRaisesRegex(AssertionError, "divisible"):
                compute_kda.chunked_kda_per_seq(
                    q_large=jnp.zeros((2, 24, 128), dtype=jnp.float32),
                    k_large=jnp.zeros((2, 24, 128), dtype=jnp.float32),
                    v_large=jnp.zeros((8, 24, 128), dtype=jnp.float32),
                    gating_log=jnp.zeros((8, 24, 128), dtype=jnp.float32),
                    beta=jnp.zeros((1, 24, 8), dtype=jnp.float32),
                    state_prev=jnp.zeros((8, 128, 128), dtype=jnp.float32),
                    cfg=kda_bad_cfg,
                )


@unittest.skipIf(not _has_jax(), "Requires JAX")
class TestGDNRecurrentBatchedContraction(CustomTestCase):
    """CPU checks for batched fused [k, q] recurrent GDN and KDA contractions (#2349)."""

    @staticmethod
    def _gdn_per_seq_oracle(
        real_sizes,
        q_compact,
        k_compact,
        v_compact,
        b_compact,
        a_compact,
        state_prev,
        a_log,
        dt_bias,
        cfg,
    ):
        from sglang_tpu.attention.pallas.gdn import compute_gdn

        compute_dtype = cfg.dtypes.compute
        mask_dtype = compute_gdn.get_mask_dtype(compute_dtype)
        iota = jax.lax.broadcasted_iota(
            mask_dtype, (cfg.seq_tile_size, 1, cfg.chunk_size, 1, 1), 2
        )
        mask = iota < real_sizes.reshape(-1, 1, 1, 1, 1).astype(mask_dtype)
        q_m = compute_gdn.l2_norm(
            jnp.where(mask, q_compact.astype(compute_dtype), 0)
        ) * (cfg.kq_head_dim**-0.5)
        k_m = compute_gdn.l2_norm(jnp.where(mask, k_compact.astype(compute_dtype), 0))
        v_m = jnp.where(mask, v_compact.astype(compute_dtype), 0)
        beta = compute_gdn.fused_transpose_broadcast(
            jnp.where(mask, jax.nn.sigmoid(b_compact.astype(compute_dtype)), 0),
            src_dim=4,
            dst_dim=1,
        )[:, : cfg.num_v_heads]
        a_log_v = a_log.reshape(1, 1, 1, 1, -1).astype(compute_dtype)
        dt_bias_v = dt_bias.reshape(1, 1, 1, 1, -1).astype(compute_dtype)
        gating = compute_gdn.fused_transpose_broadcast(
            jnp.exp(
                jnp.where(
                    mask,
                    -jnp.exp(a_log_v)
                    * jax.nn.softplus(a_compact.astype(compute_dtype) + dt_bias_v),
                    0,
                )
            ),
            src_dim=4,
            dst_dim=1,
        )[:, : cfg.num_v_heads]

        outs, states = [], []
        for s_idx in range(cfg.seq_tile_size):
            st = state_prev[s_idx]
            s_out, s_st = [], []
            for c_idx in range(cfg.chunk_size):
                q_c = jnp.repeat(q_m[s_idx, :, c_idx], cfg.v_per_kq_head, axis=0)
                k_c = jnp.repeat(k_m[s_idx, :, c_idx], cfg.v_per_kq_head, axis=0)
                v_c = v_m[s_idx, :, c_idx]
                k_ct = compute_gdn.fused_transpose_broadcast(k_c, src_dim=2, dst_dim=1)
                st_u = st * gating[s_idx, :, c_idx]
                v_u = jax.lax.dot(
                    k_c,
                    st_u,
                    dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                    preferred_element_type=jnp.float32,
                ).astype(compute_dtype)
                v_new = beta[s_idx, :, c_idx] * (v_c - v_u)
                st = st_u + k_ct * v_new
                out_c = jax.lax.dot(
                    q_c,
                    st,
                    dimension_numbers=(((2,), (1,)), ((0,), (0,))),
                    preferred_element_type=jnp.float32,
                ).astype(compute_dtype)
                s_out.append(out_c[:, 0, :])
                if c_idx >= cfg.chunk_size - cfg.window_size:
                    s_st.append(st)
            outs.append(jnp.stack(s_out, axis=0))
            states.append(jnp.stack(s_st, axis=0))
        return jnp.stack(outs, axis=0), jnp.stack(states, axis=0)

    def test_recurrent_gdn_batched_contraction_parity_and_jaxpr(self):
        from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

        from sglang_tpu.attention.pallas.gdn import compute_gdn, config

        seq_tile_size, num_kq_heads, num_v_heads = 8, 2, 8
        kq_head_dim, v_head_dim, aligned_v_heads = 128, 128, 128
        cpu = jax.devices("cpu")[0]
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with jax.default_device(cpu), use_abstract_mesh(mesh):
            for window_size in (1, 4):
                with self.subTest(window_size=window_size):
                    cfg = config.GDNConfig(
                        mode=config.GDNMode.BATCHED,
                        dtypes=config.Dtypes(
                            act_in=jnp.dtype(jnp.bfloat16),
                            act_out=jnp.dtype(jnp.bfloat16),
                            compute=jnp.dtype(jnp.float32),
                            recurrent_state=jnp.dtype(jnp.float32),
                            conv_state=jnp.dtype(jnp.bfloat16),
                        ),
                        batch_size=seq_tile_size * window_size,
                        dim_size=2 * num_kq_heads * kq_head_dim
                        + num_v_heads * v_head_dim,
                        kernel_size=4,
                        tile_size=seq_tile_size,
                        window_size=window_size,
                        num_kq_heads=num_kq_heads,
                        num_v_heads=num_v_heads,
                        kq_head_dim=kq_head_dim,
                        v_head_dim=v_head_dim,
                    )
                    real_sizes = jnp.array(
                        [1, 1, 1, 1, 1, 1, 0, 1]
                        if window_size == 1
                        else [4, 3, 2, 1, 4, 2, 0, 3],
                        dtype=jnp.int32,
                    )
                    rngs = iter(jax.random.split(jax.random.key(40 + window_size), 8))
                    call_args = (
                        real_sizes,
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, num_kq_heads, window_size, 1, kq_head_dim),
                            jnp.float32,
                        ),
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, num_kq_heads, window_size, 1, kq_head_dim),
                            jnp.float32,
                        ),
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, num_v_heads, window_size, 1, v_head_dim),
                            jnp.float32,
                        ),
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, 1, window_size, 1, aligned_v_heads),
                            jnp.float32,
                        ),
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, 1, window_size, 1, aligned_v_heads),
                            jnp.float32,
                        ),
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, num_v_heads, kq_head_dim, v_head_dim),
                            jnp.float32,
                        ),
                        jax.random.normal(next(rngs), (aligned_v_heads,), jnp.float32),
                        jax.random.normal(next(rngs), (aligned_v_heads,), jnp.float32),
                        cfg,
                    )
                    jaxpr = jax.make_jaxpr(
                        compute_gdn.recurrent_gdn, static_argnums=(9,)
                    )(*call_args)
                    dot_eqns = [
                        e for e in jaxpr.jaxpr.eqns if e.primitive.name == "dot_general"
                    ]
                    self.assertEqual(len(dot_eqns), window_size)
                    for eqn in dot_eqns:
                        self.assertEqual(
                            eqn.invars[0].aval.shape,
                            (seq_tile_size * num_v_heads, 2, kq_head_dim),
                        )
                        self.assertEqual(
                            eqn.invars[1].aval.shape,
                            (seq_tile_size * num_v_heads, kq_head_dim, v_head_dim),
                        )

                    out, state = compute_gdn.recurrent_gdn(*call_args)
                    ref_out, ref_state = self._gdn_per_seq_oracle(*call_args)
                    np.testing.assert_allclose(
                        np.asarray(out), np.asarray(ref_out), rtol=1e-4, atol=1e-4
                    )
                    np.testing.assert_allclose(
                        np.asarray(state), np.asarray(ref_state), rtol=1e-4, atol=1e-4
                    )
                    # Masked-out sequence 6 keeps its state untouched and outputs 0.
                    np.testing.assert_array_equal(np.asarray(out[6]), 0.0)
                    np.testing.assert_array_equal(
                        np.asarray(state[6, -1]), np.asarray(call_args[6][6])
                    )
                    if window_size == 4:
                        np.testing.assert_array_equal(
                            np.asarray(state[1, 3]), np.asarray(state[1, 2])
                        )
                        np.testing.assert_array_equal(
                            np.asarray(state[3, 3]), np.asarray(state[3, 0])
                        )

    def test_recurrent_kda_batched_contraction_parity_and_jaxpr(self):
        from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

        from sglang_tpu.attention.pallas.gdn import compute_kda, config

        seq_tile_size, num_v_heads = 8, 4
        kq_head_dim, v_head_dim, aligned_v_heads = 128, 128, 128
        cpu = jax.devices("cpu")[0]
        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        with jax.default_device(cpu), use_abstract_mesh(mesh):
            for window_size, gate_lower_bound in ((1, None), (4, -5.0)):
                with self.subTest(
                    window_size=window_size, gate_lower_bound=gate_lower_bound
                ):
                    cfg = config.GDNConfig(
                        mode=config.GDNMode.BATCHED,
                        dtypes=config.Dtypes(
                            act_in=jnp.dtype(jnp.bfloat16),
                            act_out=jnp.dtype(jnp.bfloat16),
                            compute=jnp.dtype(jnp.float32),
                            recurrent_state=jnp.dtype(jnp.float32),
                            conv_state=jnp.dtype(jnp.bfloat16),
                        ),
                        batch_size=seq_tile_size * window_size,
                        dim_size=3 * num_v_heads * kq_head_dim,
                        kernel_size=4,
                        tile_size=seq_tile_size,
                        window_size=window_size,
                        num_kq_heads=num_v_heads,
                        num_v_heads=num_v_heads,
                        kq_head_dim=kq_head_dim,
                        v_head_dim=v_head_dim,
                        attention_mode=config.AttentionMode.KDA,
                        gate_lower_bound=gate_lower_bound,
                    )
                    real_sizes = jnp.array(
                        [1, 1, 1, 1, 1, 1, 0, 1]
                        if window_size == 1
                        else [4, 3, 2, 1, 4, 2, 0, 3],
                        dtype=jnp.int32,
                    )
                    rngs = iter(jax.random.split(jax.random.key(60 + window_size), 8))
                    call_args = (
                        real_sizes,
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, num_v_heads, window_size, 1, kq_head_dim),
                            jnp.float32,
                        ),
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, num_v_heads, window_size, 1, kq_head_dim),
                            jnp.float32,
                        ),
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, num_v_heads, window_size, 1, v_head_dim),
                            jnp.float32,
                        ),
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, 1, window_size, 1, aligned_v_heads),
                            jnp.float32,
                        ),
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, num_v_heads, window_size, 1, kq_head_dim),
                            jnp.float32,
                        ),
                        jax.random.normal(
                            next(rngs),
                            (seq_tile_size, num_v_heads, kq_head_dim, v_head_dim),
                            jnp.float32,
                        ),
                        jax.random.normal(next(rngs), (num_v_heads,), jnp.float32),
                        jax.random.normal(
                            next(rngs), (num_v_heads, kq_head_dim), jnp.float32
                        ),
                        cfg,
                    )
                    jaxpr = jax.make_jaxpr(
                        compute_kda.recurrent_kda, static_argnums=(9,)
                    )(*call_args)
                    dot_eqns = [
                        e for e in jaxpr.jaxpr.eqns if e.primitive.name == "dot_general"
                    ]
                    self.assertEqual(len(dot_eqns), window_size)
                    for eqn in dot_eqns:
                        self.assertEqual(
                            eqn.invars[0].aval.shape,
                            (seq_tile_size * num_v_heads, 2, kq_head_dim),
                        )
                        self.assertEqual(
                            eqn.invars[1].aval.shape,
                            (seq_tile_size * num_v_heads, kq_head_dim, v_head_dim),
                        )

                    out, state = compute_kda.recurrent_kda(*call_args)

                    # Per-sequence reference with SGLang's act_out beta rounding
                    # on speculative verify windows (window_size > 1).
                    iota = jax.lax.broadcasted_iota(
                        jnp.int32, (seq_tile_size, 1, window_size, 1, 1), 2
                    )
                    mask = iota < real_sizes.reshape(-1, 1, 1, 1, 1)
                    q_m = compute_kda._l2_norm_f32(
                        jnp.where(mask, call_args[1], 0.0)
                    ) * (kq_head_dim**-0.5)
                    k_m = compute_kda._l2_norm_f32(jnp.where(mask, call_args[2], 0.0))
                    v_m = jnp.where(mask, call_args[3], 0.0)
                    beta = jnp.where(mask, jax.nn.sigmoid(call_args[4]), 0.0)
                    if window_size > 1:
                        beta = beta.astype(cfg.dtypes.act_out).astype(jnp.float32)
                    beta = jnp.swapaxes(beta, 1, 4)[:, :num_v_heads, :, 0, :]
                    g_log = jnp.where(
                        mask,
                        compute_kda.activate_gate(
                            call_args[5],
                            call_args[7].reshape(1, num_v_heads, 1, 1, 1),
                            call_args[8].reshape(1, num_v_heads, 1, 1, kq_head_dim),
                            cfg,
                        ),
                        0.0,
                    )
                    g_dec = jnp.exp(g_log)[:, :, :, 0, :]
                    ref_outs, ref_states = [], []
                    for s_idx in range(seq_tile_size):
                        st = call_args[6][s_idx]
                        s_out, s_st = [], []
                        for c_idx in range(window_size):
                            q_c = q_m[s_idx, :, c_idx, 0, :]
                            k_c = k_m[s_idx, :, c_idx, 0, :]
                            v_c = v_m[s_idx, :, c_idx, 0, :]
                            st = st * g_dec[s_idx, :, c_idx, :, None]
                            pred = jnp.einsum("hk,hkv->hv", k_c, st)
                            delta = beta[s_idx, :, c_idx] * (v_c - pred)
                            st = st + k_c[:, :, None] * delta[:, None, :]
                            s_out.append(jnp.einsum("hk,hkv->hv", q_c, st))
                            s_st.append(st)
                        ref_outs.append(jnp.stack(s_out, axis=0))
                        ref_states.append(jnp.stack(s_st, axis=0))
                    ref_out = jnp.stack(ref_outs, axis=0)
                    ref_state = jnp.stack(ref_states, axis=0)

                    np.testing.assert_allclose(
                        np.asarray(out), np.asarray(ref_out), rtol=1e-4, atol=1e-4
                    )
                    np.testing.assert_allclose(
                        np.asarray(state), np.asarray(ref_state), rtol=1e-4, atol=1e-4
                    )
                    np.testing.assert_array_equal(np.asarray(out[6]), 0.0)
                    np.testing.assert_array_equal(
                        np.asarray(state[6, -1]), np.asarray(call_args[6][6])
                    )
                    if window_size == 4:
                        np.testing.assert_array_equal(
                            np.asarray(state[1, 3]), np.asarray(state[1, 2])
                        )
                        np.testing.assert_array_equal(
                            np.asarray(state[3, 3]), np.asarray(state[3, 0])
                        )

    def test_fused_conv1d_gdn_and_kda_lower_for_tpu7x(self):
        """Batched recurrent GDN and KDA lower cleanly to TPU7x MLIR at decode and verify."""
        from jax import export
        from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

        from sglang_tpu.attention.pallas.gdn import config, wrapper

        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        d_k = d_v = 128
        kernel_size = 4
        with use_abstract_mesh(mesh):
            for mode, n_kq, n_v, num_spec_tokens, gate_lower_bound in (
                (config.AttentionMode.GDN, 2, 8, 0, None),
                (config.AttentionMode.GDN, 2, 8, 3, None),
                (config.AttentionMode.KDA, 4, 4, 0, None),
                (config.AttentionMode.KDA, 4, 4, 3, -5.0),
            ):
                with self.subTest(mode=mode.value, num_spec_tokens=num_spec_tokens):
                    window = num_spec_tokens + 1
                    num_seqs = 16
                    tokens = num_seqs * window
                    num_blocks = num_seqs * window + 1
                    dim = 2 * n_kq * d_k + n_v * d_v
                    is_kda = mode == config.AttentionMode.KDA
                    args = (
                        jax.ShapeDtypeStruct((tokens, dim), jnp.bfloat16),
                        jax.ShapeDtypeStruct((tokens, n_v), jnp.bfloat16),
                        jax.ShapeDtypeStruct(
                            (tokens, n_v * d_k if is_kda else n_v), jnp.bfloat16
                        ),
                        jax.ShapeDtypeStruct(
                            (num_blocks, kernel_size - 1, dim), jnp.float32
                        ),
                        jax.ShapeDtypeStruct((num_blocks, n_v, d_k, d_v), jnp.float32),
                        jax.ShapeDtypeStruct((dim, 1, kernel_size), jnp.bfloat16),
                        jax.ShapeDtypeStruct((n_v,), jnp.float32),
                        jax.ShapeDtypeStruct(
                            (n_v, d_k) if is_kda else (n_v,), jnp.float32
                        ),
                        jax.ShapeDtypeStruct((num_seqs + 1,), jnp.int32),
                        jax.ShapeDtypeStruct((num_seqs,), jnp.int32),
                        jax.ShapeDtypeStruct((3,), jnp.int32),
                        jax.ShapeDtypeStruct((num_seqs,), jnp.int32),
                        jax.ShapeDtypeStruct((num_seqs,), jnp.int32),
                    )
                    fn = jax.jit(
                        lambda qkv, b, a, cs, rs, cw, a_log, dtb, qsl, si, dist, sl, ro: (
                            wrapper.fused_conv1d_gdn(
                                qkv=qkv,
                                b=b,
                                a=a,
                                conv_state=cs,
                                recurrent_state=rs,
                                conv_weight=cw,
                                conv_bias=None,
                                a_log=a_log,
                                dt_bias=dtb,
                                query_start_loc=qsl,
                                state_indices=si,
                                distribution=dist,
                                seq_lens=sl,
                                read_offsets=ro if num_spec_tokens > 0 else None,
                                n_kq=n_kq,
                                n_v=n_v,
                                d_k=d_k,
                                d_v=d_v,
                                kernel_size=kernel_size,
                                num_spec_tokens=num_spec_tokens,
                                attention_mode=mode,
                                gate_lower_bound=gate_lower_bound,
                                batched_only=True,
                            )
                        )
                    )
                    exported = export.export(fn, platforms=("tpu",))(*args)
                    self.assertIn("tpu_custom_call", exported.mlir_module())


@unittest.skipIf(not _has_jax(), "Requires JAX")
class TestGDNStatePipelineRace(CustomTestCase):
    """CPU interpret-mode vector-clock race detection on the state pipeline."""

    def _races_per_call(self, num_spec_tokens: int) -> list[bool]:
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import AbstractDevice, AbstractMesh, use_abstract_mesh

        from sglang_tpu.attention.pallas.gdn import wrapper

        n_kq, n_v, d_k, d_v, kernel_size = 1, 2, 128, 128, 4
        dim = 2 * n_kq * d_k + n_v * d_v
        window = num_spec_tokens + 1
        # 6 decode/verify sequences at tile 2 (step 2 reuses step 0's slot),
        # then 3 one-token PER_SEQ tiles that do the same.
        num_decode, num_seqs = 6, 9
        lengths = [window] * num_decode + [1] * (num_seqs - num_decode)
        num_tokens = sum(lengths)
        num_blocks = num_seqs * window

        cpu = jax.devices("cpu")[0]
        with jax.default_device(cpu):
            rngs = iter(jax.random.split(jax.random.key(0), 9))
            qkv = jax.random.normal(next(rngs), (num_tokens, dim), jnp.bfloat16)
            b = jax.random.normal(next(rngs), (num_tokens, n_v), jnp.bfloat16)
            a = jax.random.normal(next(rngs), (num_tokens, n_v), jnp.bfloat16)
            conv_w = jax.random.normal(next(rngs), (dim, 1, kernel_size), jnp.bfloat16)
            conv_b = jax.random.normal(next(rngs), (dim,), jnp.bfloat16)
            a_log = jax.random.normal(next(rngs), (n_v,), jnp.float32)
            dt_bias = jax.random.normal(next(rngs), (n_v,), jnp.float32)
            init_conv = jax.random.normal(
                next(rngs), (num_blocks, kernel_size - 1, dim), jnp.bfloat16
            )
            init_rec = jax.random.normal(
                next(rngs), (num_blocks, n_v, d_k, d_v), jnp.float32
            )
            q_loc = jnp.array(np.concatenate([[0], np.cumsum(lengths)]), jnp.int32)
            read_offsets = None
            if num_spec_tokens:
                read_offsets = jnp.array(
                    [s % window for s in range(num_seqs)], jnp.int32
                )

        # jax has no InterpretParams.on_race; read each pallas_call's verdict
        # before its clean-up barrier drops the shared state.
        mosaic_interpret = sys.modules[pltpu.reset_tpu_interpret_mode_state.__module__]
        races_per_call: list[bool] = []
        orig_clear = mosaic_interpret._clear_shared_memory

        def _record_and_clear():
            races = mosaic_interpret.races
            if races is not None:
                races_per_call.append(bool(races.races_found))
            orig_clear()

        mesh = AbstractMesh(
            (), (), (), abstract_device=AbstractDevice("TPU7x", 1, "tpu")
        )
        pltpu.reset_tpu_interpret_mode_state()
        mosaic_interpret._clear_shared_memory = _record_and_clear
        try:
            with (
                jax.default_device(cpu),
                use_abstract_mesh(mesh),
                pltpu.force_tpu_interpret_mode(
                    pltpu.InterpretParams(
                        detect_races=True,
                        dma_execution_mode="eager",
                        skip_floating_point_ops=False,
                        vector_clock_size=128,
                    )
                ),
            ):
                (conv_out, rec_out), out = wrapper.fused_conv1d_gdn(
                    qkv=qkv,
                    b=b,
                    a=a,
                    conv_state=init_conv,
                    recurrent_state=init_rec,
                    conv_weight=conv_w,
                    conv_bias=conv_b,
                    a_log=a_log,
                    dt_bias=dt_bias,
                    query_start_loc=q_loc,
                    state_indices=jnp.arange(num_seqs, dtype=jnp.int32) * window,
                    distribution=jnp.array(
                        [num_decode, num_seqs, num_seqs], dtype=jnp.int32
                    ),
                    seq_lens=jnp.full((num_seqs,), 11, dtype=jnp.int32),
                    read_offsets=read_offsets,
                    n_kq=n_kq,
                    n_v=n_v,
                    d_k=d_k,
                    d_v=d_v,
                    kernel_size=kernel_size,
                    num_spec_tokens=num_spec_tokens,
                    decode_tile_size=2,
                    # Interpret mode cannot reshape refs on the C > 1 chunked
                    # path; one-token prefills run at C = 1.
                    mixed_tile_size=1,
                )
                jax.block_until_ready((conv_out, rec_out, out))
        finally:
            mosaic_interpret._clear_shared_memory = orig_clear
            pltpu.reset_tpu_interpret_mode_state()
        return races_per_call

    def test_state_pipeline_has_no_dma_race(self):
        for num_spec_tokens in (0, 7):
            with self.subTest(num_spec_tokens=num_spec_tokens):
                races = self._races_per_call(num_spec_tokens)
                # One verdict per pallas_call: the batched and PER_SEQ kernels.
                self.assertEqual(len(races), 2, races)
                self.assertFalse(any(races), f"DMA race per pallas_call: {races}")


if __name__ == "__main__":
    unittest.main()
