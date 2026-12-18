"""SGLANG_TPU_MUSE_KERNEL_A1_PARTS / A1_AG_UNDER_D give the same A1 inputs and outputs.

Runs the Pallas kernels in TPU interpret mode on one JAX CPU device (a 1-rank "model"
mesh, so the all-gathers are identities and only the row bookkeeping is under test):

* Kernel D run as two row ranges (the AG_UNDER_D split, second call writing new_stream in
  place) gives the full call's new_stream, and its gathered first rows plus the remaining
  rows are the full call's next_attn_in, bit for bit. That is the next layer's A1 input.
* A1 (v5x4 two-half body) with uneven parts 2,3,2,1, and with part 0 handed in already
  gathered (the AG_UNDER_D op), gives the equal-parts outputs bit for bit.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

import contextlib
import functools
import unittest
from unittest import mock

import numpy as np

from sglang.test.test_utils import CustomTestCase


@contextlib.contextmanager
def _interpret_on_cpu():
    import jax
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu

    real = pl.pallas_call

    def interpret(*args, **kwargs):
        kwargs["interpret"] = pltpu.InterpretParams()
        return real(*args, **kwargs)

    with mock.patch.object(pl, "pallas_call", interpret):
        with jax.default_device(jax.devices("cpu")[0]):
            yield


def _one_rank_shard_map(body, n_in: int, n_out: int):
    import jax
    from jax.sharding import PartitionSpec as P

    mesh = jax.sharding.Mesh(np.array(jax.devices("cpu")[:1]), ("model",))
    return jax.jit(
        jax.shard_map(
            body,
            mesh=mesh,
            in_specs=(P("model"),) * n_in,
            out_specs=(P("model"),) * n_out,
            check_vma=False,
        )
    )


def _assert_bits_equal(test, a, b):
    a, b = np.asarray(a), np.asarray(b)
    test.assertEqual(a.shape, b.shape)
    test.assertEqual(a.dtype, b.dtype)
    test.assertTrue(np.array_equal(a.view(np.uint8), b.view(np.uint8)))


class TestMuseA1AgUnderD(CustomTestCase):
    def test_kernel_d_row_split_gives_full_next_attn_in(self):
        import jax
        import jax.numpy as jnp

        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.kernel_d import (
            pallas_combine_unpool_residual_nextnorm_4slab,
        )
        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels.pipeline import (
            _d_with_next_in_gather,
        )

        t_local, topk, rows0, n_src = 192, 8, 64, 512
        keys = jax.random.split(jax.random.key(0), 8)
        args = (
            jax.random.normal(keys[0], (n_src, 32, 128), jnp.float32).astype(
                jnp.bfloat16
            ),
            jax.random.randint(keys[1], (t_local, topk), 0, n_src, jnp.int32),
            jax.random.uniform(keys[2], (t_local, topk), jnp.float32).astype(
                jnp.bfloat16
            ),
            jax.random.normal(keys[3], (t_local, 8192), jnp.float32),
            (jax.random.normal(keys[4], (4096, 8192), jnp.float32) * 0.1).astype(
                jnp.float8_e4m3fn
            ),
            jnp.full((8192,), 0.02, jnp.float32),
            jax.random.normal(keys[5], (8192,), jnp.float32) * 0.1,
            jnp.full((8192,), 0.9, jnp.float32),
            jnp.full((8192,), 1.1, jnp.float32),
            jax.random.normal(keys[6], (8192,), jnp.float32) * 0.1,
        )
        d_fn = functools.partial(
            pallas_combine_unpool_residual_nextnorm_4slab, tok_tile=64
        )
        # Per-rank blocks of the replicated inputs: add the leading mesh dim.
        stacked = tuple(a[None] for a in args)

        def full(*xs):
            stream, next_in = d_fn(*(x[0] for x in xs))
            return stream[None], next_in[None]

        def split(*xs):
            stream, rest, gathered = _d_with_next_in_gather(
                d_fn=d_fn,
                d_args=tuple(x[0] for x in xs),
                rows0=rows0,
                split=True,
                axis_name="model",
            )
            return stream[None], rest[None], gathered[None]

        with _interpret_on_cpu():
            ref_stream, ref_next = _one_rank_shard_map(full, 10, 2)(*stacked)
            stream, rest, gathered = _one_rank_shard_map(split, 10, 3)(*stacked)
        _assert_bits_equal(self, stream, ref_stream)
        self.assertEqual(gathered.shape, (1, 1, rows0, 8192))
        _assert_bits_equal(
            self, jnp.concatenate([gathered[0, 0], rest[0]]), ref_next[0]
        )

    def test_native_single_kv_head_matches_duplicated_heads(self):
        import jax
        import jax.numpy as jnp

        from sglang_tpu.muse_prefill_kernels.attn_kernels import kernel_a1, reference

        # A TP16 shard stores one K and one V in the same 128 lanes. In the
        # two-head control K and V occupy separate tiles.
        t, hidden, q_size = 256, 256, 512
        keys = jax.random.split(jax.random.key(721), 4)
        x = jax.random.normal(keys[0], (t, hidden)).astype(jnp.bfloat16)
        w = jax.random.normal(keys[1], (hidden, 2 * q_size + 128)).astype(
            jnp.float8_e4m3fn
        )
        scales = jax.random.uniform(keys[2], (1, w.shape[1]), minval=0.1, maxval=0.5)
        theta = jax.random.normal(keys[3], (t, 32))
        _, cos, sin = reference.build_batch_cos_sin_128(
            jnp.arange(t), jnp.cos(theta), jnp.sin(theta)
        )

        def duplicate_kv(x):
            qg, k, v = jnp.split(x, (2 * q_size, 2 * q_size + 64), axis=-1)
            return jnp.concatenate((qg, k, k, v, v), axis=-1)

        def run(w, scales, heads):
            return kernel_a1.pallas_qkvg_qk_rope_kv(
                x, w, scales, cos, sin, 8, heads, k_scale=0.7, v_scale=1.3, bk=hidden
            )

        with _interpret_on_cpu():
            q, gate, kv = run(w, scales, 1)
            q2, gate2, kv2 = run(duplicate_kv(w), duplicate_kv(scales), 2)
        _assert_bits_equal(self, q, q2)
        _assert_bits_equal(self, gate, gate2)
        _assert_bits_equal(self, kv[:, :64], kv2[:, :64])
        _assert_bits_equal(self, kv[:, 64:], kv2[:, 128:192])

    def test_a1_uneven_parts_and_gathered_part0_match_equal_parts(self):
        import jax
        import jax.numpy as jnp

        from sglang_tpu.muse_prefill_kernels.integration import (
            _a1_body,
            _a1_first_rows,
        )

        h_q, h_kv, k_dim, t_shard, parts = 4, 2, 256, 1024, (2, 3, 2, 1)
        n_dim = 2 * h_q * 64 + 2 * h_kv * 64
        keys = jax.random.split(jax.random.key(1), 4)
        x = jax.random.normal(keys[0], (t_shard, k_dim), jnp.float32).astype(
            jnp.bfloat16
        )
        w = (jax.random.normal(keys[1], (k_dim, n_dim), jnp.float32) * 0.1).astype(
            jnp.float8_e4m3fn
        )
        w_scale = jnp.full((1, n_dim), 0.05, jnp.float32)
        angle = jax.random.uniform(keys[2], (t_shard, 128), jnp.float32) * 3.0
        cos, sin = jnp.cos(angle), jnp.sin(angle)
        rows0 = _a1_first_rows(t_shard, variant="v5x4", parts=parts)
        self.assertEqual(rows0, 256)

        def run(**kw):
            body = _a1_body(h_q, h_kv, "v5x4", **kw)
            return _one_rank_shard_map(body, 5, 3)(x, w, w_scale, cos, sin)

        with _interpret_on_cpu():
            ref = run()
            uneven = run(parts=parts)
            body = _a1_body(h_q, h_kv, "v5x4", parts=parts, ag_under_d=True)
            # [tp, rows0, H] per rank, as kernel D's tiled=False all-gather emits it.
            ag0 = x[None, :rows0]
            agd = _one_rank_shard_map(body, 6, 3)(ag0, x[rows0:], w, w_scale, cos, sin)
        for r, u, a in zip(ref, uneven, agd):
            _assert_bits_equal(self, u, r)
            _assert_bits_equal(self, a, r)

    def test_d_4slab_step0_gather_first_zs_parity_and_aot(self):
        import gc
        import os

        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        env_on = {
            "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
            "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
            "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
            "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        }
        env_off = dict(env_on, SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP="0")
        rng = np.random.default_rng(20261209)
        t_tok, topk, n2, lanes, h_dim, he_dim = 256, 8, 32, 128, 8192, 4096
        out_fp8 = jnp.asarray(
            (rng.standard_normal((t_tok * topk, n2, lanes)) * 0.2).astype(np.float32),
            jnp.float8_e4m3fn,
        )
        out_bf16 = jnp.asarray(
            (rng.standard_normal((t_tok * topk, n2, lanes)) * 0.2).astype(np.float32),
            jnp.bfloat16,
        )
        inv_p = jnp.asarray(
            np.broadcast_to(
                np.arange(topk, dtype=np.int32)[None, :], (t_tok, topk)
            )
            + np.arange(t_tok, dtype=np.int32)[:, None] * topk
        )
        tw = jnp.asarray(
            rng.uniform(0.05, 0.2, (t_tok, topk)).astype(np.float32), jnp.bfloat16
        )
        smid = jnp.asarray(rng.standard_normal((t_tok, h_dim)).astype(np.float32))
        wu = jnp.asarray(
            (rng.standard_normal((he_dim, h_dim)) * 0.15).astype(np.float32),
            jnp.float8_e4m3fn,
        )
        wusc = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        pf = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        af = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        bf = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        ni = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)

        real_pc = pl.pallas_call

        def _nan_interp(*args, **kwargs):
            kwargs["interpret"] = pltpu.InterpretParams(
                detect_races=True, uninitialized_memory="nan"
            )
            return real_pc(*args, **kwargs)

        try:
            with (
                mock.patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
                mock.patch.object(pl, "pallas_call", _nan_interp),
            ):
                for out_t, dt_sfp8 in ((out_fp8, True), (out_bf16, False)):
                    with mock.patch.dict(os.environ, env_off):
                        ref_o = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            out_t,
                            inv_p,
                            tw,
                            smid,
                            wu,
                            wusc,
                            pf,
                            af,
                            bf,
                            ni,
                            tok_tile=128,
                            fp8_unpool=True,
                            emit_static_fp8_attn_in=dt_sfp8,
                            scrub_mxu_nan=False,
                        )
                    with mock.patch.dict(os.environ, env_on):
                        got_o = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            out_t,
                            inv_p,
                            tw,
                            smid,
                            wu,
                            wusc,
                            pf,
                            af,
                            bf,
                            ni,
                            tok_tile=128,
                            fp8_unpool=True,
                            emit_static_fp8_attn_in=dt_sfp8,
                            scrub_mxu_nan=False,
                        )
                    for ref_x, got_x in zip(ref_o, got_o):
                        _assert_bits_equal(self, got_x, ref_x)

            sd = jax.ShapeDtypeStruct
            with (
                mock.patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
                mock.patch.dict(os.environ, env_on),
            ):
                topo = topologies.get_topology_desc(
                    platform="tpu", topology_name="tpu7x=2x2x2"
                )
                sh0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
                for dt_in, sfp8, nr, imem_cap in (
                    (jnp.float8_e4m3fn, True, 2048, 1_900_000),
                    (jnp.bfloat16, False, 256, 1_900_000),
                ):
                    low = (
                        jax.jit(
                            lambda ob, ip, w, sm, wu_, ws_, pf_, af_, bf_, ni_: (
                                kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                    ob,
                                    ip,
                                    w,
                                    sm,
                                    wu_,
                                    ws_,
                                    pf_,
                                    af_,
                                    bf_,
                                    ni_,
                                    tok_tile=128,
                                    fp8_unpool=True,
                                    emit_static_fp8_attn_in=sfp8,
                                    scrub_mxu_nan=False,
                                )
                            )
                        )
                        .trace(
                            sd((nr * 8, 32, 128), dt_in, sharding=sh0),
                            sd((nr, 8), jnp.int32, sharding=sh0),
                            sd((nr, 8), jnp.bfloat16, sharding=sh0),
                            sd((nr, 8192), jnp.float32, sharding=sh0),
                            sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                        )
                        .lower(lowering_platforms=("tpu",))
                    )
                    imem = int(
                        getattr(
                            low.compile().memory_analysis(),
                            "generated_code_size_in_bytes",
                            -1,
                        )
                    )
                    self.assertGreater(imem, 0)
                    self.assertLessEqual(imem, imem_cap)
                    del low
        finally:
            jax.clear_caches()
            gc.collect()

    def test_d_w2_4slab_bf16_and_zs_ovlp_out_parity_and_aot(self):
        import gc
        import os

        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        env_on = {
            "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
            "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
            "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
            "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        }
        env_t64 = dict(env_on, SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE="64")
        rng = np.random.default_rng(20261210)
        t_tok, topk, n2, lanes, h_dim, he_dim = 256, 8, 32, 128, 8192, 4096
        out_fp8 = jnp.asarray(
            (rng.standard_normal((t_tok * topk, n2, lanes)) * 0.2).astype(np.float32),
            jnp.float8_e4m3fn,
        )
        out_bf16 = jnp.asarray(
            (rng.standard_normal((t_tok * topk, n2, lanes)) * 0.2).astype(np.float32),
            jnp.bfloat16,
        )
        inv_p = jnp.asarray(
            np.broadcast_to(
                np.arange(topk, dtype=np.int32)[None, :], (t_tok, topk)
            )
            + np.arange(t_tok, dtype=np.int32)[:, None] * topk
        )
        tw = jnp.asarray(
            rng.uniform(0.05, 0.2, (t_tok, topk)).astype(np.float32), jnp.bfloat16
        )
        smid_f32 = jnp.asarray(rng.standard_normal((t_tok, h_dim)).astype(np.float32))
        smid_bf16 = smid_f32.astype(jnp.bfloat16)
        wu = jnp.asarray(
            (rng.standard_normal((he_dim, h_dim)) * 0.15).astype(np.float32),
            jnp.float8_e4m3fn,
        )
        wusc = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        pf = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        af = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        bf = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        ni = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)

        real_pc = pl.pallas_call
        seen_names: list[str] = []

        def _nan_interp(*args, **kwargs):
            seen_names.append(str(kwargs.get("name", "")))
            kwargs["interpret"] = pltpu.InterpretParams(
                detect_races=True, uninitialized_memory="nan"
            )
            return real_pc(*args, **kwargs)

        try:
            with (
                mock.patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
                mock.patch.object(pl, "pallas_call", _nan_interp),
            ):
                for sbf16, smid_in in ((False, smid_f32), (True, smid_bf16)):
                    with mock.patch.dict(os.environ, env_on):
                        seen_names.clear()
                        out_4s = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            out_fp8,
                            inv_p,
                            tw,
                            smid_in,
                            wu,
                            wusc,
                            pf,
                            af,
                            bf,
                            ni,
                            tok_tile=128,
                            zero_spill=False,
                            fp8_unpool=True,
                            emit_static_fp8_attn_in=False,
                            scrub_mxu_nan=False,
                            stream_bf16=sbf16,
                        )
                        self.assertEqual(len(seen_names), 1)
                        self.assertIn(
                            "pallas_d_combine_unpool_4slab_t128", seen_names[0]
                        )

                        seen_names.clear()
                        out_zs = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            out_fp8,
                            inv_p,
                            tw,
                            smid_in,
                            wu,
                            wusc,
                            pf,
                            af,
                            bf,
                            ni,
                            tok_tile=128,
                            zero_spill=True,
                            fp8_unpool=True,
                            emit_static_fp8_attn_in=False,
                            scrub_mxu_nan=False,
                            stream_bf16=sbf16,
                        )
                        self.assertEqual(len(seen_names), 1)
                        self.assertIn(
                            "pallas_d_combine_4slab_v3_t128", seen_names[0]
                        )

                    with mock.patch.dict(os.environ, env_t64):
                        out_ref = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            out_fp8,
                            inv_p,
                            tw,
                            smid_in,
                            wu,
                            wusc,
                            pf,
                            af,
                            bf,
                            ni,
                            tok_tile=64,
                            zero_spill=False,
                            fp8_unpool=True,
                            emit_static_fp8_attn_in=False,
                            scrub_mxu_nan=False,
                            stream_bf16=sbf16,
                        )
                    for got_x, ref_x in zip(out_4s, out_ref):
                        _assert_bits_equal(self, got_x, ref_x)
                    for got_x, ref_x in zip(out_zs, out_ref):
                        _assert_bits_equal(self, got_x, ref_x)

                    # Verify num_steps=1 (nr=128) routes to _d_4slab_kernel cleanly and matches slice 0:128,
                    # and verify partial-row out_row_start=128 in-place alias path on _d_4slab_zs_kernel.
                    with mock.patch.dict(os.environ, env_on):
                        seen_names.clear()
                        out_128 = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            out_fp8[: 128 * topk],
                            inv_p[:128],
                            tw[:128],
                            smid_in[:128],
                            wu,
                            wusc,
                            pf,
                            af,
                            bf,
                            ni,
                            tok_tile=128,
                            zero_spill=False,
                            fp8_unpool=True,
                            emit_static_fp8_attn_in=False,
                            scrub_mxu_nan=False,
                            stream_bf16=sbf16,
                        )
                        self.assertEqual(len(seen_names), 1)
                        self.assertIn(
                            "pallas_d_combine_unpool_4slab_t128", seen_names[0]
                        )
                        _assert_bits_equal(self, out_128[0], out_ref[0][:128])
                        _assert_bits_equal(self, out_128[1], out_ref[1][:128])

                        seen_names.clear()
                        ns_init = jnp.zeros_like(out_ref[0])
                        ni_init = jnp.zeros_like(out_ref[1])
                        out_p0 = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            out_fp8,
                            inv_p,
                            tw,
                            smid_in,
                            wu,
                            wusc,
                            pf,
                            af,
                            bf,
                            ni,
                            tok_tile=128,
                            zero_spill=True,
                            fp8_unpool=True,
                            emit_static_fp8_attn_in=False,
                            row_start=0,
                            num_rows=128,
                            stream_out=ns_init,
                            out_row_start=0,
                            out_total_rows=256,
                            next_in_out=ni_init,
                            scrub_mxu_nan=False,
                            stream_bf16=sbf16,
                        )
                        out_p1 = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            out_fp8,
                            inv_p,
                            tw,
                            smid_in,
                            wu,
                            wusc,
                            pf,
                            af,
                            bf,
                            ni,
                            tok_tile=128,
                            zero_spill=True,
                            fp8_unpool=True,
                            emit_static_fp8_attn_in=False,
                            row_start=128,
                            num_rows=128,
                            stream_out=out_p0[0],
                            out_row_start=128,
                            out_total_rows=256,
                            next_in_out=out_p0[1],
                            scrub_mxu_nan=False,
                            stream_bf16=sbf16,
                        )
                        _assert_bits_equal(self, out_p1[0], out_ref[0])
                        _assert_bits_equal(self, out_p1[1], out_ref[1])

                # Guard checks: bf16 out_buf + d_fast_dma + stream_bf16=False uses w6_fast;
                # stream_bf16=True (VMEM guard), blk512 unpool, and emit_fp8_attn_in stay unchanged.
                with mock.patch.dict(os.environ, env_on):
                    seen_names.clear()
                    kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                        out_bf16,
                        inv_p,
                        tw,
                        smid_f32,
                        wu,
                        wusc,
                        pf,
                        af,
                        bf,
                        ni,
                        tok_tile=128,
                        fp8_unpool=True,
                        emit_static_fp8_attn_in=False,
                        scrub_mxu_nan=False,
                    )
                    self.assertIn("pallas_d_combine_unpool_4slab_t128", seen_names[-1])

                    seen_names.clear()
                    kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                        out_bf16,
                        inv_p,
                        tw,
                        smid_bf16,
                        wu,
                        wusc,
                        pf,
                        af,
                        bf,
                        ni,
                        tok_tile=128,
                        fp8_unpool=True,
                        emit_static_fp8_attn_in=False,
                        scrub_mxu_nan=False,
                        stream_bf16=True,
                    )
                    self.assertIn("pallas_d_combine_4slab_v3_t128", seen_names[-1])

                    seen_names.clear()
                    kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                        out_fp8,
                        inv_p,
                        tw,
                        smid_f32,
                        wu,
                        wusc,
                        pf,
                        af,
                        bf,
                        ni,
                        tok_tile=128,
                        fp8_unpool=True,
                        fp8_unpool_qbs=512,
                        emit_static_fp8_attn_in=False,
                        scrub_mxu_nan=False,
                    )
                    self.assertIn("pallas_d_combine_unpool_4slab_t64", seen_names[-1])

                    seen_names.clear()
                    kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                        out_fp8,
                        inv_p,
                        tw,
                        smid_f32,
                        wu,
                        wusc,
                        pf,
                        af,
                        bf,
                        ni,
                        tok_tile=128,
                        fp8_unpool=True,
                        emit_fp8_attn_in=True,
                        emit_static_fp8_attn_in=False,
                        scrub_mxu_nan=False,
                    )
                    self.assertIn("pallas_d_combine_unpool_4slab_t64", seen_names[-1])

            sd = jax.ShapeDtypeStruct
            with (
                mock.patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
                mock.patch.dict(os.environ, env_on),
            ):
                topo = topologies.get_topology_desc(
                    platform="tpu", topology_name="tpu7x=2x2x2"
                )
                sh0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
                for dt_in, sbf16, zs_f, nr, imem_cap in (
                    (jnp.float8_e4m3fn, False, False, 256, 1_900_000),
                    (jnp.float8_e4m3fn, True, False, 256, 1_900_000),
                    (jnp.float8_e4m3fn, False, True, 256, 1_900_000),
                    (jnp.float8_e4m3fn, True, True, 256, 1_900_000),
                    (jnp.float8_e4m3fn, False, False, 128, 1_900_000),
                    (jnp.float8_e4m3fn, True, False, 128, 1_900_000),
                    (jnp.bfloat16, False, False, 256, 1_900_000),
                ):
                    sm_dt = jnp.bfloat16 if sbf16 else jnp.float32
                    low = (
                        jax.jit(
                            lambda ob, ip, w, sm, wu_, ws_, pf_, af_, bf_, ni_: (
                                kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                    ob,
                                    ip,
                                    w,
                                    sm,
                                    wu_,
                                    ws_,
                                    pf_,
                                    af_,
                                    bf_,
                                    ni_,
                                    tok_tile=128,
                                    zero_spill=zs_f,
                                    fp8_unpool=True,
                                    emit_static_fp8_attn_in=False,
                                    scrub_mxu_nan=False,
                                    stream_bf16=sbf16,
                                )
                            )
                        )
                        .trace(
                            sd((nr * 8, 32, 128), dt_in, sharding=sh0),
                            sd((nr, 8), jnp.int32, sharding=sh0),
                            sd((nr, 8), jnp.bfloat16, sharding=sh0),
                            sd((nr, 8192), sm_dt, sharding=sh0),
                            sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                        )
                        .lower(lowering_platforms=("tpu",))
                    )
                    imem = int(
                        getattr(
                            low.compile().memory_analysis(),
                            "generated_code_size_in_bytes",
                            -1,
                        )
                    )
                    self.assertGreater(imem, 0)
                    self.assertLessEqual(imem, imem_cap)
                    del low
        finally:
            jax.clear_caches()
            gc.collect()

    def test_d_w3_p34_r64_p4_r32_1024_parity_and_aot(self):
        import gc
        import os

        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        env_on = {
            "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
            "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
            "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
            "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        }
        env_t64 = dict(env_on, SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE="64")
        rng = np.random.default_rng(20261211)
        t_tok, topk, n2, lanes, h_dim, he_dim = 256, 8, 32, 128, 8192, 4096
        out_fp8 = jnp.asarray(
            (rng.standard_normal((t_tok * topk, n2, lanes)) * 0.25).astype(np.float32),
            jnp.float8_e4m3fn,
        )
        inv_p = jnp.asarray(
            np.broadcast_to(
                np.arange(topk, dtype=np.int32)[None, :], (t_tok, topk)
            )
            + np.arange(t_tok, dtype=np.int32)[:, None] * topk
        )
        tw = jnp.asarray(
            rng.uniform(0.05, 0.2, (t_tok, topk)).astype(np.float32), jnp.bfloat16
        )
        smid_f32 = jnp.asarray(rng.standard_normal((t_tok, h_dim)).astype(np.float32))
        smid_bf16 = smid_f32.astype(jnp.bfloat16)
        wu = jnp.asarray(
            (rng.standard_normal((he_dim, h_dim)) * 0.15).astype(np.float32),
            jnp.float8_e4m3fn,
        )
        wusc = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        pf = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        af = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        bf = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        ni = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)

        real_pc = pl.pallas_call
        seen_names: list[str] = []

        def _nan_interp(*args, **kwargs):
            seen_names.append(str(kwargs.get("name", "")))
            kwargs["interpret"] = pltpu.InterpretParams(
                detect_races=True, uninitialized_memory="nan"
            )
            return real_pc(*args, **kwargs)

        try:
            with (
                mock.patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
                mock.patch.object(pl, "pallas_call", _nan_interp),
            ):
                for sbf16, smid_in in ((False, smid_f32), (True, smid_bf16)):
                    with mock.patch.dict(os.environ, env_on):
                        seen_names.clear()
                        out_4s = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            out_fp8,
                            inv_p,
                            tw,
                            smid_in,
                            wu,
                            wusc,
                            pf,
                            af,
                            bf,
                            ni,
                            tok_tile=128,
                            zero_spill=False,
                            fp8_unpool=True,
                            emit_static_fp8_attn_in=False,
                            scrub_mxu_nan=False,
                            stream_bf16=sbf16,
                        )
                        self.assertEqual(len(seen_names), 1)
                        self.assertIn(
                            "pallas_d_combine_unpool_4slab_t128", seen_names[0]
                        )

                    with mock.patch.dict(os.environ, env_t64):
                        out_ref = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            out_fp8,
                            inv_p,
                            tw,
                            smid_in,
                            wu,
                            wusc,
                            pf,
                            af,
                            bf,
                            ni,
                            tok_tile=64,
                            zero_spill=False,
                            fp8_unpool=True,
                            emit_static_fp8_attn_in=False,
                            scrub_mxu_nan=False,
                            stream_bf16=sbf16,
                        )
                    for got_x, ref_x in zip(out_4s, out_ref):
                        _assert_bits_equal(self, got_x, ref_x)

            sd = jax.ShapeDtypeStruct
            with (
                mock.patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
                mock.patch.dict(os.environ, env_on),
            ):
                topo = topologies.get_topology_desc(
                    platform="tpu", topology_name="tpu7x=2x2x2"
                )
                sh0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
                for sbf16, nr, imem_cap in (
                    (False, 256, 1_900_000),
                    (True, 256, 1_900_000),
                    (False, 4096, 1_900_000),
                    (True, 4096, 1_900_000),
                ):
                    sm_dt = jnp.bfloat16 if sbf16 else jnp.float32
                    low = (
                        jax.jit(
                            lambda ob, ip, w, sm, wu_, ws_, pf_, af_, bf_, ni_: (
                                kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                    ob,
                                    ip,
                                    w,
                                    sm,
                                    wu_,
                                    ws_,
                                    pf_,
                                    af_,
                                    bf_,
                                    ni_,
                                    tok_tile=128,
                                    zero_spill=False,
                                    fp8_unpool=True,
                                    emit_static_fp8_attn_in=False,
                                    scrub_mxu_nan=False,
                                    stream_bf16=sbf16,
                                )
                            )
                        )
                        .trace(
                            sd((nr * 8, 32, 128), jnp.float8_e4m3fn, sharding=sh0),
                            sd((nr, 8), jnp.int32, sharding=sh0),
                            sd((nr, 8), jnp.bfloat16, sharding=sh0),
                            sd((nr, 8192), sm_dt, sharding=sh0),
                            sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                        )
                        .lower(lowering_platforms=("tpu",))
                    )
                    imem = int(
                        getattr(
                            low.compile().memory_analysis(),
                            "generated_code_size_in_bytes",
                            -1,
                        )
                    )
                    self.assertGreater(imem, 0)
                    self.assertLessEqual(imem, imem_cap)
                    del low
        finally:
            jax.clear_caches()
            gc.collect()

    def test_d_w4_p2_sn2048_and_p3_tiling_parity_and_aot(self):
        import gc
        import os

        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        env_on = {
            "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
            "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
            "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
            "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        }
        env_t64 = dict(env_on, SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE="64")
        rng = np.random.default_rng(20261217)
        topk, n2, lanes, h_dim, he_dim = 8, 32, 128, 8192, 4096
        wu = jnp.asarray(
            (rng.standard_normal((he_dim, h_dim)) * 0.15).astype(np.float32),
            jnp.float8_e4m3fn,
        )
        wusc = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        pf = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        af = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        bf = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        ni = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)

        real_pc = pl.pallas_call
        seen_names: list[str] = []

        def _nan_interp(*args, **kwargs):
            seen_names.append(str(kwargs.get("name", "")))
            kwargs["interpret"] = pltpu.InterpretParams(
                detect_races=True, uninitialized_memory="nan"
            )
            return real_pc(*args, **kwargs)

        try:
            with (
                mock.patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
                mock.patch.object(pl, "pallas_call", _nan_interp),
            ):
                # Cover all 3 w4 regimes in interpret: chunk_size=256 (p3=128x512, p2=512),
                # chunk_size=2048 (p3=32x1024, p2=512), chunk_size=3072 (p3=32x1024, p2=2048).
                for cs, nr in ((256, 256), (2048, 256), (3072, 256)):
                    out_fp8 = jnp.asarray(
                        (rng.standard_normal((nr * topk, n2, lanes)) * 0.25).astype(
                            np.float32
                        ),
                        jnp.float8_e4m3fn,
                    )
                    inv_p_row = (
                        np.broadcast_to(
                            np.arange(topk, dtype=np.int32)[None, :], (nr, topk)
                        )
                        + np.arange(nr, dtype=np.int32)[:, None] * topk
                    )
                    inv_p = jnp.asarray(
                        np.resize(inv_p_row, (cs, topk)).astype(np.int32)
                    )
                    tw = jnp.asarray(
                        rng.uniform(0.05, 0.2, (cs, topk)).astype(np.float32),
                        jnp.bfloat16,
                    )
                    smid_f32 = jnp.asarray(
                        rng.standard_normal((cs, h_dim)).astype(np.float32)
                    )
                    smid_bf16 = smid_f32.astype(jnp.bfloat16)
                    for sbf16, smid_in in ((False, smid_f32), (True, smid_bf16)):
                        with mock.patch.dict(os.environ, env_on):
                            seen_names.clear()
                            out_4s = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                out_fp8,
                                inv_p,
                                tw,
                                smid_in,
                                wu,
                                wusc,
                                pf,
                                af,
                                bf,
                                ni,
                                tok_tile=128,
                                zero_spill=False,
                                fp8_unpool=True,
                                emit_static_fp8_attn_in=False,
                                row_start=0,
                                num_rows=nr,
                                out_row_start=0,
                                out_total_rows=nr,
                                scrub_mxu_nan=False,
                                stream_bf16=sbf16,
                            )
                            self.assertEqual(len(seen_names), 1)
                            self.assertIn(
                                "pallas_d_combine_unpool_4slab_t128", seen_names[0]
                            )
                        with mock.patch.dict(os.environ, env_t64):
                            out_ref = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                out_fp8,
                                inv_p,
                                tw,
                                smid_in,
                                wu,
                                wusc,
                                pf,
                                af,
                                bf,
                                ni,
                                tok_tile=64,
                                zero_spill=False,
                                fp8_unpool=True,
                                emit_static_fp8_attn_in=False,
                                row_start=0,
                                num_rows=nr,
                                out_row_start=0,
                                out_total_rows=nr,
                                scrub_mxu_nan=False,
                                stream_bf16=sbf16,
                            )
                        for got_x, ref_x in zip(out_4s, out_ref):
                            _assert_bits_equal(self, got_x, ref_x)

            sd = jax.ShapeDtypeStruct
            with (
                mock.patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
                mock.patch.dict(os.environ, env_on),
            ):
                topo = topologies.get_topology_desc(
                    platform="tpu", topology_name="tpu7x=2x2x2"
                )
                sh0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
                for sbf16, nr, imem_cap in (
                    (False, 1024, 1_900_000),
                    (True, 1024, 1_900_000),
                    (False, 2048, 1_900_000),
                    (True, 2048, 1_900_000),
                    (False, 3072, 1_900_000),
                    (False, 4096, 1_900_000),
                    (True, 4096, 1_900_000),
                ):
                    sm_dt = jnp.bfloat16 if sbf16 else jnp.float32
                    low = (
                        jax.jit(
                            lambda ob, ip, w, sm, wu_, ws_, pf_, af_, bf_, ni_: (
                                kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                    ob,
                                    ip,
                                    w,
                                    sm,
                                    wu_,
                                    ws_,
                                    pf_,
                                    af_,
                                    bf_,
                                    ni_,
                                    tok_tile=128,
                                    zero_spill=False,
                                    fp8_unpool=True,
                                    emit_static_fp8_attn_in=False,
                                    scrub_mxu_nan=False,
                                    stream_bf16=sbf16,
                                )
                            )
                        )
                        .trace(
                            sd((nr * 8, 32, 128), jnp.float8_e4m3fn, sharding=sh0),
                            sd((nr, 8), jnp.int32, sharding=sh0),
                            sd((nr, 8), jnp.bfloat16, sharding=sh0),
                            sd((nr, 8192), sm_dt, sharding=sh0),
                            sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                        )
                        .lower(lowering_platforms=("tpu",))
                    )
                    imem = int(
                        getattr(
                            low.compile().memory_analysis(),
                            "generated_code_size_in_bytes",
                            -1,
                        )
                    )
                    self.assertGreater(imem, 0)
                    self.assertLessEqual(imem, imem_cap)
                    del low
        finally:
            jax.clear_caches()
            gc.collect()

    def test_d_w6_ws1_p2sn8k_async_split_fq4k_parity_and_aot(self):
        import gc
        import os

        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        env_on = {
            "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
            "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
            "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
            "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        }
        env_t64 = dict(env_on, SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE="64")
        rng = np.random.default_rng(20261226)
        topk, n2, lanes, h_dim, he_dim = 8, 32, 128, 8192, 4096
        wu = jnp.asarray(
            (rng.standard_normal((he_dim, h_dim)) * 0.15).astype(np.float32),
            jnp.float8_e4m3fn,
        )
        wusc = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        pf = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        af = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        bf = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        ni = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)

        real_pc = pl.pallas_call
        seen_names: list[str] = []

        def _nan_interp(*args, **kwargs):
            seen_names.append(str(kwargs.get("name", "")))
            kwargs["interpret"] = pltpu.InterpretParams(
                detect_races=True, uninitialized_memory="nan"
            )
            return real_pc(*args, **kwargs)

        try:
            with (
                mock.patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
                mock.patch.object(pl, "pallas_call", _nan_interp),
            ):
                # Cover 3-step (num_rows=384) f32 + sbf16, sfp8 (256), and non-zero row/out offsets.
                cs = 384
                out_fp8 = jnp.asarray(
                    (rng.standard_normal((cs * topk, n2, lanes)) * 0.25).astype(
                        np.float32
                    ),
                    jnp.float8_e4m3fn,
                )
                inv_p = jnp.asarray(
                    (
                        np.broadcast_to(
                            np.arange(topk, dtype=np.int32)[None, :], (cs, topk)
                        )
                        + np.arange(cs, dtype=np.int32)[:, None] * topk
                    ).astype(np.int32)
                )
                tw = jnp.asarray(
                    rng.uniform(0.05, 0.2, (cs, topk)).astype(np.float32),
                    jnp.bfloat16,
                )
                smid_f32 = jnp.asarray(
                    rng.standard_normal((cs, h_dim)).astype(np.float32)
                )
                smid_bf16 = smid_f32.astype(jnp.bfloat16)

                cases = (
                    (False, False, 0, 384, 0, 384, smid_f32),
                    (True, False, 0, 384, 0, 384, smid_bf16),
                    (False, True, 0, 256, 0, 256, smid_f32),
                    (False, False, 128, 256, 128, 384, smid_f32),
                )
                for sbf16, sfp8, rs, nr, ors, otr, smid_in in cases:
                    with mock.patch.dict(os.environ, env_on):
                        seen_names.clear()
                        out_w6 = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            out_fp8,
                            inv_p,
                            tw,
                            smid_in,
                            wu,
                            wusc,
                            pf,
                            af,
                            bf,
                            ni,
                            tok_tile=128,
                            zero_spill=False,
                            fp8_unpool=True,
                            emit_static_fp8_attn_in=sfp8,
                            row_start=rs,
                            num_rows=nr,
                            out_row_start=ors,
                            out_total_rows=otr,
                            scrub_mxu_nan=False,
                            stream_bf16=sbf16,
                        )
                        self.assertEqual(len(seen_names), 1)
                        self.assertIn(
                            "pallas_d_combine_unpool_4slab_t128", seen_names[0]
                        )
                    with mock.patch.dict(os.environ, env_t64):
                        out_ref = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            out_fp8,
                            inv_p,
                            tw,
                            smid_in,
                            wu,
                            wusc,
                            pf,
                            af,
                            bf,
                            ni,
                            tok_tile=64,
                            zero_spill=False,
                            fp8_unpool=True,
                            emit_static_fp8_attn_in=sfp8,
                            row_start=rs,
                            num_rows=nr,
                            out_row_start=ors,
                            out_total_rows=otr,
                            scrub_mxu_nan=False,
                            stream_bf16=sbf16,
                        )
                    for got_x, ref_x in zip(out_w6, out_ref):
                        _assert_bits_equal(
                            self,
                            got_x[ors : ors + nr],
                            ref_x[ors : ors + nr],
                        )

            sd = jax.ShapeDtypeStruct
            with (
                mock.patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
                mock.patch.dict(os.environ, env_on),
            ):
                topo = topologies.get_topology_desc(
                    platform="tpu", topology_name="tpu7x=2x2x2"
                )
                sh0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
                for sbf16, sfp8, nr, imem_cap in (
                    (False, False, 1024, 1_900_000),
                    (True, False, 2048, 1_900_000),
                    (False, True, 1024, 1_900_000),
                    (False, False, 3072, 1_900_000),
                    (False, False, 4096, 1_900_000),
                ):
                    sm_dt = jnp.bfloat16 if sbf16 else jnp.float32
                    low = (
                        jax.jit(
                            lambda ob, ip, w, sm, wu_, ws_, pf_, af_, bf_, ni_, _sf=sfp8, _sb=sbf16: (
                                kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                    ob,
                                    ip,
                                    w,
                                    sm,
                                    wu_,
                                    ws_,
                                    pf_,
                                    af_,
                                    bf_,
                                    ni_,
                                    tok_tile=128,
                                    zero_spill=False,
                                    fp8_unpool=True,
                                    emit_static_fp8_attn_in=_sf,
                                    scrub_mxu_nan=False,
                                    stream_bf16=_sb,
                                )
                            )
                        )
                        .trace(
                            sd((nr * 8, 32, 128), jnp.float8_e4m3fn, sharding=sh0),
                            sd((nr, 8), jnp.int32, sharding=sh0),
                            sd((nr, 8), jnp.bfloat16, sharding=sh0),
                            sd((nr, 8192), sm_dt, sharding=sh0),
                            sd((4096, 8192), jnp.float8_e4m3fn, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                        )
                        .lower(lowering_platforms=("tpu",))
                    )
                    imem = int(
                        getattr(
                            low.compile().memory_analysis(),
                            "generated_code_size_in_bytes",
                            -1,
                        )
                    )
                    self.assertGreater(imem, 0)
                    self.assertLessEqual(imem, imem_cap)
                    del low
        finally:
            jax.clear_caches()
            gc.collect()

    def test_d_w6_nr128_u32_relayout_and_p34_parity_and_aot(self):
        """Verify nr=128 fast routing, u32 Phase-1 relayout, bf16-amax quant, and P3/P4 tiling."""
        import gc
        import os

        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental import topologies
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.muse_prefill_kernels.moe_bridge_kernels import kernel_d
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        env_on = {
            "SGLANG_TPU_MUSE_KERNEL_D_T64_C16": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_T128_FAST": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_OPT": "3",
            "SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE": "128",
            "SGLANG_TPU_MUSE_KERNEL_D_FP8_UNPOOL": "4096",
            "SGLANG_TPU_MUSE_KERNEL_D_SALU_OVERLAP": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_MXU_COMBINE": "1",
            "SGLANG_TPU_MUSE_KERNEL_D_PREPACK_VECS": "1",
            "SGLANG_TPU_MUSE_KERNEL_PREFILL_STATIC_FP8_RS": "6.0",
        }
        env_t64 = dict(env_on, SGLANG_TPU_MUSE_KERNEL_D_TOK_TILE="64")
        rng = np.random.default_rng(20261227)
        topk, n2, lanes, h_dim, he_dim, n_layers = 8, 32, 128, 8192, 4096, 4
        wu_3d = jnp.asarray(
            (rng.standard_normal((n_layers, he_dim, h_dim)) * 0.15).astype(
                np.float32
            ),
            jnp.float8_e4m3fn,
        )
        wusc = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        pf = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        af = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        bf = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        ni = jnp.asarray(rng.uniform(0.5, 1.5, (h_dim,)), jnp.float32)
        layer_idx = jnp.int32(2)

        real_pc = pl.pallas_call
        seen_names: list[str] = []

        def _nan_interp(*args, **kwargs):
            seen_names.append(str(kwargs.get("name", "")))
            kwargs["interpret"] = pltpu.InterpretParams(
                detect_races=True, uninitialized_memory="nan"
            )
            return real_pc(*args, **kwargs)

        try:
            with (
                mock.patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
                mock.patch.object(pl, "pallas_call", _nan_interp),
            ):
                # 1. nr=128 with scrub_mxu_nan=True, masked NaN tokens, and an all-zero token row.
                nr_128 = 128
                ob_128_np = (
                    rng.standard_normal((nr_128 * topk, n2, lanes)) * 0.25
                ).astype(np.float32)
                ob_128_np[0:topk] = 0.0  # all-zero row exercises zero amax quant path
                ob_128_f8 = jnp.asarray(ob_128_np, jnp.float8_e4m3fn)
                # Inject NaNs on row 1's expert slots masked to zero weight.
                nan_fp8 = jnp.broadcast_to(
                    jnp.asarray(np.float32("nan"), jnp.float8_e4m3fn),
                    (topk, n2, lanes),
                )
                ob_128_f8 = ob_128_f8.at[topk : 2 * topk].set(nan_fp8)
                inv_128 = jnp.asarray(
                    np.broadcast_to(
                        np.arange(topk, dtype=np.int32)[None, :], (nr_128, topk)
                    )
                    + np.arange(nr_128, dtype=np.int32)[:, None] * topk
                )
                tw_128 = jnp.asarray(
                    rng.uniform(0.05, 0.2, (nr_128, topk)).astype(np.float32),
                    jnp.bfloat16,
                ).at[1].set(jnp.bfloat16(0.0))
                smid_128_f32 = jnp.asarray(
                    rng.standard_normal((nr_128, h_dim)).astype(np.float32)
                )
                smid_128_bf16 = smid_128_f32.astype(jnp.bfloat16)

                for sbf16, sfp8, smid_in in (
                    (True, True, smid_128_bf16),
                    (False, False, smid_128_f32),
                ):
                    with mock.patch.dict(os.environ, env_on):
                        seen_names.clear()
                        out_got = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            ob_128_f8,
                            inv_128,
                            tw_128,
                            smid_in,
                            wu_3d,
                            wusc,
                            pf,
                            af,
                            bf,
                            ni,
                            tok_tile=128,
                            zero_spill=False,
                            fp8_unpool=True,
                            emit_static_fp8_attn_in=sfp8,
                            scrub_mxu_nan=True,
                            stream_bf16=sbf16,
                            wunpool_layer_idx=layer_idx,
                        )
                        self.assertEqual(len(seen_names), 1)
                        self.assertIn(
                            "pallas_d_combine_unpool_4slab_t128", seen_names[0]
                        )
                    with mock.patch.dict(os.environ, env_t64):
                        out_ref = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            ob_128_f8,
                            inv_128,
                            tw_128,
                            smid_in,
                            wu_3d,
                            wusc,
                            pf,
                            af,
                            bf,
                            ni,
                            tok_tile=64,
                            zero_spill=False,
                            fp8_unpool=True,
                            emit_static_fp8_attn_in=sfp8,
                            scrub_mxu_nan=True,
                            stream_bf16=sbf16,
                            wunpool_layer_idx=layer_idx,
                        )
                    for got_x, ref_x in zip(out_got, out_ref):
                        self.assertTrue(
                            bool(jnp.all(jnp.isfinite(got_x.astype(jnp.float32))))
                        )
                        _assert_bits_equal(self, got_x, ref_x)

                # 2. 3-step (cs=384) 3D wunpool_layer_idx + in-place stream_out/next_in_out alias.
                cs = 384
                ob_384 = jnp.asarray(
                    (rng.standard_normal((cs * topk, n2, lanes)) * 0.25).astype(
                        np.float32
                    ),
                    jnp.float8_e4m3fn,
                )
                inv_384 = jnp.asarray(
                    np.broadcast_to(
                        np.arange(topk, dtype=np.int32)[None, :], (cs, topk)
                    )
                    + np.arange(cs, dtype=np.int32)[:, None] * topk
                )
                tw_384 = jnp.asarray(
                    rng.uniform(0.05, 0.2, (cs, topk)).astype(np.float32),
                    jnp.bfloat16,
                )
                smid_384_f32 = jnp.asarray(
                    rng.standard_normal((cs, h_dim)).astype(np.float32)
                )
                smid_384_bf16 = smid_384_f32.astype(jnp.bfloat16)

                for sbf16, sfp8, smid_in in (
                    (True, True, smid_384_bf16),
                    (False, True, smid_384_f32),
                ):
                    with mock.patch.dict(os.environ, env_on):
                        seen_names.clear()
                        out_full = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            ob_384,
                            inv_384,
                            tw_384,
                            smid_in,
                            wu_3d,
                            wusc,
                            pf,
                            af,
                            bf,
                            ni,
                            tok_tile=128,
                            zero_spill=False,
                            fp8_unpool=True,
                            emit_static_fp8_attn_in=sfp8,
                            scrub_mxu_nan=False,
                            stream_bf16=sbf16,
                            wunpool_layer_idx=layer_idx,
                        )
                        self.assertEqual(len(seen_names), 1)
                        self.assertIn(
                            "pallas_d_combine_unpool_4slab_t128", seen_names[0]
                        )
                        ns_init = jnp.zeros_like(out_full[0])
                        ni_init = jnp.zeros_like(out_full[1])
                        seen_names.clear()
                        out_alias = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            ob_384,
                            inv_384,
                            tw_384,
                            smid_in,
                            wu_3d,
                            wusc,
                            pf,
                            af,
                            bf,
                            ni,
                            tok_tile=128,
                            zero_spill=False,
                            fp8_unpool=True,
                            emit_static_fp8_attn_in=sfp8,
                            row_start=128,
                            num_rows=256,
                            stream_out=ns_init,
                            out_row_start=128,
                            out_total_rows=384,
                            next_in_out=ni_init,
                            scrub_mxu_nan=False,
                            stream_bf16=sbf16,
                            wunpool_layer_idx=layer_idx,
                        )
                        self.assertEqual(len(seen_names), 1)
                        self.assertIn(
                            "pallas_d_combine_unpool_4slab_t128", seen_names[0]
                        )
                        _assert_bits_equal(
                            self, out_alias[0][128:], out_full[0][128:]
                        )
                        _assert_bits_equal(
                            self, out_alias[1][128:], out_full[1][128:]
                        )

                    with mock.patch.dict(os.environ, env_t64):
                        out_ref = kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                            ob_384,
                            inv_384,
                            tw_384,
                            smid_in,
                            wu_3d,
                            wusc,
                            pf,
                            af,
                            bf,
                            ni,
                            tok_tile=64,
                            zero_spill=False,
                            fp8_unpool=True,
                            emit_static_fp8_attn_in=sfp8,
                            scrub_mxu_nan=False,
                            stream_bf16=sbf16,
                            wunpool_layer_idx=layer_idx,
                        )
                    for got_x, ref_x in zip(out_full, out_ref):
                        _assert_bits_equal(self, got_x, ref_x)

            sd = jax.ShapeDtypeStruct
            with (
                mock.patch(
                    "sglang_tpu.pallas_export.get_torch_tpu_device_kind",
                    return_value="TPU v7",
                ),
                tpu_info_for_cpu_export(),
                jax.default_device(jax.devices("cpu")[0]),
                mock.patch.dict(os.environ, env_on),
            ):
                topo = topologies.get_topology_desc(
                    platform="tpu", topology_name="tpu7x=2x2x2"
                )
                sh0 = jax.sharding.SingleDeviceSharding(topo.devices[0])
                for sbf16, sfp8, nr, imem_cap in (
                    (False, False, 128, 1_900_000),
                    (True, True, 128, 1_900_000),
                    (True, True, 2048, 1_900_000),
                    (False, False, 3072, 1_900_000),
                ):
                    sm_dt = jnp.bfloat16 if sbf16 else jnp.float32
                    low = (
                        jax.jit(
                            lambda ob, ip, w, sm, wu_, ws_, pf_, af_, bf_, ni_, li_, _sf=sfp8, _sb=sbf16, _nr=nr: (
                                kernel_d.pallas_combine_unpool_residual_nextnorm_4slab(
                                    ob,
                                    ip,
                                    w,
                                    sm,
                                    wu_,
                                    ws_,
                                    pf_,
                                    af_,
                                    bf_,
                                    ni_,
                                    tok_tile=128,
                                    zero_spill=False,
                                    fp8_unpool=True,
                                    emit_static_fp8_attn_in=_sf,
                                    scrub_mxu_nan=(_nr < 256),
                                    stream_bf16=_sb,
                                    wunpool_layer_idx=li_,
                                )
                            )
                        )
                        .trace(
                            sd((nr * 8, 32, 128), jnp.float8_e4m3fn, sharding=sh0),
                            sd((nr, 8), jnp.int32, sharding=sh0),
                            sd((nr, 8), jnp.bfloat16, sharding=sh0),
                            sd((nr, 8192), sm_dt, sharding=sh0),
                            sd((4, 4096, 8192), jnp.float8_e4m3fn, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((8192,), jnp.float32, sharding=sh0),
                            sd((), jnp.int32, sharding=sh0),
                        )
                        .lower(lowering_platforms=("tpu",))
                    )
                    imem = int(
                        getattr(
                            low.compile().memory_analysis(),
                            "generated_code_size_in_bytes",
                            -1,
                        )
                    )
                    self.assertGreater(imem, 0)
                    self.assertLessEqual(imem, imem_cap)
                    del low
        finally:
            jax.clear_caches()
            gc.collect()


if __name__ == "__main__":
    unittest.main()
