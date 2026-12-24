# SPDX-License-Identifier: Apache-2.0
"""Unit tests for last-visiting-query-block KV writeback scheduling in batched_rpa."""

import contextlib
import importlib.util
import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci, register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import pallas_export

register_cpu_ci(est_time=20, suite="base-a-test-cpu")
register_tpu_ci(est_time=20, suite="stage-a-test-tpu-unit", chips=1)


@contextlib.contextmanager
def _tpu7x_cpu_context():
    import jax

    with (
        mock.patch.object(jax, "default_backend", return_value="tpu"),
        mock.patch.object(
            pallas_export, "get_pallas_tpu_device_kind", return_value="TPU7x"
        ),
        pallas_export.tpu_info_for_cpu_export(),
    ):
        yield


@unittest.skipUnless(importlib.util.find_spec("jax"), "requires JAX")
class TestBatchedRpaPrefixWritebackOrdering(CustomTestCase):
    def test_schedule_writes_back_on_last_visiting_q_block(self):
        import jax.numpy as jnp
        import numpy as np

        from sglang_tpu.attention.pallas.batched_rpa import configs, schedule

        with _tpu7x_cpu_context():
            for sliding_window, q_lens, prefix_lens in (
                (None, [768, 1024], [40, 300]),
                (2048, [4096, 4096], [510, 511]),
            ):
                with self.subTest(
                    sliding_window=sliding_window, prefix_lens=prefix_lens
                ):
                    num_seqs = 4
                    q_arr = np.zeros(num_seqs, dtype=np.int32)
                    kv_arr = np.zeros(num_seqs, dtype=np.int32)
                    q_arr[:2] = q_lens
                    kv_arr[:2] = np.asarray(prefix_lens) + np.asarray(q_lens)
                    cu_q = np.zeros(num_seqs + 1, dtype=np.int32)
                    cu_q[1:] = np.cumsum(q_arr)
                    dist = np.array([2, 2, 2], dtype=np.int32)

                    cfgs = configs.RpaConfigs(
                        model=configs.ModelConfigs(
                            num_q_heads=8,
                            num_kv_heads=1,
                            head_dim=128,
                            sliding_window=sliding_window,
                            sm_scale=128**-0.5,
                            soft_cap=None,
                            mask_value=-1e30,
                        ),
                        serve=configs.ServingConfigs(
                            num_seqs=num_seqs,
                            num_page_indices=num_seqs * 64,
                            total_q_tokens=int(q_arr.sum()),
                            dtype_q=jnp.dtype(jnp.bfloat16),
                            dtype_kv=jnp.dtype(jnp.bfloat16),
                            dtype_out=jnp.dtype(jnp.bfloat16),
                            page_size=128,
                            scale_q=None,
                            scale_k=None,
                            scale_v=None,
                            kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
                        ),
                        block=configs.BlockSizes(
                            bq_sz=512, bq_c_sz=512, bkv_sz=512, batch_size=1, n_buffer=3
                        ),
                        mode=configs.RpaCase.MIXED,
                        vmem_limit_bytes=64 * 1024 * 1024,
                    )
                    sched = schedule.generate_rpa_metadata(
                        jnp.asarray(cu_q),
                        jnp.asarray(kv_arr),
                        jnp.asarray(dist),
                        cfgs=cfgs,
                        interpret=True,
                    )
                    actual_steps = int(np.asarray(sched.actual_steps)[0])
                    s_idx = np.asarray(sched.s_idx.data).reshape(-1, 1)[
                        :actual_steps, 0
                    ]
                    q_idx = np.asarray(sched.q_idx.data).reshape(-1, 1)[
                        :actual_steps, 0
                    ]
                    k_idx = np.asarray(sched.k_idx.data).reshape(-1, 1)[
                        :actual_steps, 0
                    ]
                    do_wb = np.asarray(sched.do_writeback.data).reshape(-1, 1)[
                        :actual_steps, 0
                    ]

                    visits: dict[tuple[int, int], list[tuple[int, int]]] = {}
                    for step in range(actual_steps):
                        s, q, k, wb = (
                            int(s_idx[step]),
                            int(q_idx[step]),
                            int(k_idx[step]),
                            int(do_wb[step]),
                        )
                        if s >= 0:
                            visits.setdefault((s, k), []).append((q, wb))

                    for (s, k), q_wb_pairs in visits.items():
                        has_new = (k + 1) * 512 > prefix_lens[s] and k * 512 < kv_arr[s]
                        wb_qs = [q for q, wb in q_wb_pairs if wb == 1]
                        if has_new:
                            last_visiting_q = max(q for q, _ in q_wb_pairs)
                            self.assertEqual(
                                wb_qs,
                                [last_visiting_q],
                                f"seq={s} k_idx={k} visits={q_wb_pairs}",
                            )
                        else:
                            self.assertEqual(wb_qs, [])


@unittest.skipUnless(importlib.util.find_spec("jax"), "requires JAX")
class TestBatchedRpaF32Softmax(CustomTestCase):
    def test_tiles_that_score_in_bf16_are_refused(self):
        import jax.numpy as jnp

        from sglang_tpu.attention.pallas.batched_rpa import configs

        def serve(**tile):
            return configs.ServingConfigs(
                num_seqs=1,
                num_page_indices=4,
                total_q_tokens=16,
                dtype_q=jnp.bfloat16,
                dtype_kv=jnp.bfloat16,
                dtype_out=jnp.bfloat16,
                page_size=256,
                kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
                f32_softmax=True,
                **tile,
            )

        self.assertEqual(serve().softmax_dtype, jnp.float32)
        for tile in ("ones_v", "transposed", "exp2_softmax"):
            with self.subTest(tile=tile), self.assertRaisesRegex(ValueError, "f32"):
                serve(**{tile: True})

    def test_flag_is_refused_with_a_tile_flag_for_every_geometry(self):
        """The tile flags turn themselves off per geometry; the refusal must not."""
        from sglang_tpu.attention.pallas.batched_rpa import wrapper
        from sglang_tpu.envs import envs

        with self._flags(f32=False):
            self.assertFalse(wrapper.resolve_f32_softmax())
        with self._flags(f32=True):
            self.assertTrue(wrapper.resolve_f32_softmax())
            with envs.SGLANG_TPU_RPA_ONES_V.override(True):
                with self.assertRaisesRegex(ValueError, "SGLANG_TPU_RPA_ONES_V unset"):
                    wrapper.resolve_f32_softmax()

    def test_backend_refuses_at_startup(self):
        """A tile flag or ring PCP beside the flag fails the backend's construction,
        not the first forward."""
        from sglang.srt.runtime_context import get_context
        from sglang_tpu import attention_pallas_rpa_batched as batched
        from sglang_tpu.envs import envs

        def backend(ring_op=None):
            def base_init(self, model_runner, speculative_step_id=0):
                self._pcp_ring_op = ring_op

            with (
                get_context().override_server_args(pp_size=1),
                mock.patch.object(
                    batched.BaseTpuPallasRpaAttnBackend, "__init__", base_init
                ),
            ):
                return batched.TpuPallasRpaBatchedAttnBackend(object())

        with self._flags(f32=True):
            backend()
            with self.assertRaisesRegex(NotImplementedError, "batched_rpa_pcp"):
                backend(ring_op=object())
            with envs.SGLANG_TPU_RPA_TRANSPOSED.override(True):
                with self.assertRaisesRegex(ValueError, "TRANSPOSED unset"):
                    backend()
        with self._flags(f32=False):
            backend(ring_op=object())

    def test_capacity_tiles_follow_the_flag(self):
        """The schedule bound must come from the tiles the kernel compiles."""
        from sglang_tpu import pp_attention_capacity as capacity

        runner = mock.Mock()
        backend = mock.Mock(max_context_len=4096, page_size=256)
        for f32 in (False, True):
            with (
                self._flags(f32=f32),
                mock.patch.object(capacity, "_capacity_for_shape") as shape,
            ):
                capacity.capacity_for_batch(
                    runner, backend, mode="mixed", num_seqs=1, total_q_tokens=16
                )
            self.assertIs(shape.call_args.args[-1], f32)

    @staticmethod
    @contextlib.contextmanager
    def _flags(*, f32):
        """The flag as given and the tile flags off, whatever the environment holds."""
        from sglang_tpu.envs import envs

        with (
            envs.SGLANG_TPU_RPA_F32_SOFTMAX.override(f32),
            envs.SGLANG_TPU_RPA_EXP2_SOFTMAX.override(False),
            envs.SGLANG_TPU_RPA_ONES_V.override(False),
            envs.SGLANG_TPU_RPA_TRANSPOSED.override(False),
        ):
            yield

    def _tile_errors(self, f32_softmax, *, kv_blocks, dtype_kv="bfloat16", scale=None):
        """Max abs (output, lse) error of 64 rows over kv_blocks 256-key tiles, against
        float64; lse = m + log(l) from the carries, as store_lse reads them."""
        import jax.numpy as jnp
        import numpy as np

        from sglang_tpu.attention.pallas.batched_rpa import configs, flash_attention

        rows, keys, head_dim = 64, 256, 64
        rng = np.random.default_rng(1)
        with _tpu7x_cpu_context():
            cfgs = configs.RpaConfigs(
                model=configs.ModelConfigs(
                    num_q_heads=1,
                    num_kv_heads=1,
                    head_dim=head_dim,
                    sm_scale=head_dim**-0.5,
                    mask_value=-1e30,
                ),
                serve=configs.ServingConfigs(
                    num_seqs=1,
                    num_page_indices=kv_blocks,
                    total_q_tokens=rows,
                    dtype_q=jnp.dtype(jnp.bfloat16),
                    dtype_kv=jnp.dtype(dtype_kv),
                    dtype_out=jnp.dtype(jnp.bfloat16),
                    page_size=keys,
                    kv_layout=configs.KVLayout.SEQ_ALONG_LANE,
                    scale_k=scale,
                    scale_v=scale,
                    f32_softmax=f32_softmax,
                ),
                block=configs.BlockSizes(
                    bq_sz=rows, bq_c_sz=rows, bkv_sz=keys, batch_size=1, n_buffer=3
                ),
                mode=configs.RpaCase.MIXED,
                vmem_limit_bytes=1 << 26,
            )
            carry = cfgs.serve.softmax_dtype
            unscale = scale or 1.0
            kv_shape = (kv_blocks, 1, 1, head_dim, keys)
            q = jnp.asarray(
                2 * rng.standard_normal((1, 1, rows, head_dim)), jnp.bfloat16
            )
            k = jnp.asarray(
                rng.standard_normal(kv_shape) / unscale, cfgs.serve.dtype_kv
            )
            v = jnp.asarray(
                rng.standard_normal(kv_shape) / unscale, cfgs.serve.dtype_kv
            )
            m = jnp.full((1, rows, 128), -jnp.inf, carry)
            l = jnp.zeros((1, rows, 128), carry)
            acc = jnp.zeros((1, rows, head_dim), carry)
            is_last_k = np.zeros((kv_blocks, 1), np.int32)
            for step in range(kv_blocks):
                p, alpha, m, l_lanes, m_lanes, l = (
                    flash_attention.flash_attention_qk_softmax(
                        step,
                        q,
                        k[step],
                        m,
                        l,
                        is_last_k,
                        processed_q_len=[jnp.int32(0)],
                        processed_kv_len=[jnp.int32(0)],
                        cfgs=cfgs,
                        bq_start=0,
                        apply_mask=False,
                    )
                )
                acc_lanes, acc = flash_attention.flash_attention_pv(
                    p, v[step], alpha, acc, step, is_last_k, cfgs
                )

        def f64(x):
            return np.asarray(x.astype(jnp.float32), np.float64)

        row_sum = f64(l_lanes[0, 0])[:, :1]
        out = jnp.asarray(f64(acc_lanes[0, 0]) / row_sum, jnp.bfloat16)
        lse = f64(m_lanes[0, 0])[:, 0] + np.log(row_sum[:, 0])

        def dense(x):
            # [kv_blocks, head_dim, keys] to [head_dim, all keys].
            x = f64(x)[:, 0, 0] * unscale
            return x.transpose(1, 0, 2).reshape(head_dim, -1)

        scores = f64(q)[0, 0] @ dense(k) * head_dim**-0.5
        top = scores.max(axis=-1, keepdims=True)
        weights = np.exp(scores - top)
        total = weights.sum(axis=-1, keepdims=True)
        ref_out = (weights / total) @ dense(v).T
        ref_lse = (top + np.log(total))[:, 0]
        return (
            float(np.abs(f64(out) - ref_out).max()),
            float(np.abs(lse - ref_lse).max()),
        )

    def test_f32_tiles_track_a_float64_reference(self):
        """With the flag the carries hold f32: lse is exact to f32 rounding and the
        output error at least halves. Default tiles are 0.01 to 0.025 off on lse."""
        cases = {
            "lse": dict(kv_blocks=2),
            "long_prefix": dict(kv_blocks=64),
            "fp8_kv": dict(kv_blocks=4, dtype_kv="float8_e4m3fn", scale=0.5),
        }
        for name, case in cases.items():
            with self.subTest(name):
                default_out, _ = self._tile_errors(False, **case)
                out, lse = self._tile_errors(True, **case)
                self.assertLess(lse, 1e-4)
                self.assertLess(out, default_out / 2)


if __name__ == "__main__":
    unittest.main()
