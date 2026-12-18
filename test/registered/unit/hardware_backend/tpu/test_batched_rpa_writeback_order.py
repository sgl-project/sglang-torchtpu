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

        self.assertFalse(wrapper._f32_softmax())
        with envs.SGLANG_TPU_RPA_F32_SOFTMAX.override(True):
            self.assertTrue(wrapper._f32_softmax())
            with envs.SGLANG_TPU_RPA_ONES_V.override(True):
                with self.assertRaisesRegex(ValueError, "SGLANG_TPU_RPA_ONES_V unset"):
                    wrapper._f32_softmax()


if __name__ == "__main__":
    unittest.main()
