"""prefill/sptp's batched RPA schedule covers the cached context (host-only; needs jax)."""

import unittest
from unittest.mock import patch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)

_T, _PAGE = 4096, 256


class TestSptpRpaSchedule(CustomTestCase):
    def setUp(self):
        super().setUp()
        from sglang.test.test_utils import enter_scope
        from sglang_tpu import pallas_export

        # tpu7x metadata on any host
        enter_scope(
            self,
            patch.object(
                pallas_export, "get_pallas_tpu_device_kind", return_value="TPU7x"
            ),
        )

    def _steps(self, context: int, distribution: list[int]) -> int:
        import jax.numpy as jnp
        import numpy as np

        from sglang_tpu.attention.pallas.batched_rpa import schedule
        from sglang_tpu.megakernels.muse_megakernel.prefill.sptp import rpa
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        with tpu_info_for_cpu_export():
            cfgs = rpa.rpa_configs(
                num_q_heads=16,
                num_kv_heads=2,
                head_dim=64,
                total_q_tokens=_T,
                num_seqs=1,
                num_page_indices=(context + _T) // _PAGE,
                dtype_q=jnp.dtype(jnp.bfloat16),
                dtype_kv=jnp.dtype(jnp.float8_e4m3fn),
                page_size=_PAGE,
                sm_scale=0.125,
                sliding_window=None,
                vmem_limit_bytes=64 * 2**20,
            )
            sched = schedule.generate_rpa_metadata(
                jnp.array([0, _T], jnp.int32),
                jnp.array([context + _T], jnp.int32),
                rpa.extend_distribution(jnp.array(distribution, jnp.int32)),
                cfgs=cfgs,
                interpret=True,
            )
        return int(np.asarray(sched.actual_steps)[0])

    def test_extend_steps_visit_every_cached_key_block(self):
        from sglang_tpu.megakernels.muse_megakernel.prefill.sptp import rpa

        bq, bkv = rpa._GLOBAL_BLOCKS
        n_q = _T // bq
        for context in (0, 131072):
            # each q block visits the cached key blocks and the causal new ones
            want = sum((context + (i + 1) * bq + bkv - 1) // bkv for i in range(n_q))
            # the submission's [0, 0, n] and batched RPA's [n, n, n] extend encodings
            for distribution in ([0, 0, 1], [1, 1, 1]):
                with self.subTest(context=context, distribution=distribution):
                    self.assertEqual(self._steps(context, distribution), want)


if __name__ == "__main__":
    unittest.main()
