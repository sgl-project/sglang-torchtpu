# SPDX-License-Identifier: Apache-2.0
"""CPU unit test ensuring DCP > 1 P/D decode validation accepts both tpu-sync
and legacy raiden transfer backend names."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.tpu_platform import (
    _DCP_SPARSE_MLA_BACKEND,
    _validate_decode_context_parallel,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class TestDcpTpuSyncValidation(CustomTestCase):
    def _make_cfg(self, transfer_backend: str):
        return SimpleNamespace(
            dcp_size=8,
            tp_size=8,
            attn_dp_size=1,
            attn_cp_size=1,
            enable_prefill_cp=False,
            disaggregation_mode="decode",
            attention_backend=_DCP_SPARSE_MLA_BACKEND,
            disaggregation_transfer_backend=transfer_backend,
            speculative_algorithm=None,
            speculative_num_steps=None,
            enable_mixed_chunk=False,
            disable_overlap_schedule=False,
            enable_dp_attention=False,
            enable_dp_lm_head=False,
            page_size=64,
            kv_cache_dtype="fp8_e4m3",
            chunked_prefill_size=4096,
            max_running_requests=48,
            enable_hierarchical_cache=False,
        )

    def test_accepts_tpu_sync_and_raiden_rejects_other(self):
        with (
            patch(
                "sglang_tpu.envs.envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.get",
                return_value=True,
            ),
            patch(
                "sglang_tpu.envs.envs.SGLANG_TPU_DCP_SHARDED_INDEX.get",
                return_value=True,
            ),
        ):
            for backend in ("tpu-sync", "raiden"):
                _validate_decode_context_parallel(self._make_cfg(backend))
            with self.assertRaises(ValueError):
                _validate_decode_context_parallel(self._make_cfg("mooncake"))


if __name__ == "__main__":
    unittest.main()
