# SPDX-License-Identifier: Apache-2.0
"""test_dsv41_csa2_ops's dense-reference cases with
SGLANG_TPU_DSV41_CSA2_PADDING_DMA on: padding rows, zeroed by DMA instead of query tiles, must stay zero
(the reference checks them) and request rows must give the same attention for
SWA-only (ratio 0) and main-KV layers, prefill and decode tilings, and the step
that publishes new KV (owners).

The flag is read when a kernel is traced, so this file needs its own process
(as CI runs it): in a process that already traced the ops with the flag off,
the cached kernels would be reused.

Usage:
    python test/registered/tpu/unit/test_dsv41_csa2_ops_padding_dma.py
"""

import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from test_dsv41_csa2_ops import (  # noqa: E402,F401
    test_attention_matches_dense_reference,
    test_compiled_step_updates_caller_pools,
    tpu_ops,
)

from sglang.test.ci.ci_register import register_tpu_ci  # noqa: E402

# Nightly only: ~239 s in the single-chip phase, too slow for the 45-minute
# TPU PR gate (execution budget) on this branch.
register_tpu_ci(
    est_time=300,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)


@pytest.fixture(scope="module", autouse=True)
def flag_on():
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.kernels.csa2 import csa2

    with tpu_envs.SGLANG_TPU_DSV41_CSA2_PADDING_DMA.override(True):
        assert csa2._padding_dma()
        yield


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
