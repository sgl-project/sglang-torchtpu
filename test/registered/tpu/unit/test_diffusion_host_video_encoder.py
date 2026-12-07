"""TPU CI entry for the host MP4 encoder EncodeWhileDecoding uses for frames off
CUDA, and for which decode stages stream through it.

Host-only checks, registered here because the CPU CI image does not install the
diffusion runtime.
"""

import os

# Host-CPU tests: in the TPU image the diffusion platform and JAX would
# otherwise select the TPU.
os.environ.setdefault("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=30, suite="stage-a-test-tpu-unit", chips=1)

import unittest

from sglang.multimodal_gen.test.unit.test_minimax_h3_streamed_encode import (  # noqa: F401
    TestHostEncoderOptIn,
    TestHostStreamedEncode,
)

if __name__ == "__main__":
    unittest.main()
