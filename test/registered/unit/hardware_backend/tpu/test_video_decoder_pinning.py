"""Where decoded video frames are pinned: the front-end process decodes them."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

import sglang.srt.platforms as platforms
from sglang.srt.platforms.cpu import CpuSRTPlatform
from sglang.srt.platforms.cuda import CudaSRTPlatform
from sglang.srt.utils import video_decoder
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _pins_on(platform) -> bool:
    """Whether get_frames_as_tensor pins (decord path) with ``platform`` active."""
    wrapper = object.__new__(video_decoder.VideoDecoderWrapper)
    wrapper._num_decode_threads = 1
    frames = np.zeros((2, 4, 4, 3), dtype=np.uint8)
    wrapper._decoder = SimpleNamespace(
        get_batch=lambda indices: SimpleNamespace(asnumpy=lambda: frames)
    )
    pinned = []

    def pin_memory(tensor):
        pinned.append(tensor)
        return tensor

    with (
        patch.object(video_decoder, "_BACKEND", "decord"),
        patch.object(video_decoder, "_is_cpu_engine", return_value=False),
        patch.object(platforms, "current_platform", platform),
        patch.object(torch.Tensor, "pin_memory", pin_memory),
    ):
        output = wrapper.get_frames_as_tensor([0, 1])
    assert tuple(output.shape) == (2, 4, 4, 3)
    return bool(pinned)


class TestVideoFramePinning(CustomTestCase):
    def test_tpu_platforms_do_not_pin(self):
        """A TPU front end must not pin: that opens the TPU device the scheduler
        already holds, and the video request fails with HTTP 500. The serving
        platform reports the TPU enum, not the out-of-tree one."""
        from sglang_tpu.platform import TpuOOTPlatform
        from sglang_tpu.tpu_platform import TpuSRTPlatform

        for platform_cls in (TpuSRTPlatform, TpuOOTPlatform):
            with self.subTest(platform=platform_cls.__name__):
                self.assertFalse(_pins_on(platform_cls()))

    def test_gpu_platforms_still_pin(self):
        self.assertTrue(_pins_on(CudaSRTPlatform()))
        self.assertFalse(_pins_on(CpuSRTPlatform()))


if __name__ == "__main__":
    unittest.main()
