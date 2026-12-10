# SPDX-License-Identifier: Apache-2.0
"""Qwen-Image 2.1 VAE DupUp3D shortcut on TPU workers (sglang_tpu.multimodal_gen.qwen_image21_vae).

The TPU path only copies values, so it is checked bit for bit against
DupUp3D.forward: on the CPU with the device gate pointed at "cpu", and on a
TPU core at 2528x1696's latent size, where the stock path's 8-D layout
conversion is slow.
"""

import importlib.util
import unittest
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.models.vaes import autoencoder_kl_qwenimage21 as vae
from sglang.multimodal_gen.runtime.models.vaes.resample import DupUp3D
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.multimodal_gen import qwen_image21_vae

register_tpu_ci(est_time=30, suite="stage-a-test-tpu-unit", chips=1)

# The decoder's four up blocks (decoder_base_dim 144, dim_mult [1, 2, 4, 8, 8],
# temporal upsample on the first three) with channels scaled by 1/16:
# (in, out, factor_t); the last one (repeats 2 < factor_s**2) keeps DupUp3D.
_UP_BLOCKS = [
    ("block0_1152_to_1152", 72, 72, 2),
    ("block1_1152_to_1152", 72, 72, 2),
    ("block2_1152_to_576", 72, 36, 2),
    ("block3_576_to_288", 36, 18, 1),
]


def _pair(in_dim, out_dim, factor_t):
    args = dict(in_channels=in_dim, out_channels=out_dim, factor_t=factor_t, factor_s=2)
    return DupUp3D(**args), qwen_image21_vae.TpuDupUp3D(**args)


class TestTpuDupUp3D(CustomTestCase):
    def test_equals_dup_up3d(self):
        for name, in_dim, out_dim, factor_t in _UP_BLOCKS:
            # 2528x1696's latent (106 x 158) and an odd size
            for h, w in ((106, 158), (5, 7)):
                for first in (True, False):
                    with self.subTest(block=name, h=h, w=w, first=first):
                        stock, tpu = _pair(in_dim, out_dim, factor_t)
                        x = torch.randn(
                            1,
                            in_dim,
                            1,
                            h,
                            w,
                            generator=torch.Generator().manual_seed(h),
                        ).bfloat16()
                        with patch.object(qwen_image21_vae, "_DEVICE", "cpu"):
                            got = tpu(x, first_chunk=first)
                        want = stock(x, first_chunk=first)
                        self.assertEqual(got.shape, want.shape)
                        self.assertTrue(torch.equal(got, want))

    def test_takes_the_slice_path_only_where_the_channel_map_allows(self):
        # Blocks 0-2: the channel read does not depend on the spatial offset.
        # Block 3 (repeats 2) and video latents (more than one frame) keep DupUp3D.
        expected = {
            "block0_1152_to_1152": 1,
            "block1_1152_to_1152": 1,
            "block2_1152_to_576": 2,
            "block3_576_to_288": None,
        }
        for name, i, o, ft in _UP_BLOCKS:
            _, tpu = _pair(i, o, ft)
            self.assertEqual(tpu._channel_stride(), expected[name], name)
        _, tpu = _pair(72, 72, 2)
        x = torch.randn(1, 72, 2, 3, 5).bfloat16()
        with (
            patch.object(qwen_image21_vae, "_DEVICE", "cpu"),
            patch.object(DupUp3D, "forward", return_value="stock") as stock,
        ):
            self.assertEqual(tpu(x, first_chunk=True), "stock")
            stock.assert_called_once()

    def test_install_makes_the_vae_build_the_tpu_shortcut(self):
        with patch.object(vae, "DupUp3D", DupUp3D):
            qwen_image21_vae.install()
            qwen_image21_vae.install()  # idempotent
            self.assertIs(vae.DupUp3D, qwen_image21_vae.TpuDupUp3D)
            block = vae.QwenImage21ResidualUpBlock(
                in_dim=8,
                out_dim=4,
                num_res_blocks=0,
                temperal_upsample=True,
                up_flag=True,
            )
            self.assertIsInstance(block.avg_shortcut, qwen_image21_vae.TpuDupUp3D)


def _tpu7x():
    if importlib.util.find_spec("torch_tpu") is None:
        return False
    import torch_tpu  # noqa: F401

    try:
        return "7" in torch.tpu.get_device_properties().name
    except RuntimeError:
        return False


class TestTpuDupUp3DOnDevice(CustomTestCase):
    def test_equals_dup_up3d_at_2528x1696(self):
        if not _tpu7x():
            self.skipTest("requires a tpu7x core")
        # The first up block at 2528x1696: [1, 1152, 1, 106, 158] bf16.
        stock, tpu = _pair(1152, 1152, 2)
        x = torch.randn(
            1, 1152, 1, 106, 158, generator=torch.Generator().manual_seed(0)
        )
        x = x.bfloat16().to("tpu")
        got = tpu(x, first_chunk=True).cpu()
        want = stock(x, first_chunk=True).cpu()
        self.assertTrue(torch.equal(got, want))


if __name__ == "__main__":
    unittest.main()
