# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-H3 video VAE's batched decoder calls (sglang_tpu
minimax_h3/vae_opt.py unit_calls) on a TPU, where torch_tpu defers a call and
raises its errors later: a call of several units that runs out of device memory
is redone unit by unit, and the reads after it work."""

import importlib.util
import os
import sys
import unittest
from unittest.mock import patch

# TorchTPU processes run JAX on the host CPU: torch_tpu owns the TPU.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci

register_tpu_ci(
    est_time=60,
    suite="nightly-tpu-4-v7",
    nightly=True,
    chips=1,
    labels=["singlehost", "diffusion"],
)

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir, os.pardir)
)
# sglang_tpu from the checkout where it is not installed.
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

from sglang_tpu.multimodal_gen.minimax_h3 import vae_opt as vo  # noqa: E402


def _has_tpu() -> bool:
    try:
        acc = torch.accelerator.current_accelerator(check_available=True)
        return (
            acc is not None
            and acc.type == "tpu"
            and torch.accelerator.device_count() > 0
        )
    except RuntimeError:
        return False


class _OversizedBatchDecoder:
    """decode(z) = 2 z. A call of several units also runs attention over a
    [B, 8192, 8192] fp32 score tensor of 1.25x the free device memory, whose
    sum times 0 joins the output: that call cannot compile."""

    def __init__(self, free_bytes: int):
        self.free_bytes = free_bytes
        self.sizes: list[int] = []

    def decode(self, z):
        self.sizes.append(int(z.shape[0]))
        out = z * 2
        if z.shape[0] > 1:
            keys = 8192
            batch = max(1, int(self.free_bytes * 1.25) // (4 * keys * keys))
            h = torch.ones(batch, keys, 64, device=z.device) * 0.01
            out = out + ((h @ h.transpose(-1, -2)).softmax(-1) @ h).sum() * 0
        return out


class TestBatchedCallsOnTpu(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        if importlib.util.find_spec("torch_tpu") is not None:
            from sglang_tpu.env_override import apply_tpu_env_overrides

            apply_tpu_env_overrides()
            import torch_tpu  # noqa: F401
        if not _has_tpu():
            if is_in_ci():
                raise RuntimeError("TPU CI requires torch_tpu and a TPU device")
            raise unittest.SkipTest("needs torch_tpu and a TPU device")
        # Do not turn initialization failures into a successful skip.
        torch.zeros(1, device="tpu").cpu()

    def setUp(self):
        vo._batch_failed.clear()

    def tearDown(self):
        vo._batch_failed.clear()

    @torch.no_grad()
    def test_call_out_of_device_memory_is_redone_unit_by_unit(self):
        device = torch.device("tpu")
        decoder = _OversizedBatchDecoder(
            int(torch.accelerator.get_memory_info(device)[0])
        )
        torch.manual_seed(5)
        latents = [torch.randn(1, 4, 2, 8, 8) for _ in range(6)]
        with (
            # Calls of the planned size, past what the memory estimate allows.
            patch.object(vo, "_fitting_units", lambda vae, latent, planned: planned),
            patch.object(vo.logger, "warning") as warning,
        ):
            calls = list(vo.unit_calls(decoder, [z.to(device) for z in latents], 3))
        self.assertEqual(decoder.sizes, [3, 1, 1, 1, 1, 1, 1])
        self.assertEqual([start for start, _ in calls], [0, 1, 2, 3, 4, 5])
        self.assertEqual(len(vo._batch_failed), 1)
        self.assertRegex(vo._batch_failed[0], "(?i)hbm|memory")
        self.assertIn("unit by unit", warning.call_args.args[0])
        # The first read after the failure: torch_tpu raises the failed call's
        # error there too unless the wait took it.
        out = torch.cat([output for _, output in calls]).cpu()
        self.assertTrue(torch.equal(out, torch.cat(latents) * 2))


if __name__ == "__main__":
    unittest.main()
