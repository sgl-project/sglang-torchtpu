# SPDX-License-Identifier: Apache-2.0
"""The MiniMax-H3 VAE's fused kernels compiled and run on a TPU: the torch ops
of minimax_h3/kernels/vae_fused.py (ops()) at one decoder unit (1,797 tokens
in 1,800 rows, 32 heads of 64, FFN 8,192) against their PyTorch references on
the host, with the checks of the interpret-mode tests
(test_diffusion_tpu_minimax_h3_vae_kernels). Batches 1 and 2: qkv calls of one
unit skip the DMA bounds checks, of more keep them."""

import importlib.util
import os
import sys
import unittest

# TorchTPU processes run JAX on the host CPU: it exports the kernels, torch_tpu
# runs them.
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci

register_tpu_ci(
    est_time=240,
    suite="nightly-tpu-4-v7",
    nightly=True,
    chips=1,
    labels=["singlehost", "diffusion"],
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir, os.pardir)
)
# sglang_tpu from the checkout where it is not installed.
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

import test_diffusion_tpu_minimax_h3_vae_kernels as kernels  # noqa: E402

from sglang_tpu.multimodal_gen.minimax_h3.kernels import vae_fused as vf  # noqa: E402

TOKENS, ROWS, HEADS, FFN = 1797, 1800, 32, 8192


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


def _on_tpu(op):
    """``op`` on host tensors: run on the TPU, the results back on the host."""

    def run(*args):
        args = [a.to("tpu") if isinstance(a, torch.Tensor) else a for a in args]
        out = op(*args)
        if isinstance(out, (tuple, list)):
            return tuple(t.cpu() for t in out)
        return out.cpu()

    return run


class TestFusedOpsOnTpu(CustomTestCase):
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
        # Do not turn initialization/lowering failures into a successful skip.
        torch.zeros(1, device="tpu").cpu()
        cls.ops = tuple(_on_tpu(op) for op in vf.ops())

    @torch.no_grad()
    def test_ops_match_the_references_at_one_unit(self):
        for batch in (1, 2):
            with self.subTest(batch=batch):
                o = kernels._block_operands(TOKENS, ROWS, batch, HEADS, FFN, seed=63)
                kernels._check_block(self, self.ops, o, TOKENS)


if __name__ == "__main__":
    unittest.main()
