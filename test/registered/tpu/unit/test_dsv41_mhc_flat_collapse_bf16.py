"""SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE_BF16 on torch_tpu: the flat mhc_combine with
BF16-rounded products returns the view combine's bits (both compiled), at served
row counts; the plain flat form does not (torch_tpu rounds the view's products to
BF16). Positive control: one flipped input bit changes the output."""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=60,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

import unittest

from sglang.test.test_utils import CustomTestCase

try:
    import torch
    import torch_tpu  # noqa: F401

    _HAS_TPU = bool(torch.accelerator.is_available())
except Exception:  # pragma: no cover - non-TPU host
    _HAS_TPU = False

HC, D = 4, 5120


def _hc_combine(x, pre):
    from sglang_tpu.models.deepseek_v41 import hooks

    return hooks.tpu_dsv41_hc_combine(None, x, pre, HC, torch.bfloat16)


@unittest.skipUnless(_HAS_TPU, "requires a TPU backend")
class TestFlatCollapseBf16(CustomTestCase):
    def _run(self, flat, bf16, x, pre):
        """One form, compiled fresh: the envs are read at trace time and are not
        dynamo guards, so reset between forms."""
        from sglang_tpu.envs import envs

        torch._dynamo.reset()
        with (
            envs.SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE.override(flat),
            envs.SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE_BF16.override(bf16),
        ):
            compiled = torch.compile(
                _hc_combine, backend="tpu", fullgraph=True, dynamic=False
            )
            return compiled(x, pre).cpu().view(torch.int16)

    def test_bitwise_vs_view(self):
        for rows in (5, 6, 20, 40, 80, 96, 144, 1024):
            with self.subTest(rows=rows):
                g = torch.Generator().manual_seed(4100 + rows)
                x = torch.randn(rows, HC * D, generator=g).to(torch.bfloat16)
                pre = 2 * torch.sigmoid(torch.randn(rows, HC, generator=g))
                xt, pt = x.to("tpu"), pre.to("tpu")
                view = self._run(False, False, xt, pt)
                bf16 = self._run(True, True, xt, pt)
                plain = self._run(True, False, xt, pt)
                self.assertTrue(torch.equal(bf16, view))
                self.assertFalse(torch.equal(plain, view))
                x2 = x.clone()
                x2.view(torch.int16)[0, 0] ^= 0x0080
                flipped = self._run(True, True, x2.to("tpu"), pt)
                self.assertFalse(torch.equal(flipped, bf16))


def _combine_norm_proj(x, pre, norm_w, proj):
    """The collapse and its consumer chain in one program: hc_combine -> RMSNorm
    (f32 statistics, bf16 out, as the model's norms) -> a bf16 projection."""
    y = _hc_combine(x, pre)
    yf = y.float()
    normed = (yf * torch.rsqrt(yf.pow(2).mean(-1, keepdim=True) + 1e-6)).to(
        torch.bfloat16
    )
    return y, (normed * norm_w) @ proj


@unittest.skipUnless(_HAS_TPU, "requires a TPU backend")
class TestFlatCollapseBf16Consumer(CustomTestCase):
    def _run(self, flat, bf16, *args):
        from sglang_tpu.envs import envs

        torch._dynamo.reset()
        with (
            envs.SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE.override(flat),
            envs.SGLANG_TPU_DSV41_MHC_FLAT_COLLAPSE_BF16.override(bf16),
        ):
            compiled = torch.compile(
                _combine_norm_proj, backend="tpu", fullgraph=True, dynamic=False
            )
            return [o.cpu().view(torch.int16) for o in compiled(*args)]

    def test_consumer_chain_bitwise_vs_view(self):
        """T4096 (extend) and T96 (decode): the BF16 flat collapse and everything
        that reads it in the same compiled program equal the view's bits; the
        plain flat form does not (negative control)."""
        for rows in (96, 4096):
            with self.subTest(rows=rows):
                g = torch.Generator().manual_seed(5100 + rows)
                x = torch.randn(rows, HC * D, generator=g).to(torch.bfloat16)
                pre = 2 * torch.sigmoid(torch.randn(rows, HC, generator=g))
                norm_w = (0.5 + torch.rand(D, generator=g)).to(torch.bfloat16)
                proj = (torch.randn(D, 256, generator=g) * 0.05).to(torch.bfloat16)
                args = [t.to("tpu") for t in (x, pre, norm_w, proj)]
                view = self._run(False, False, *args)
                bf16 = self._run(True, True, *args)
                plain = self._run(True, False, *args)
                for got, want in zip(bf16, view):
                    self.assertTrue(torch.equal(got, want))
                self.assertFalse(torch.equal(plain[0], view[0]))


if __name__ == "__main__":
    unittest.main()
