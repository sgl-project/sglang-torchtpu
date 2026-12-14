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


