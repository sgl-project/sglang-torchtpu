"""Registered router top-k op (through the biased_topk hook) vs biased_topk_impl
on torch_tpu, for bf16 and f32 router logits, with random and tied scores; and
Muse Spark's route through the op vs its sort path."""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=30, suite="stage-a-test-tpu-unit", chips=1)

import itertools
import types
import unittest

from sglang.test.test_utils import CustomTestCase

try:
    import torch
    import torch_tpu  # noqa: F401

    _HAS_TPU = torch.accelerator.current_accelerator().type == "tpu"
except Exception:  # pragma: no cover - non-TPU host
    _HAS_TPU = False

SCALE = 2.5
# (experts, top-k) of each validated router shape.
SHAPES = ((896, 16), (288, 8), (256, 8))


@unittest.skipUnless(_HAS_TPU, "requires a TPU backend")
class TestRouterTopkTorchParity(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        from sglang_tpu.moe import router_topk_tpu as rt

        rt.register_router_topk_op()
        cls.rt = rt

    def _compare(self, logits, bias, k, apply_on_output, msg):
        from sglang.srt.layers.moe.topk import biased_topk_impl

        lt, bt = logits.to("tpu"), bias.to("tpu")
        single_sort = (
            logits.shape[0] == 1
            and logits.shape[1] <= self.rt.SINGLE_TOKEN_SORT_MAX_EXPERTS
        )
        self.assertEqual(self.rt._eligible(lt, bt, k, 0), not single_sort, msg)
        args = (lt, lt, bt, k, True, "sigmoid", 0, SCALE, None, None, apply_on_output)
        ref_w, ref_ids = (t.cpu() for t in biased_topk_impl(*args))
        got_w, got_ids = (
            t.cpu() for t in self.rt.biased_topk_around(biased_topk_impl, *args)
        )
        for t in range(logits.shape[0]):
            want = dict(zip(ref_ids[t].tolist(), ref_w[t].tolist()))
            got = dict(zip(got_ids[t].tolist(), got_w[t].tolist()))
            self.assertEqual(set(got), set(want), f"{msg} row {t}")
            for i, x in want.items():
                self.assertAlmostEqual(got[i], x, delta=1e-6 * max(1.0, abs(x)))

    def test_matches_biased_topk_impl(self):
        g = torch.Generator().manual_seed(0)
        for (e, k), dtype in itertools.product(SHAPES, (torch.bfloat16, torch.float32)):
            for case in ("random", "ties"):
                for tokens in (1, 8, 64, 65, 513):
                    for apply_on_output in (False, True):
                        logits = torch.randn(tokens, e, generator=g) * 2.0
                        if case == "ties":
                            logits = torch.round(logits * 2) / 2  # ~17 values
                        bias = (torch.randn(e, generator=g) * 0.05).float()
                        msg = f"{e=} {k=} {dtype} {case} {tokens=} {apply_on_output=}"
                        with self.subTest(msg=msg):
                            self._compare(
                                logits.to(dtype), bias, k, apply_on_output, msg
                            )

    def test_muse_spark_route_matches_sort(self):
        """Muse's _route through the Pallas op vs the sort path, f32 logits scaled
        before the sigmoid, top-8 of 256: the 1-token rank kernel, single tiles,
        a partial last tile (513) and a 4096-token prefill chunk."""
        from sglang_tpu.models import muse_spark as ms

        mult = 0.17677669529663687
        g = torch.Generator().manual_seed(0)
        for case in ("random", "ties"):
            for tokens in (1, 2, 8, 64, 65, 513, 4096):
                logits = torch.randn(tokens, 256, generator=g) * 8.0
                bias = torch.randn(256, generator=g) * 0.05
                if case == "ties":
                    logits = torch.round(logits)
                lt, bt = logits.float().to("tpu"), bias.float().to("tpu")
                moe = types.SimpleNamespace(
                    gate=lambda _x, lt=lt: (lt, None),
                    router_multiplier=mult,
                    e_score_correction_bias=bt,
                    top_k=8,
                    route_eps=ms._ROUTE_EPS,
                    route_scale=1.0,
                )
                msg = f"{case} {tokens=}"
                with self.subTest(msg=msg):
                    self.assertTrue(self.rt.fits_sigmoid_router_topk(tokens), msg)
                    out = ms.MuseSparkMoE._route(moe, None)
                    ref_w, ref_ids = ms._sort_router_topk(
                        lt * mult, bt, 8, eps=ms._ROUTE_EPS, scale=1.0
                    )
                    self.assertEqual(out.topk_ids.dtype, torch.int32)
                    got_w, got_ids = out.topk_weights.cpu(), out.topk_ids.cpu()
                    ref_w, ref_ids = ref_w.cpu(), ref_ids.cpu()
                    for t in range(tokens):
                        want = dict(zip(ref_ids[t].tolist(), ref_w[t].tolist()))
                        got = dict(zip(got_ids[t].tolist(), got_w[t].tolist()))
                        self.assertEqual(set(got), set(want), f"{msg} row {t}")
                        for i, x in want.items():
                            self.assertAlmostEqual(got[i], x, delta=1e-6)


if __name__ == "__main__":
    unittest.main()
