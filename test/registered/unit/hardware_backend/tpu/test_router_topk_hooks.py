"""CPU checks of which router top-k calls the TPU hooks hand to the kernel."""

import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.moe import router_topk_tpu as rt

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

E, K = 896, 16


def _logits(tokens=1, experts=E, dtype=torch.bfloat16):
    return torch.randn(tokens, experts).to(dtype)


def _bias(experts=E, dtype=torch.float32):
    return torch.randn(experts).to(dtype)


class TestRouterTopkHooks(CustomTestCase):
    def setUp(self):
        self.kernel_out = ("kernel_w", "kernel_ids")
        self.original = mock.Mock(return_value=("sort_w", "sort_ids"))
        patches = [
            mock.patch.object(rt, "_OP", [lambda *a: self.kernel_out]),
            mock.patch.object(rt, "_OP_READY", True),
        ]
        for p in patches:
            p.start()
            self.addCleanup(p.stop)

    def _grouped(self, logits=None, bias=None, num_expert_group=1, topk_group=1):
        logits = _logits() if logits is None else logits
        bias = _bias() if bias is None else bias
        return rt.biased_grouped_topk_around(
            self.original, logits, logits, bias, K, True, num_expert_group, topk_group
        )

    def test_kimi_k3_shape_takes_the_kernel(self):
        self.assertEqual(self._grouped(), self.kernel_out)
        self.assertEqual(
            rt.biased_topk_around(self.original, None, _logits(), _bias(), K, True),
            self.kernel_out,
        )
        self.original.assert_not_called()

    def test_everything_else_keeps_the_sort(self):
        cases = {
            "unvalidated expert count (Kimi-K2.x)": dict(
                logits=_logits(experts=384), bias=_bias(384)
            ),
            "bf16 bias": dict(bias=_bias(dtype=torch.bfloat16)),
            "per-token bias rows": dict(bias=torch.randn(1, E)),
            "several groups": dict(num_expert_group=8, topk_group=4),
            "more than MAX_TOKENS": dict(logits=_logits(tokens=rt.MAX_TOKENS + 1)),
        }
        for name, case in cases.items():
            with self.subTest(name):
                self.original.reset_mock()
                self.assertEqual(self._grouped(**case), ("sort_w", "sort_ids"))
                self.original.assert_called_once()

    def test_large_batch_matches_the_sort(self):
        # GLM-5.3-Flash prefill: top-8 of 288, one group, past the kernel's MAX_TOKENS.
        from sglang.srt.layers.moe.topk import biased_grouped_topk_impl

        logits, bias = _logits(tokens=rt.MAX_TOKENS + 7, experts=288), _bias(288)
        args = (logits, logits, bias, 8, True, 1, 1, 0, 2.5, True)
        w, ids = rt.biased_grouped_topk_around(self.original, *args)
        self.original.assert_not_called()
        # The eager function, as TPU runs it: on CPU the module-level
        # torch.compile (Inductor) keeps the bf16 sigmoid in f32 and can flip
        # near-ties.
        eager = getattr(
            biased_grouped_topk_impl,
            "_torchdynamo_orig_callable",
            biased_grouped_topk_impl,
        )
        ref_w, ref_ids = eager(*args)
        order, ref_order = ids.argsort(dim=-1), ref_ids.argsort(dim=-1)
        torch.testing.assert_close(ids.gather(1, order), ref_ids.gather(1, ref_order))
        torch.testing.assert_close(w.gather(1, order), ref_w.gather(1, ref_order))

    def test_dsv41_sqrtsoftplus_takes_the_kernel_with_the_env(self):
        """SGLANG_TPU_DSV41_ROUTER_TOPK_384: the 384-expert sqrtsoftplus router takes
        the kernel on torch's own scores (prescored); every other case keeps the
        sort."""
        calls = []

        def op(*args):
            calls.append(args)
            return self.kernel_out

        logits = torch.randn(6, 384)  # f32, as DeepSeek-V4.1's router emits
        bias = _bias(384, torch.bfloat16)  # its bf16 correction bias

        def route(
            lg=logits, bs=bias, scoring="sqrtsoftplus", renorm=True, on_out=False
        ):
            return rt.biased_topk_around(
                self.original,
                lg,
                lg,
                bs,
                6,
                renorm,
                scoring_func=scoring,
                routed_scaling_factor=2.5,
                apply_routed_scaling_factor_on_output=on_out,
            )

        with mock.patch.object(rt, "_OP", [op]):
            self.assertEqual(route(), ("sort_w", "sort_ids"))  # env off
            with tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_384.override(True):
                self.assertEqual(route(), self.kernel_out)
                scores, _, k, renorm, _, _, prescored = calls[-1]
                self.assertTrue(prescored)
                self.assertEqual((k, renorm), (6, True))
                torch.testing.assert_close(
                    scores, torch.nn.functional.softplus(logits).sqrt(), rtol=0, atol=0
                )
                for name, kw in {
                    "bf16 scores + bf16 bias (torch adds in bf16)": dict(
                        lg=logits.bfloat16()
                    ),
                    "other expert count": dict(lg=torch.randn(6, 896), bs=_bias(896)),
                    "sigmoid at 384 (still unvalidated)": dict(scoring="sigmoid"),
                    "more than MAX_TOKENS": dict(
                        lg=torch.randn(rt.MAX_TOKENS + 1, 384)
                    ),
                    "unnormalized but scaled output": dict(renorm=False, on_out=True),
                    "f16 scores": dict(lg=logits.half()),
                    "broadcast (1,) bias": dict(bs=torch.zeros(1)),
                }.items():
                    with self.subTest(name):
                        n = len(calls)
                        self.assertEqual(route(**kw), ("sort_w", "sort_ids"))
                        self.assertEqual(len(calls), n)

    def test_prescored_kernel_matches_the_sort_in_interpret_mode(self):
        """The kernel on prescored sqrtsoftplus scores = biased_topk_impl's picks and
        weights (CPU Pallas interpret), at the 1-token rank form and the row loop."""
        import jax.numpy as jnp
        import numpy as np

        from sglang.srt.layers.moe.topk import biased_topk_impl
        from sglang_tpu.kernels.router_topk import router_topk_jax

        eager = getattr(
            biased_topk_impl, "_torchdynamo_orig_callable", biased_topk_impl
        )
        g = torch.Generator().manual_seed(0)
        for tokens in (1, 6, 24):
            logits = torch.randn(tokens, 384, generator=g) * 2.0
            bias = (torch.randn(384, generator=g) * 0.05).bfloat16()
            scores = torch.nn.functional.softplus(logits).sqrt()
            w, ids = router_topk_jax(
                jnp.asarray(scores.numpy()),
                jnp.asarray(bias.float().numpy()),
                6,
                True,
                1e-20,
                2.5,
                interpret=True,
                prescored=True,
            )
            ref_w, ref_ids = eager(
                logits, logits, bias, 6, True, "sqrtsoftplus", 0, 2.5, None, None, True
            )
            for t in range(tokens):
                want = dict(zip(ref_ids[t].tolist(), ref_w[t].tolist()))
                got = dict(zip(np.asarray(ids)[t].tolist(), np.asarray(w)[t].tolist()))
                self.assertEqual(set(got), set(want), f"{tokens=} row {t}")
                for i, x in want.items():
                    self.assertAlmostEqual(got[i], x, delta=1e-6 * max(1.0, abs(x)))

    def test_softmax_scoring_keeps_the_sort(self):
        out = rt.biased_topk_around(
            self.original, None, _logits(), _bias(), K, True, scoring_func="softmax"
        )
        self.assertEqual(out, ("sort_w", "sort_ids"))

    def test_unregistered_op_keeps_the_sort(self):
        with mock.patch.object(rt, "_OP_READY", False):
            self.assertEqual(self._grouped(), ("sort_w", "sort_ids"))

    def test_switch_off_leaves_the_op_unregistered(self):
        with (
            tpu_envs.SGLANG_TPU_ENABLE_ROUTER_TOPK_KERNEL.override(False),
            mock.patch.object(rt, "_OP_READY", False),
            mock.patch.object(rt, "_build_op") as build,
        ):
            rt.register_router_topk_op()
            self.assertFalse(rt._OP_READY)
        build.assert_not_called()

    def test_dsv41_prefill_sqrtsoftplus_no_gather_matches_bitwise(self):
        """SGLANG_TPU_DSV41_ROUTER_TOPK_PREFILL_NO_GATHER on biased_topk_impl:
        prefill rows (> MAX_TOKENS) match eager biased_topk_impl bit for bit,
        while decode rows (<= MAX_TOKENS) stay on original."""
        from sglang.srt.layers.moe.topk import biased_topk_impl

        eager = getattr(
            biased_topk_impl, "_torchdynamo_orig_callable", biased_topk_impl
        )
        g = torch.Generator().manual_seed(5)
        bias = (torch.randn(384, generator=g) * 0.05).bfloat16()
        logits_dec = torch.randn(24, 384, generator=g) * 2.0
        logits_pre = torch.randn(256, 384, generator=g) * 2.0
        with (
            tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_384.override(False),
            tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_PREFILL_NO_GATHER.override(True),
        ):
            # Decode stays on original.
            self.assertEqual(
                rt.biased_topk_around(
                    self.original,
                    logits_dec,
                    logits_dec,
                    bias,
                    6,
                    True,
                    scoring_func="sqrtsoftplus",
                    routed_scaling_factor=2.5,
                    apply_routed_scaling_factor_on_output=True,
                ),
                ("sort_w", "sort_ids"),
            )
            # Prefill takes _large_batch_pick_bit_exact and matches eager bit for bit.
            self.original.reset_mock()
            got_w, got_ids = rt.biased_topk_around(
                self.original,
                logits_pre,
                logits_pre,
                bias,
                6,
                True,
                scoring_func="sqrtsoftplus",
                routed_scaling_factor=2.5,
                apply_routed_scaling_factor_on_output=True,
            )
            self.original.assert_not_called()
            ref_w, ref_ids = eager(
                logits_pre,
                logits_pre,
                bias,
                6,
                True,
                "sqrtsoftplus",
                0,
                2.5,
                None,
                None,
                True,
            )
            order = got_ids.argsort(dim=-1)
            ref_order = ref_ids.argsort(dim=-1)
            self.assertTrue(
                torch.equal(got_ids.gather(1, order), ref_ids.gather(1, ref_order))
            )
            self.assertTrue(
                torch.equal(
                    got_w.gather(1, order).view(torch.int32),
                    ref_w.gather(1, ref_order).view(torch.int32),
                )
            )


if __name__ == "__main__":
    unittest.main()
