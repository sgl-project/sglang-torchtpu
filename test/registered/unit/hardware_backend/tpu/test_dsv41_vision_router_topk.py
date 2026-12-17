"""DeepSeek-V4.1's router (vl_routing.vision_topk) on the router top-k kernel under
SGLANG_TPU_DSV41_ROUTER_TOPK_384, on CPU (the kernel in Pallas interpret mode)."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.configs.shared_experts import SharedExpertsConfig
from sglang.srt.layers.moe.topk import TopKConfig
from sglang.srt.multimodal.dsv41 import vl_routing
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.hooks import HOOKS
from sglang_tpu.hooks import moe_topk as hook
from sglang_tpu.moe import router_topk_tpu as rt

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

E, K, IMAGE = 384, 6, 99


def _interpret_op(*args):
    import jax.numpy as jnp
    import numpy as np

    from sglang_tpu.kernels.router_topk import router_topk_jax

    logits, bias, k, renorm, eps, scale, prescored = args
    w, ids = router_topk_jax(
        jnp.asarray(logits.numpy()),
        jnp.asarray(bias.numpy()),
        k,
        renorm,
        eps,
        scale,
        interpret=True,
        prescored=prescored,
    )
    return torch.from_numpy(np.asarray(w)), torch.from_numpy(np.asarray(ids))


def _moe(seed=0, renormalize=True, scaling=2.5, shared=0):
    g = torch.Generator().manual_seed(seed)
    config = TopKConfig(
        top_k=K + shared,
        shared_experts=SharedExpertsConfig(num_fused_shared_experts=shared),
        renormalize=renormalize,
        routed_scaling_factor=scaling,
        apply_routed_scaling_factor_on_output=True,
        scoring_func="sqrtsoftplus",
    )
    return SimpleNamespace(
        topk=SimpleNamespace(routing_inputs=lambda: (None, None), topk_config=config),
        layer_id=0,
        config=SimpleNamespace(image_token_id=IMAGE),
        gate=SimpleNamespace(
            # DeepSeek-V4.1 keeps both correction biases in BF16.
            e_score_correction_bias=(torch.randn(E, generator=g) * 0.05).bfloat16(),
            e_score_correction_bias_vl=(torch.randn(E, generator=g) * 0.05).bfloat16(),
        ),
    )


class TestVisionRouterTopk(CustomTestCase):
    def setUp(self):
        for p in (
            mock.patch.object(vl_routing, "is_cuda", return_value=False),
            mock.patch.object(rt, "_OP_READY", True),
        ):
            p.start()
            self.addCleanup(p.stop)
        self.original = getattr(
            vl_routing.vision_topk, "__wrapped__", vl_routing.vision_topk
        )

    def _route(self, moe, logits, ids, op=_interpret_op):
        with mock.patch.object(rt, "_OP", [op]):
            return hook.vision_topk(self.original, moe, logits, ids)

    def test_the_hook_is_registered_on_vision_topk(self):
        self.assertIn(
            ("sglang.srt.multimodal.dsv41.vl_routing.vision_topk", hook.vision_topk),
            [spec[:2] for spec in HOOKS],
        )

    def _assert_same(self, got, want):
        torch.testing.assert_close(got.topk_ids, want.topk_ids, rtol=0, atol=0)
        torch.testing.assert_close(got.topk_weights, want.topk_weights, rtol=0, atol=0)

    def test_kernel_matches_vision_topk_with_text_and_image_rows(self):
        """Same ids, weights (slot order included) and dtypes as vision_topk's torch
        path: per-row bias (text vs image token, or no input ids), with and without
        renormalization and a fused shared slot, with padded rows, at the 1-token
        rank form and the row loop."""
        g = torch.Generator().manual_seed(1)
        with tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_384.override(True):
            for tokens in (1, 6, 24):
                for renorm, shared, with_ids, padded in (
                    (True, 0, True, False),
                    (False, 0, True, False),
                    (True, 1, True, True),
                    (True, 0, False, True),
                ):
                    with self.subTest(
                        tokens=tokens, renorm=renorm, shared=shared, ids=with_ids
                    ):
                        moe = _moe(tokens, renormalize=renorm, shared=shared)
                        logits = torch.randn(tokens, E, generator=g) * 2.0
                        ids = (
                            torch.where(torch.rand(tokens, generator=g) < 0.5, IMAGE, 7)
                            if with_ids
                            else None
                        )
                        real = (
                            torch.tensor(max(1, tokens - 2), dtype=torch.int32)
                            if padded
                            else None
                        )
                        want = self.original(moe, logits, ids, real)
                        with mock.patch.object(rt, "_OP", [_interpret_op]):
                            got = hook.vision_topk(
                                self.original, moe, logits, ids, real
                            )
                        self._assert_same(got, want)

    def test_non_finite_rows_keep_valid_distinct_ids(self):
        """A NaN / -inf row (e.g. an uninitialized padded row) gets valid distinct
        ids from the kernel and is masked as padding; finite rows match exactly."""
        moe = _moe()
        logits = torch.randn(6, E)
        logits[4] = float("nan")
        logits[5, :] = float("-inf")
        real = torch.tensor(4, dtype=torch.int32)
        with tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_384.override(True):
            with mock.patch.object(rt, "_OP", [_interpret_op]):
                got = hook.vision_topk(self.original, moe, logits, None, real)
        want = self.original(moe, logits, None, real)
        self._assert_same(got, want)
        self.assertTrue((got.topk_ids[4:] == -1).all())

    def test_the_kernel_ranks_torchs_biased_choice(self):
        """The op gets vision_topk's own f32 choice (scores + per-row bias), a zero
        bias, no renormalization, and only its ids are used."""
        calls = []

        def op(*args):
            calls.append(args)
            return _interpret_op(*args)

        moe = _moe()
        logits = torch.randn(6, E)
        ids = torch.tensor([IMAGE, 1, 2, IMAGE, 3, 4])
        with tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_384.override(True):
            self._route(moe, logits, ids, op)
        choice, bias, k, renorm, _, scale, prescored = calls[-1]
        scores = torch.nn.functional.softplus(logits.float()).sqrt()
        row_bias = torch.where(
            (ids == IMAGE)[:, None],
            moe.gate.e_score_correction_bias_vl,
            moe.gate.e_score_correction_bias,
        )
        torch.testing.assert_close(choice, scores + row_bias, rtol=0, atol=0)
        self.assertEqual(choice.dtype, torch.float32)
        self.assertEqual(bias.abs().sum().item(), 0.0)
        self.assertEqual((k, renorm, scale, prescored), (K, False, 1.0, True))

    def test_everything_else_keeps_vision_topk(self):
        moe = _moe()
        logits = torch.randn(6, E)

        def kept(lg=logits, patches=()):
            original = mock.Mock(return_value="kept")
            kernel = mock.Mock(side_effect=AssertionError("kernel"))
            with mock.patch.object(rt, "_OP", [kernel]):
                for p in patches:
                    p.start()
                try:
                    return hook.vision_topk(original, moe, lg, None) == "kept"
                finally:
                    for p in patches:
                        p.stop()

        self.assertTrue(kept())  # env off
        with tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_384.override(True):
            for name, kw in {
                "more than MAX_TOKENS": dict(lg=torch.randn(rt.MAX_TOKENS + 1, E)),
                "other expert count": dict(lg=torch.randn(6, 256)),
                "CUDA": dict(
                    patches=(mock.patch("sglang.srt.utils.is_cuda", return_value=True),)
                ),
                "f64 bias (ranks in f64)": dict(
                    patches=(
                        mock.patch.object(
                            moe.gate,
                            "e_score_correction_bias",
                            moe.gate.e_score_correction_bias.double(),
                        ),
                    )
                ),
                "unregistered op": dict(
                    patches=(mock.patch.object(rt, "_OP_READY", False),)
                ),
                "expert placement": dict(
                    patches=(
                        mock.patch.object(
                            moe.topk, "routing_inputs", lambda: (None, object())
                        ),
                    )
                ),
            }.items():
                with self.subTest(name):
                    self.assertTrue(kept(**kw))


def _interpret_choice_op(scores, choice, k):
    import jax.numpy as jnp
    import numpy as np

    from sglang_tpu.kernels.router_topk import router_topk_jax

    w, ids = router_topk_jax(
        jnp.asarray(scores.numpy()),
        jnp.zeros((scores.shape[1],), jnp.float32),
        k,
        False,
        0.0,
        1.0,
        interpret=True,
        prescored=True,
        choice=jnp.asarray(choice.numpy()),
    )
    return torch.from_numpy(np.asarray(w)), torch.from_numpy(np.asarray(ids))


class TestVisionRouterTopkChoice(TestVisionRouterTopk):
    """SGLANG_TPU_DSV41_ROUTER_TOPK_CHOICE: the kernel ranks the choice and returns the
    scores at the picked ids; bitwise the ids-only kernel + scores.gather and the torch
    path, with the gather gone."""

    def _route_both(self, moe, logits, ids, real=None):
        old_calls, new_calls = [], []

        def old(*a):
            old_calls.append(1)
            return _interpret_op(*a)

        def new(*a):
            new_calls.append(1)
            return _interpret_choice_op(*a)

        with (
            mock.patch.object(rt, "_OP", [old]),
            mock.patch.object(rt, "_CHOICE_OP", []),
        ):
            before = hook.vision_topk(self.original, moe, logits, ids, real)
        with (
            mock.patch.object(rt, "_OP", [old]),
            mock.patch.object(rt, "_CHOICE_OP", [new]),
        ):
            after = hook.vision_topk(self.original, moe, logits, ids, real)
        return before, after, len(old_calls), len(new_calls)

    def test_choice_kernel_is_bitwise_the_gather_path(self):
        g = torch.Generator().manual_seed(7)
        with tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_384.override(True):
            for tokens in (1, 6, 12, 24):
                for renorm, shared, with_ids in (
                    (True, 0, True),
                    (False, 0, True),
                    (True, 1, False),
                ):
                    with self.subTest(tokens=tokens, renorm=renorm, shared=shared):
                        moe = _moe(tokens, renormalize=renorm, shared=shared)
                        logits = torch.randn(tokens, E, generator=g) * 2.0
                        ids = (
                            torch.where(torch.rand(tokens, generator=g) < 0.5, IMAGE, 7)
                            if with_ids
                            else None
                        )
                        before, after, n_old, n_new = self._route_both(moe, logits, ids)
                        self.assertEqual((n_old, n_new), (1, 1))
                        want = self.original(moe, logits, ids)
                        for got in (before, after):
                            self._assert_same(got, want)
                        self.assertTrue(
                            torch.equal(
                                after.topk_weights.view(torch.int32),
                                before.topk_weights.view(torch.int32),
                            )
                        )

    def test_choice_kernel_weights_are_the_scores_at_the_ids(self):
        """Positive control on the kernel itself: weights equal scores.gather(ids)
        bit for bit, and differ from the biased choice at those ids."""
        g = torch.Generator().manual_seed(3)
        scores = torch.nn.functional.softplus(torch.randn(6, E, generator=g)).sqrt()
        choice = scores + torch.randn(6, E, generator=g) * 0.05
        w, ids = _interpret_choice_op(scores, choice, K)
        self.assertTrue(
            torch.equal(
                w.view(torch.int32), scores.gather(-1, ids.long()).view(torch.int32)
            )
        )
        self.assertFalse(torch.equal(w, choice.gather(-1, ids.long())))
        self.assertTrue(torch.equal(ids, torch.topk(choice, K, dim=-1).indices.int()))

    def test_register_builds_the_choice_op_only_with_both_envs(self):
        built = []
        with (
            mock.patch.object(rt, "_OP", []),
            mock.patch.object(rt, "_CHOICE_OP", []),
            mock.patch.object(rt, "_build_op", lambda: "op"),
            mock.patch.object(rt, "_build_choice_op", lambda: built.append(1) or "cop"),
        ):
            with (
                tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_384.override(True),
                tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_CHOICE.override(False),
            ):
                rt.register_router_topk_op()
                self.assertEqual(rt._CHOICE_OP, [])
            with (
                tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_384.override(True),
                tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_CHOICE.override(True),
            ):
                rt.register_router_topk_op()
                self.assertEqual(rt._CHOICE_OP, ["cop"])
        self.assertEqual(built, [1])


class TestChoiceKernelLowers(CustomTestCase):
    def test_choice_kernel_lowers_for_tpu(self):
        """The choice variant lowers for TPU at the 1-token rank form and the round loop."""
        import jax
        from jax.experimental.pallas import tpu as pltpu

        try:
            from jax._src import tpu_info  # noqa: F401
        except ImportError:
            self.skipTest(f"jax {jax.__version__}: no TPU export info on this host")
        import jax.numpy as jnp

        from sglang_tpu.kernels.router_topk import router_topk_jax
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        del pltpu
        for tokens in (1, 6, 24):
            args = (
                jax.ShapeDtypeStruct((tokens, E), jnp.float32),
                jax.ShapeDtypeStruct((tokens, E), jnp.float32),
            )

            def f(scores, choice):
                return router_topk_jax(
                    scores,
                    jnp.zeros((E,), jnp.float32),
                    K,
                    False,
                    0.0,
                    1.0,
                    prescored=True,
                    choice=choice,
                )

            with tpu_info_for_cpu_export():
                exported = jax.export.export(jax.jit(f), platforms=("tpu",))(*args)
            self.assertEqual(exported.out_avals[1].shape, (tokens, K))


class TestChoiceKernelBitExact(CustomTestCase):
    def test_exceptional_scores_keep_their_bits(self):
        """Selected -0.0, a NaN payload and a subnormal come back as their very bits
        (what scores.gather returns), at the round loop and the 1-token rank form."""
        for tokens in (1, 6):
            choice = torch.full((tokens, E), -1.0)
            choice[:, :K] = torch.arange(K, 0, -1, dtype=torch.float32)  # picks 0..K-1
            scores = torch.rand(tokens, E)
            raw = scores.view(torch.int32)
            raw[:, 0] = int(torch.tensor(-0.0).view(torch.int32))
            raw[:, 1] = 0x7F801234  # signaling NaN with a payload
            raw[:, 2] = 1  # smallest subnormal
            w, ids = _interpret_choice_op(scores, choice, K)
            want = scores.gather(-1, ids.long())
            self.assertTrue(
                torch.equal(
                    ids[:, :3], torch.tensor([[0, 1, 2]] * tokens, dtype=ids.dtype)
                )
            )
            self.assertTrue(
                torch.equal(w.view(torch.int32), want.view(torch.int32)), tokens
            )


class TestVisionRouterTopkPrefillNoGather(CustomTestCase):
    """SGLANG_TPU_DSV41_ROUTER_TOPK_PREFILL_NO_GATHER: prefill rows (> MAX_TOKENS)
    avoid XLA's sort and 2D gather (gather_fusion f32[T*k]) with bitwise-identical
    ids and weights; decode/verify (<= MAX_TOKENS) stays 100% untouched."""

    def setUp(self):
        p = mock.patch.object(vl_routing, "is_cuda", return_value=False)
        p.start()
        self.addCleanup(p.stop)
        self.original = getattr(
            vl_routing.vision_topk, "__wrapped__", vl_routing.vision_topk
        )

    def test_prefill_no_gather_is_bitwise_and_decode_untouched(self):
        g = torch.Generator().manual_seed(11)
        self.assertFalse(tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_PREFILL_NO_GATHER.get())
        with (
            tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_384.override(False),
            tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_PREFILL_NO_GATHER.override(True),
        ):
            # Decode/verify rows (<= MAX_TOKENS) must pass straight through to original.
            for dec_rows in (1, 6, 12, 24, rt.MAX_TOKENS):
                moe = _moe(dec_rows)
                lg = torch.randn(dec_rows, E, generator=g)
                orig = mock.Mock(return_value="decode_original")
                self.assertEqual(hook.vision_topk(orig, moe, lg, None), "decode_original")
                orig.assert_called_once()

            # Prefill rows (> MAX_TOKENS: 256 SP local and 2048 full chunk) match bit for bit.
            for prefill_rows in (256, 2048):
                for renorm, shared, with_ids, padded in (
                    (True, 0, True, False),
                    (False, 0, True, False),
                    (True, 1, True, True),
                    (True, 0, False, True),
                ):
                    with self.subTest(
                        rows=prefill_rows, renorm=renorm, shared=shared, ids=with_ids, padded=padded
                    ):
                        moe = _moe(prefill_rows, renormalize=renorm, shared=shared)
                        logits = torch.randn(prefill_rows, E, generator=g) * 2.0
                        ids = (
                            torch.where(torch.rand(prefill_rows, generator=g) < 0.3, IMAGE, 7)
                            if with_ids
                            else None
                        )
                        real = (
                            torch.tensor(prefill_rows - 13, dtype=torch.int32)
                            if padded
                            else None
                        )
                        want = self.original(moe, logits, ids, real)
                        orig_guard = mock.Mock(side_effect=AssertionError("should not fall back"))
                        got = hook.vision_topk(orig_guard, moe, logits, ids, real)
                        self.assertTrue(torch.equal(got.topk_ids, want.topk_ids))
                        self.assertTrue(
                            torch.equal(
                                got.topk_weights.view(torch.int32),
                                want.topk_weights.view(torch.int32),
                            )
                        )
                        self.assertEqual(
                            (got.topk_weights - want.topk_weights).abs().max().item(), 0.0
                        )

    def test_prefill_no_gather_preserves_exceptional_bits_and_non_finite_rows(self):
        tokens = 128
        choice = torch.full((tokens, E), -1.0)
        choice[:, :K] = torch.arange(K, 0, -1, dtype=torch.float32)
        scores = torch.rand(tokens, E)
        raw = scores.view(torch.int32)
        raw[:, 0] = int(torch.tensor(-0.0).view(torch.int32))
        raw[:, 1] = 0x7F801234
        raw[:, 2] = 1
        w, ids = rt._large_batch_pick_bit_exact(scores, choice, K)
        want = scores.gather(-1, ids)
        self.assertTrue(torch.equal(w.view(torch.int32), want.view(torch.int32)))

        # Non-finite padding rows yield distinct valid ids before padding mask.
        moe = _moe(99)
        logits = torch.randn(tokens, E)
        logits[-2] = float("nan")
        logits[-1] = float("-inf")
        real = torch.tensor(tokens - 2, dtype=torch.int32)
        with tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_PREFILL_NO_GATHER.override(True):
            got = hook.vision_topk(self.original, moe, logits, None, real)
        want_out = self.original(moe, logits, None, real)
        self.assertTrue(torch.equal(got.topk_ids, want_out.topk_ids))
        self.assertTrue(
            torch.equal(
                got.topk_weights.view(torch.int32),
                want_out.topk_weights.view(torch.int32),
            )
        )
        self.assertTrue((got.topk_ids[-2:] == -1).all())

    def test_prefill_no_gather_non_finite_clamp_strictly_above_f32_min(self):
        """Guard 3(a): _large_batch_pick_bit_exact clamps nan/-inf to -1e30
        (strictly above f32::min so TPU7x XLA argmax advances past masked lanes
        and always returns topk distinct valid expert ids)."""
        self.assertEqual(rt._NON_FINITE_FLOOR, -1e30)
        self.assertGreater(rt._NON_FINITE_FLOOR, torch.finfo(torch.float32).min)

        tokens = 8
        scores = torch.arange(tokens * E, dtype=torch.float32).view(tokens, E) * 1e-3
        choice = torch.full((tokens, E), float("nan"), dtype=torch.float32)
        choice[0] = float("nan")  # all-NaN row
        choice[1] = float("-inf")  # all--inf row
        choice[2] = float("nan")
        choice[2, 10] = -100.0
        choice[2, 20] = -5.0  # 2 finite entries + NaNs -> finite picked first
        choice[3] = float("-inf")
        choice[3, 7] = float("inf")
        choice[3, 9] = 1.5  # +inf beats finite beats -inf
        choice[4:] = torch.randn(4, E, generator=torch.Generator().manual_seed(7))

        w, ids = rt._large_batch_pick_bit_exact(scores, choice, K)
        # All-NaN and all--inf rows must yield K distinct ids [0..K-1], never duplicates.
        self.assertEqual(ids[0].tolist(), list(range(K)))
        self.assertEqual(ids[1].tolist(), list(range(K)))
        # Row 2: finite entries (20, 10) first, then lowest NaN indices [0, 1, 2, 3].
        self.assertEqual(ids[2].tolist(), [20, 10, 0, 1, 2, 3])
        # Row 3: +inf (7), finite (9), then lowest -inf indices [0, 1, 2, 3].
        self.assertEqual(ids[3].tolist(), [7, 9, 0, 1, 2, 3])
        for row in range(tokens):
            self.assertEqual(len(set(ids[row].tolist())), K, row)
        # Finite rows match torch.topk + gather bit for bit.
        ref_ids = choice[4:].topk(K, dim=-1).indices
        ref_w = scores[4:].gather(-1, ref_ids)
        self.assertTrue(torch.equal(ids[4:], ref_ids))
        self.assertTrue(torch.equal(w[4:].view(torch.int32), ref_w.view(torch.int32)))

    def test_no_gather_min_rows_threshold_and_bitwise_parity(self):
        """SGLANG_TPU_DSV41_ROUTER_TOPK_NO_GATHER_MIN_ROWS enables the bit-exact
        no-gather argmax path at >= min_rows (covering verify & extend) while
        leaving rows < min_rows untouched."""
        self.assertEqual(
            tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_NO_GATHER_MIN_ROWS.get(), 0
        )
        self.assertEqual(rt._no_gather_min_rows(), 0)
        g = torch.Generator().manual_seed(29)
        with (
            tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_384.override(False),
            tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_PREFILL_NO_GATHER.override(False),
            tpu_envs.SGLANG_TPU_DSV41_ROUTER_TOPK_NO_GATHER_MIN_ROWS.override(96),
        ):
            self.assertEqual(rt._no_gather_min_rows(), 96)
            for below in (24, 48, 95):
                moe = _moe(below)
                lg = torch.randn(below, E, generator=g)
                orig = mock.Mock(return_value="below_min_rows")
                self.assertEqual(
                    hook.vision_topk(orig, moe, lg, None), "below_min_rows"
                )
                orig.assert_called_once()
            for at_or_above in (96, 192, 384):
                moe = _moe(at_or_above)
                lg = torch.randn(at_or_above, E, generator=g)
                want = self.original(moe, lg, None, None)
                orig_guard = mock.Mock(
                    side_effect=AssertionError("should engage no_gather_argmax")
                )
                got = hook.vision_topk(orig_guard, moe, lg, None, None)
                self.assertTrue(torch.equal(got.topk_ids, want.topk_ids))
                self.assertTrue(
                    torch.equal(
                        got.topk_weights.view(torch.int32),
                        want.topk_weights.view(torch.int32),
                    )
                )


if __name__ == "__main__":
    unittest.main()
