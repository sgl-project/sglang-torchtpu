"""Core's Sampler draws as TpuSampler does on TPU (hooks/core_sampler_draws.py).

--sampling-backend pytorch builds core's Sampler, whose top-p / min-p filter
sorts the whole vocabulary unless every row has a top-k. The registered hook
sends those unseeded batches through TpuSampler._sample_from_probs on rows
padded to a power of two, leaves every other batch to the method it wraps,
whichever AROUND hook on that method is outer. CPU: the sort-free filter is a
stand-in and its TPU device gate is patched.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.layers import sampler as core_sampler_module
from sglang.srt.layers.sampler import Sampler
from sglang.srt.plugins.hook_registry import HookType, _wrap_fn
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, _top_k_flags
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import sampler as tpu_sampler_module
from sglang_tpu.hooks.core_sampler_draws import draw_as_tpu_sampler

TARGET = "sglang.srt.layers.sampler.Sampler._sample_from_probs"
ROWS, VOCAB = 3, 16
# The only token the stand-in filter keeps.
KEPT = 5


def _batch(top_ks=(TOP_K_ALL,) * ROWS, top_p=1.0, min_p=0.0, *, seeded=False):
    """A batch whose top-k flags follow from its rows, as serving derives them."""
    return SamplingBatchInfo(
        temperatures=torch.ones((ROWS, 1)),
        top_ps=torch.full((ROWS,), top_p),
        top_ks=torch.tensor(top_ks, dtype=torch.int32),
        min_ps=torch.full((ROWS,), min_p),
        need_top_p_sampling=top_p < 1.0,
        need_min_p_sampling=min_p > 0.0,
        vocab_size=VOCAB,
        device="cpu",
        uniform_top_k=top_ks[0] if len(set(top_ks)) == 1 else None,
        sampling_seed=torch.arange(ROWS) if seeded else None,
        **_top_k_flags(list(top_ks)),
    )


def _top_p_batch(*, seeded=False):
    return _batch(top_p=0.9, seeded=seeded)


def _keep_one_token(probs, top_ks, top_ps, min_ps, **needs):
    kept = torch.zeros_like(probs)
    kept[:, KEPT] = probs[:, KEPT]
    return kept


def _patch_filter(test):
    """Patch in the stand-in filter and its TPU device gate for the test."""
    stack = ExitStack()
    test.addCleanup(stack.close)
    stack.enter_context(
        patch.object(tpu_sampler_module, "_use_bsearch_filtering", return_value=True)
    )
    stand_in = patch(
        "sglang_tpu.sampling_mask.tpu_filter_probs", side_effect=_keep_one_token
    )
    return stack, stack.enter_context(stand_in)


def _wrapped(*hooks):
    """Core's method wrapped by AROUND hooks, the first innermost (registration order)."""
    draw = Sampler._sample_from_probs
    for hook in hooks:
        draw = _wrap_fn(draw, hook, HookType.AROUND)
    return draw


class TestCoreSamplerDrawsHook(CustomTestCase):
    def setUp(self):
        # Core's Sampler, as --sampling-backend pytorch builds it.
        self.sampler = object.__new__(Sampler)
        self.probs = torch.softmax(torch.randn(ROWS, VOCAB), dim=-1)
        self.positions = torch.zeros(ROWS, dtype=torch.int64)
        stack, self.filter_probs = _patch_filter(self)
        # Core's own pytorch path: the full-vocabulary sort.
        stack.enter_context(
            patch.object(
                core_sampler_module,
                "get_exec",
                return_value=SimpleNamespace(
                    kernel=SimpleNamespace(sampling_backend="pytorch")
                ),
            )
        )
        self.sort_path = stack.enter_context(
            patch.object(
                core_sampler_module,
                "top_k_top_p_min_p_sampling_from_probs_torch",
                return_value=torch.zeros(ROWS, dtype=torch.int32),
            )
        )

    def _draw(self, draw, info):
        return draw(self.sampler, self.probs, info, self.positions, False)

    def test_registered_hooks_filter_core_batches_without_the_sort(self):
        from sglang_tpu.hooks import HOOKS

        registered = [hook for target, hook, _ in HOOKS if target == TARGET]
        tokens, capture = self._draw(_wrapped(*registered), _top_p_batch())
        self.sort_path.assert_not_called()
        probs, _, top_ps, _ = self.filter_probs.call_args.args
        # Three live rows draw on a bucket of four; the ghost row keeps all.
        ghost = torch.zeros(1, VOCAB)
        self.assertTrue(torch.equal(probs, torch.cat([self.probs, ghost])))
        self.assertTrue(torch.equal(top_ps, torch.tensor([0.9] * ROWS + [1.0])))
        self.assertEqual(tokens.tolist(), [KEPT] * ROWS)
        self.assertIsNone(capture)
        self.assertIn(draw_as_tpu_sampler, registered)

    def test_seeded_batches_reach_the_other_hook_in_either_order(self):
        seeded_tokens = torch.tensor([7, 8, 9], dtype=torch.int32)

        def seed_hook(original, sampler, probs, info, positions, simple):
            # hooks/request_seeds.py's contract: seeded batches drawn here.
            if info.sampling_seed is None:
                return original(sampler, probs, info, positions, simple)
            return seeded_tokens, None

        for order in (
            (seed_hook, draw_as_tpu_sampler),
            (draw_as_tpu_sampler, seed_hook),
        ):
            with self.subTest(outer=order[-1].__name__):
                draw = _wrapped(*order)
                seeded, _ = self._draw(draw, _top_p_batch(seeded=True))
                unseeded, _ = self._draw(draw, _top_p_batch())
                self.assertIs(seeded, seeded_tokens)
                self.assertEqual(unseeded.tolist(), [KEPT] * ROWS)
        self.sort_path.assert_not_called()

    def test_batches_off_the_sort_free_filter_keep_the_wrapped_method(self):
        # Host tensors: TpuSampler would sort them with the padded ghost rows.
        with patch.object(
            tpu_sampler_module, "_use_bsearch_filtering", return_value=False
        ):
            self._draw(_wrapped(draw_as_tpu_sampler), _top_p_batch())
        self.sort_path.assert_called_once()
        self.filter_probs.assert_not_called()

    def test_only_batches_core_sorts_whole_draw_here(self):
        # Through the module: test_tpu_fast_top_k reloads it.
        tpu_sampler = object.__new__(tpu_sampler_module.TpuSampler)
        cases = {
            "top-p": (self.sampler, _top_p_batch(), True),
            "min-p": (self.sampler, _batch(min_p=0.1), True),
            "top-p, a row without top-k": (
                self.sampler,
                _batch((4, TOP_K_ALL, 1), top_p=0.9),
                True,
            ),
            "top-p, top-k past the vocabulary": (
                self.sampler,
                _batch((VOCAB, VOCAB + 1, 4), top_p=0.9),
                True,
            ),
            "plain": (self.sampler, _batch(), False),
            "top-k": (self.sampler, _batch((4,) * ROWS), False),
            "top-k, a row without top-k": (
                self.sampler,
                _batch((4, TOP_K_ALL, 1)),
                False,
            ),
            "top-k and top-p": (self.sampler, _batch((4, 8, 1), top_p=0.9), False),
            "seeded top-p": (self.sampler, _top_p_batch(seeded=True), False),
            # A TpuSampler that reached core's method would otherwise recurse.
            "TpuSampler top-p": (tpu_sampler, _top_p_batch(), False),
        }
        for name, (sampler, info, drawn_here) in cases.items():
            with self.subTest(name):
                self.filter_probs.reset_mock()
                original = MagicMock(return_value=("wrapped", None))
                simple = not (
                    info.need_top_p_sampling
                    or info.need_top_k_sampling
                    or info.need_min_p_sampling
                )
                draw_as_tpu_sampler(
                    original, sampler, self.probs, info, self.positions, simple
                )
                self.assertEqual(original.called, not drawn_here)
                self.assertEqual(self.filter_probs.called, drawn_here)


if __name__ == "__main__":
    unittest.main()
