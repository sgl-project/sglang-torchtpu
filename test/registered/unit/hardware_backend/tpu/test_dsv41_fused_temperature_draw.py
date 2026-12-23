"""SGLANG_TPU_DSV41_FUSED_TEMPERATURE_DRAW: TpuSampler runs an all-stochastic,
temperature-only full-vocabulary sample's temperature softmax and exponential
race as one compiled program (sampler._compiled_temperature_race).

Through TpuSampler.forward on CPU: the sampled token ids are bitwise flag off's
for the same generator state over seeds, row buckets, live rows, temperatures
(per row and broadcast), vocab sizes and logits dtypes, and the generator ends
in the same state; every other case (greedy, filters, seed, logprob, mask
capture, grammar, TP-deterministic draws, unwarmed forms) takes the existing
path; warmup builds every serving form; flag off is inert. CPU cannot show the
TPU softmax reduction tiling."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import sampler as tpu_sampler
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.sampling.sampling_batch_info import (
    HostPaddedSamplingInfo,
)
from sglang_tpu.sampler import TpuSampler

register_cpu_ci(est_time=20, suite="base-a-test-cpu")

FLAG = tpu_envs.SGLANG_TPU_DSV41_FUSED_TEMPERATURE_DRAW


def _info(rows, temperatures, variant="temperature"):
    greedy = variant == "greedy"
    info = HostPaddedSamplingInfo(
        temperatures=temperatures,
        top_ps=torch.full((rows,), 0.9 if variant == "top_p" else 1.0),
        top_ks=torch.full((rows,), 2 if variant == "top_k" else -1, dtype=torch.int32),
        min_ps=torch.full((rows,), 0.1 if variant == "min_p" else 0.0),
        is_all_greedy=greedy,
        is_any_greedy=greedy or variant == "mixed",
        need_top_p_sampling=variant == "top_p",
        need_top_k_sampling=variant == "top_k",
        need_min_p_sampling=variant == "min_p",
        vocab_size=temperatures.shape[0],
        device="cpu",
        host_pad_bs=lambda bs: bs,
        real_batch_size=rows,
        sampling_params_on_cpu=False,
    )
    if variant == "seeded":
        info.sampling_seed = torch.arange(rows, dtype=torch.int64)
    if variant == "mask":
        info.sampling_mask_batch_indices = torch.arange(rows)
    if variant == "grammar":
        info.grammars = [object()]
    return info


@contextlib.contextmanager
def _env(on, warmed):
    with (
        get_context().override_server_args(sampling_backend="pytorch"),
        mock.patch(
            "sglang.srt.layers.sampler.get_parallel",
            return_value=SimpleNamespace(tp_group=SimpleNamespace(device_group=None)),
        ),
        mock.patch.object(tpu_sampler, "_warmed_temperature_draws", warmed),
        FLAG.override(on),
    ):
        yield


class _Calls:
    """Counts the fused program's calls (the compiled op serving takes)."""

    def __init__(self):
        self.n = 0

    def __call__(self, *args):
        self.n += 1
        return tpu_sampler._temperature_race(*args)


def _warm(cap, buckets, vocab):
    warmed = set()
    with (
        mock.patch.object(tpu_sampler, "_warmed_temperature_draws", warmed),
        FLAG.override(True),
        tpu_envs.SGLANG_TPU_SAMPLE_DRAW_ROW_BUCKETS.override(True),
        mock.patch.object(tpu_sampler, "_warmed_sampling_draws", set()),
    ):
        tpu_sampler.warmup_sample_draw_rows(
            device=torch.device("cpu"),
            row_buckets=set(buckets) | {cap},
            vocab_size=vocab,
        )
    return warmed


def _sample(
    on,
    *,
    seed,
    cap,
    rows,
    vocab,
    temps,
    dtype=torch.float32,
    variant="temperature",
    warmed=None,
    return_logprob=False,
):
    """One sample off fresh [cap, V] logits trimmed to rows, as the extend
    samples; returns the tokens, the generator state after, the fused calls and
    the logits buffer."""
    g = torch.Generator().manual_seed(1000 + seed)
    buffer = (torch.randn((cap, vocab), generator=g) * 4).to(dtype)
    logits = buffer if rows == cap else buffer[:rows]
    if warmed is None:
        warmed = _warm(cap, [rows], vocab)
    calls = _Calls()
    with (
        _env(on, warmed),
        mock.patch.object(tpu_sampler, "_compiled_temperature_race", calls),
    ):
        sampler = TpuSampler()
        torch.manual_seed(seed)
        tokens = sampler(
            LogitsProcessorOutput(next_token_logits=logits),
            _info(rows, temps, variant),
            return_logprob,
            [0] * rows if return_logprob else None,
            [None] * rows if return_logprob else None,
            torch.zeros((rows,), dtype=torch.int64),
        )
        state = torch.random.get_rng_state()
    return tokens, state, calls.n, buffer


def _temps(rows, kind, seed):
    g = torch.Generator().manual_seed(seed)
    if kind == "one":
        return torch.ones((rows, 1))
    if kind == "mixed":
        return (torch.rand((rows, 1), generator=g) * 1.9 + 0.05).float()
    if kind == "low":
        return torch.full((rows, 1), 0.07)
    return torch.full((rows, 1), 3.5)


class FusedTemperatureDrawTest(CustomTestCase):
    def test_flag_default_off(self):
        self.assertFalse(FLAG.get())
        self.assertFalse(TpuSampler._fused_temperature_draw)

    def test_tokens_bitwise_over_seeds_rows_temperatures_vocab(self):
        cases = 0
        for vocab in (7, 97, 1000, 4099):
            for cap, rows in ((4, 4), (4, 1), (8, 3), (16, 16), (64, 2), (64, 64)):
                for kind in ("one", "mixed", "low", "high"):
                    for seed in range(3):
                        temps = _temps(rows, kind, seed)
                        off = _sample(
                            False,
                            seed=seed,
                            cap=cap,
                            rows=rows,
                            vocab=vocab,
                            temps=temps,
                        )
                        on = _sample(
                            True,
                            seed=seed,
                            cap=cap,
                            rows=rows,
                            vocab=vocab,
                            temps=temps,
                        )
                        with self.subTest(
                            vocab=vocab, cap=cap, rows=rows, kind=kind, seed=seed
                        ):
                            self.assertEqual((off[2], on[2]), (0, 1))
                            self.assertEqual(on[0].dtype, torch.int64)
                            self.assertTrue(torch.equal(on[0], off[0]))
                            self.assertTrue(torch.equal(on[1], off[1]))
                        cases += 1
        self.assertEqual(cases, 4 * 6 * 4 * 3)

    def test_tokens_bitwise_many_seeds_large_vocab(self):
        # Near-ties are where a reduction-order difference would show: many
        # seeds on a flat-ish distribution.
        for seed in range(200):
            temps = _temps(8, "high", seed)
            off = _sample(False, seed=seed, cap=8, rows=8, vocab=2048, temps=temps)
            on = _sample(True, seed=seed, cap=8, rows=8, vocab=2048, temps=temps)
            self.assertTrue(torch.equal(on[0], off[0]), seed)

    def test_bf16_logits_bitwise(self):
        for seed in range(5):
            temps = _temps(4, "mixed", seed)
            off = _sample(
                False,
                seed=seed,
                cap=4,
                rows=4,
                vocab=513,
                temps=temps,
                dtype=torch.bfloat16,
            )
            warmed = {
                tpu_sampler._temperature_draw_key(
                    torch.zeros(4, 513, dtype=torch.bfloat16), temps
                )
            }
            on = _sample(
                True,
                seed=seed,
                cap=4,
                rows=4,
                vocab=513,
                temps=temps,
                dtype=torch.bfloat16,
                warmed=warmed,
            )
            self.assertEqual(on[2], 1)
            self.assertTrue(torch.equal(on[0], off[0]))
            self.assertTrue(torch.equal(on[1], off[1]))

    def _fallback(self, **kwargs):
        """Fused calls and base-sampler calls of one sample (the base path's own
        work stubbed: only the dispatch is under test)."""
        base = []

        def forward(sampler, logits_output, info, *args):
            base.append(info)
            return torch.zeros(
                logits_output.next_token_logits.shape[0], dtype=torch.int64
            )

        with mock.patch.object(tpu_sampler.Sampler, "forward", forward):
            _, _, n, _ = _sample(True, seed=0, cap=4, rows=4, vocab=97, **kwargs)
        return n, len(base)

    def test_other_cases_fall_back(self):
        temps = _temps(4, "mixed", 0)
        self.assertEqual(self._fallback(temps=temps), (1, 0))
        for variant in (
            "greedy",
            "mixed",
            "top_k",
            "top_p",
            "min_p",
            "seeded",
            "mask",
            "grammar",
        ):
            with self.subTest(variant=variant):
                self.assertEqual(self._fallback(temps=temps, variant=variant), (0, 1))
        # Logprobs, a TP-deterministic draw, an unwarmed form, and broadcast [1, 1]
        # temperatures (not a warmed form).
        self.assertEqual(self._fallback(temps=temps, return_logprob=True), (0, 1))
        with mock.patch.object(tpu_sampler, "_TP_DRAW", (1, 2)):
            self.assertEqual(self._fallback(temps=temps), (0, 1))
        self.assertEqual(self._fallback(temps=temps, warmed=set()), (0, 1))
        self.assertEqual(self._fallback(temps=torch.ones((1, 1))), (0, 1))

    def test_warmup_builds_every_serving_form(self):
        cap, buckets, vocab = 16, (1, 2, 4, 8), 97
        warmed = _warm(cap, buckets, vocab)
        cpu = torch.device("cpu")
        self.assertEqual(
            warmed,
            {
                (
                    torch.Size([rows, vocab]),
                    torch.float32,
                    torch.Size([rows, 1]),
                    torch.float32,
                    cpu,
                )
                for rows in (*buckets, cap)
            },
        )
        for rows in (*buckets, cap):
            _, _, n, _ = _sample(
                True,
                seed=0,
                cap=cap,
                rows=rows,
                vocab=vocab,
                temps=_temps(rows, "mixed", 0),
                warmed=warmed,
            )
            self.assertEqual(n, 1, rows)
        # Nothing warmed with the flag off, without the compiled race it replaces
        # (SGLANG_TPU_SAMPLE_DRAW_ROW_BUCKETS), or in the SPMD verify pass.
        verify = mock.patch(
            "sglang_tpu.compilation.warmup_queue.current_warmup_queue",
            return_value=SimpleNamespace(verify=True),
        )
        for flag, draw_rows, ctx in (
            (False, True, contextlib.nullcontext()),
            (True, False, contextlib.nullcontext()),
            (True, True, verify),
        ):
            with (
                self.subTest(flag=flag, draw_rows=draw_rows),
                mock.patch.object(tpu_sampler, "_warmed_temperature_draws", set()) as w,
                mock.patch.object(tpu_sampler, "_warmed_sampling_draws", set()),
                FLAG.override(flag),
                tpu_envs.SGLANG_TPU_SAMPLE_DRAW_ROW_BUCKETS.override(draw_rows),
                ctx,
            ):
                tpu_sampler.warmup_sample_draw_rows(
                    device=cpu, row_buckets={4}, vocab_size=vocab
                )
                self.assertEqual(w, set())

    def test_flag_off_keeps_the_probs_write_and_on_skips_it(self):
        # Flag off writes the probabilities into the logits rows (sampler_softmax
        # out=logits); the fused draw leaves the logits as they were. Nothing
        # reads them after the draw in this case (no logprob, mask, grammar).
        temps = _temps(2, "mixed", 0)
        _, _, _, off_buffer = _sample(
            False, seed=0, cap=4, rows=2, vocab=97, temps=temps
        )
        _, _, _, on_buffer = _sample(True, seed=0, cap=4, rows=2, vocab=97, temps=temps)
        torch.testing.assert_close(off_buffer[:2].sum(-1), torch.ones(2))
        g = torch.Generator().manual_seed(1000)
        fresh = torch.randn((4, 97), generator=g) * 4
        self.assertTrue(torch.equal(on_buffer, fresh))
        self.assertTrue(torch.equal(off_buffer[2:], fresh[2:]))


if __name__ == "__main__":
    unittest.main()
