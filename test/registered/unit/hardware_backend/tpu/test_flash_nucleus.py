# SPDX-License-Identifier: Apache-2.0
"""Correctness tests for FlashNucleus fused LM-head + certified sampling on TPU."""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=30, suite="stage-a-test-tpu-unit", chips=1)

import unittest

import numpy as np
import torch

from sglang.test.test_utils import CustomTestCase


def _exact_support_mask(
    logits_f32: np.ndarray,
    temperatures: np.ndarray,
    top_ks: np.ndarray,
    top_ps: np.ndarray,
) -> np.ndarray:
    """Exact unrenormalized top-k AND top-p support matching SGLang."""
    batch_size, vocab_size = logits_f32.shape
    keep = np.ones((batch_size, vocab_size), dtype=bool)
    for i in range(batch_size):
        row = logits_f32[i]
        if temperatures[i] < 1e-6:
            keep[i] = row == row.max()
            continue
        scaled = row / temperatures[i]
        probs = np.exp(scaled - scaled.max())
        probs /= probs.sum()
        cutoff = np.float32(0.0)
        desc = np.sort(probs)[::-1]
        if 0 < top_ks[i] < vocab_size:
            cutoff = max(cutoff, desc[top_ks[i] - 1])
        if top_ps[i] < 1.0:
            reached = np.nonzero(np.cumsum(desc) >= top_ps[i])[0]
            if reached.size:
                cutoff = max(cutoff, desc[reached[0]])
        keep[i] = probs >= cutoff
    return keep


@unittest.skipUnless(torch.accelerator.is_available(), "requires TPU")
class TestFlashNucleusTPU(CustomTestCase):
    def test_pallas_and_xla_match_exact_support_and_fallback(self):
        """Fused Pallas kernel and XLA monoid both sample strictly inside exact
        support across greedy, top-k, top-p, top_p=0, padded vocab tails, and
        uncertified flat-distribution fallback rows, with deterministic seeds."""
        from sglang_tpu.flash_nucleus import tpu_flash_nucleus_sample

        rng = np.random.default_rng(11)
        hidden = 256
        vocab = 1024
        num_padding = 19
        valid_vocab = vocab - num_padding
        batch = 13  # non-power-of-two to exercise row bucketing

        x_np = rng.standard_normal((batch, hidden)).astype(np.float32) * (1.0 / np.sqrt(hidden))
        w_np = rng.standard_normal((vocab, hidden)).astype(np.float32) * 0.5
        # Peaked rows 0..9 certify on fast path; flat rows 10..12 trigger fallback.
        for r in range(10):
            w_np[r % 32] += x_np[r] * 16.0
        # Huge decoy weights in the padded tail to prove tail masking works.
        w_np[valid_vocab:] = 20.0

        x_bf16 = torch.from_numpy(x_np).to(torch.bfloat16)
        w_bf16 = torch.from_numpy(w_np).to(torch.bfloat16)
        scale, soft_cap = 0.75, 30.0
        raw_logits = (x_bf16.float() @ w_bf16.float().T).numpy()[:, :valid_vocab]
        logits_ref = (soft_cap * np.tanh((raw_logits * scale) / soft_cap)).astype(np.float32)

        temps = np.full(batch, 0.8, dtype=np.float32)
        temps[0] = 0.0  # greedy
        temps[10:] = 2.5  # high-temp flat rows -> uncertified exact fallback
        top_ks = np.array([0, 20, 40, 0, 16, 0, 64, 10, 0, 32, 0, 0, 0], dtype=np.int32)
        top_ps = np.array(
            [1.0, 0.95, 0.9, 0.95, 1.0, 0.0, 0.9, 0.95, 0.9, 0.8, 0.95, 0.9, 0.99],
            dtype=np.float32,
        )
        support = _exact_support_mask(logits_ref, temps, top_ks, top_ps)
        s0 = torch.arange(1, batch + 1, dtype=torch.int32, device="tpu")
        s1 = torch.arange(101, 101 + batch, dtype=torch.int32, device="tpu")

        results = {}
        for use_pallas in (True, False):
            with self.subTest(use_pallas=use_pallas):
                tokens, cert = tpu_flash_nucleus_sample(
                    x_bf16.to("tpu"),
                    w_bf16.to("tpu"),
                    torch.from_numpy(temps).to("tpu"),
                    torch.from_numpy(top_ks).to("tpu"),
                    torch.from_numpy(top_ps).to("tpu"),
                    num_padding=num_padding,
                    use_pallas=use_pallas,
                    scale=scale,
                    soft_cap=soft_cap,
                    seed0=s0,
                    seed1=s1,
                )
                tok_np = tokens.cpu().numpy()
                cert_np = cert.cpu().numpy()
                results[use_pallas] = tok_np
                self.assertEqual(tok_np.shape, (batch,))
                self.assertTrue(bool(cert_np[0]))
                self.assertEqual(int(tok_np[0]), int(np.argmax(logits_ref[0])))
                self.assertTrue(bool(np.all(cert_np[:10])))
                # Flat high-temperature rows must fail certification and hit exact fallback.
                self.assertFalse(bool(np.any(cert_np[10:])))
                for row in range(batch):
                    tok = int(tok_np[row])
                    self.assertLess(tok, valid_vocab, "sampled padded tail token")
                    self.assertTrue(
                        support[row, tok],
                        f"row {row} sampled token {tok} outside exact support",
                    )

        # Deterministic seed repeatability.
        tokens_repeat, _ = tpu_flash_nucleus_sample(
            x_bf16.to("tpu"),
            w_bf16.to("tpu"),
            torch.from_numpy(temps).to("tpu"),
            torch.from_numpy(top_ks).to("tpu"),
            torch.from_numpy(top_ps).to("tpu"),
            num_padding=num_padding,
            use_pallas=True,
            scale=scale,
            soft_cap=soft_cap,
            seed0=s0,
            seed1=s1,
        )
        np.testing.assert_array_equal(results[True], tokens_repeat.cpu().numpy())

    def test_3d_pallas_grid_and_transposed_weights(self):
        """Exercise the 3D Pallas grid (num_k > 1, hidden=4096) and weight_transposed=True."""
        from sglang_tpu.flash_nucleus import tpu_flash_nucleus_sample

        rng = np.random.default_rng(29)
        batch, hidden, vocab = 8, 4096, 1024
        x_np = rng.standard_normal((batch, hidden)).astype(np.float32) * (1.0 / np.sqrt(hidden))
        w_np = rng.standard_normal((vocab, hidden)).astype(np.float32) * 0.5
        for r in range(batch):
            w_np[r % 16] += x_np[r] * 16.0
        x_bf16 = torch.from_numpy(x_np).to(torch.bfloat16)
        w_t_bf16 = torch.from_numpy(w_np.T.copy()).to(torch.bfloat16)
        logits_ref = (x_bf16.float() @ w_t_bf16.float()).numpy()

        temps = np.full(batch, 0.8, dtype=np.float32)
        temps[0] = 0.0
        top_ks = np.full(batch, 32, dtype=np.int32)
        top_ps = np.full(batch, 0.95, dtype=np.float32)
        support = _exact_support_mask(logits_ref, temps, top_ks, top_ps)

        tokens, cert = tpu_flash_nucleus_sample(
            x_bf16.to("tpu"),
            w_t_bf16.to("tpu"),
            torch.from_numpy(temps).to("tpu"),
            torch.from_numpy(top_ks).to("tpu"),
            torch.from_numpy(top_ps).to("tpu"),
            weight_transposed=True,
            use_pallas=True,
        )
        tok_np = tokens.cpu().numpy()
        self.assertTrue(bool(cert.all().item()))
        self.assertEqual(int(tok_np[0]), int(np.argmax(logits_ref[0])))
        for row in range(batch):
            self.assertTrue(support[row, int(tok_np[row])])

    def test_pure_temperature_gumbel_and_empty_batch(self):
        """Pure-temperature (with_gumbel=True) produces diverse non-degenerate
        samples even at small temperature + large logit offset, and empty
        batches return shape (0,)."""
        from sglang_tpu.flash_nucleus import tpu_flash_nucleus_sample

        hidden = 128
        vocab = 256
        w_tpu = torch.ones((vocab, hidden), dtype=torch.bfloat16, device="tpu")

        empty_tok, empty_cert = tpu_flash_nucleus_sample(
            torch.empty((0, hidden), dtype=torch.bfloat16, device="tpu"),
            w_tpu,
            torch.empty((0,), dtype=torch.float32, device="tpu"),
            torch.empty((0,), dtype=torch.int32, device="tpu"),
            torch.empty((0,), dtype=torch.float32, device="tpu"),
        )
        self.assertEqual(tuple(empty_tok.shape), (0,))
        self.assertEqual(tuple(empty_cert.shape), (0,))

        batch = 32
        # Large uniform logits (128.0) + small T (2e-5) tests shifted Gumbel stability.
        x_tpu = torch.ones((batch, hidden), dtype=torch.bfloat16, device="tpu")
        tokens, cert = tpu_flash_nucleus_sample(
            x_tpu,
            w_tpu,
            torch.full((batch,), 2e-5, dtype=torch.float32, device="tpu"),
            torch.zeros((batch,), dtype=torch.int32, device="tpu"),
            torch.ones((batch,), dtype=torch.float32, device="tpu"),
            use_pallas=True,
            with_gumbel=True,
        )
        self.assertTrue(bool(cert.all().item()))
        self.assertGreater(len(set(tokens.cpu().tolist())), 10)


if __name__ == "__main__":
    unittest.main()
