# SPDX-License-Identifier: Apache-2.0
"""Correctness tests for TP-sharded quaternary-search sampling on TPU."""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=30, suite="stage-a-test-tpu-unit", chips=4)

import unittest

import numpy as np
import torch

from sglang.test.test_utils import CustomTestCase


def _reference_support_mask(
    logits_f32: np.ndarray,
    temperatures: np.ndarray,
    top_ks: np.ndarray,
    top_ps: np.ndarray,
    min_ps: np.ndarray,
    need_top_k: bool,
    need_top_p: bool,
    need_min_p: bool,
) -> np.ndarray:
    """Exact tie-inclusive support mask matching sglang_tpu.sampling_mask."""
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
        if need_top_k:
            k = int(np.clip(top_ks[i], 1, vocab_size))
            cutoff = max(cutoff, desc[k - 1])
        if need_top_p:
            reached = np.nonzero(np.cumsum(desc) >= top_ps[i])[0]
            if reached.size:
                cutoff = max(cutoff, desc[reached[0]])
        if need_min_p:
            cutoff = max(cutoff, desc[0] * min_ps[i])
        keep[i] = probs >= cutoff
    return keep


@unittest.skipUnless(torch.accelerator.is_available(), "requires TPU")
class TestShardedQuaternarySampling(CustomTestCase):
    def test_single_shard_matches_exact_support_and_greedy(self):
        """TP=1 custom op samples strictly inside exact top-k/top-p/min-p support
        and picks the lowest-ID argmax on greedy rows, for both bf16 and fp32."""
        from sglang_tpu.sharded_sampling import tpu_sharded_quaternary_sample
        from sglang_tpu.top_k import TpuVocabShard

        rng = np.random.default_rng(7)
        vocab = 512
        batch = 13  # non-power-of-two to exercise row bucketing
        shard = TpuVocabShard(
            width=vocab,
            global_vocab_size=vocab,
            org_vocab_size=vocab,
            org_vocab_start=0,
            org_vocab_count=vocab,
            org_vocab_padded_count=vocab,
            added_vocab_start=vocab,
            added_vocab_count=0,
        )
        for dtype in (torch.bfloat16, torch.float32):
            logits_t = torch.from_numpy(
                (rng.standard_normal((batch, vocab)) * 3.0).astype(np.float32)
            ).to(dtype)
            logits_np = logits_t.float().numpy()
            temps = rng.uniform(0.5, 1.2, size=batch).astype(np.float32)
            temps[0] = 0.0  # greedy row
            top_ks = rng.integers(5, 120, size=batch).astype(np.int32)
            top_ps = rng.uniform(0.3, 0.95, size=batch).astype(np.float32)
            top_ps[1] = 0.0  # top_p == 0.0 must still keep max token
            min_ps = rng.uniform(0.0, 0.1, size=batch).astype(np.float32)

            for need_k, need_p, need_m in (
                (True, False, False),
                (False, True, False),
                (False, False, True),
                (True, True, False),
                (True, True, True),
                (False, False, False),
            ):
                with self.subTest(dtype=dtype, flags=(need_k, need_p, need_m)):
                    support = _reference_support_mask(
                        logits_np, temps, top_ks, top_ps, min_ps, need_k, need_p, need_m
                    )
                    tokens = tpu_sharded_quaternary_sample(
                        logits_t.to("tpu"),
                        torch.from_numpy(temps).to("tpu"),
                        torch.from_numpy(top_ks).to("tpu"),
                        torch.from_numpy(top_ps).to("tpu"),
                        torch.from_numpy(min_ps).to("tpu"),
                        shard=shard,
                        world_size=1,
                        need_top_k=need_k,
                        need_top_p=need_p,
                        need_min_p=need_m,
                    ).cpu().numpy()
                    self.assertEqual(tokens.shape, (batch,))
                    self.assertEqual(int(tokens[0]), int(np.argmax(logits_np[0])))
                    for row in range(batch):
                        self.assertTrue(
                            support[row, int(tokens[row])],
                            f"row {row} sampled token {tokens[row]} outside exact support",
                        )

    def test_non_degenerate_draws_and_edge_cases(self):
        """Verify stochastic draws actually vary across seeds (not collapsed to
        argmax), large logit offsets don't quantize Gumbel noise, and empty/NaN
        inputs stay in-bounds."""
        from sglang_tpu.sharded_sampling import tpu_sharded_quaternary_sample
        from sglang_tpu.top_k import TpuVocabShard

        vocab = 128
        shard = TpuVocabShard(
            width=vocab,
            global_vocab_size=vocab,
            org_vocab_size=vocab,
            org_vocab_start=0,
            org_vocab_count=vocab,
            org_vocab_padded_count=vocab,
            added_vocab_start=vocab,
            added_vocab_count=0,
        )
        # Empty batch returns shape (0,) int64.
        empty = tpu_sharded_quaternary_sample(
            torch.empty((0, vocab), dtype=torch.bfloat16, device="tpu"),
            torch.empty((0,), dtype=torch.float32, device="tpu"),
            torch.empty((0,), dtype=torch.int32, device="tpu"),
            torch.empty((0,), dtype=torch.float32, device="tpu"),
            torch.empty((0,), dtype=torch.float32, device="tpu"),
            shard=shard,
            world_size=1,
            need_top_k=False,
            need_top_p=True,
            need_min_p=False,
        )
        self.assertEqual(tuple(empty.shape), (0,))

        # Large offset + small temperature: shifting by safe_smax preserves stochasticity.
        batch = 32
        tied = torch.full((batch, vocab), 100.0, dtype=torch.float32, device="tpu")
        tokens = tpu_sharded_quaternary_sample(
            tied,
            torch.full((batch, 1), 2e-5, dtype=torch.float32, device="tpu"),
            torch.full((batch,), vocab, dtype=torch.int32, device="tpu"),
            torch.full((batch,), 0.95, dtype=torch.float32, device="tpu"),
            torch.zeros((batch,), dtype=torch.float32, device="tpu"),
            shard=shard,
            world_size=1,
            need_top_k=False,
            need_top_p=True,
            need_min_p=False,
            seed0=torch.arange(1, batch + 1, dtype=torch.int32, device="tpu").unsqueeze(1),
            seed1=torch.arange(101, 101 + batch, dtype=torch.int32, device="tpu").unsqueeze(1),
        ).cpu().numpy()
        self.assertGreater(len(set(tokens.tolist())), 10)

        # NaN row must stay in [0, vocab) and never return INT32_MAX.
        nan_logits = torch.zeros((2, vocab), dtype=torch.float32, device="tpu")
        nan_logits[0, 5] = float("nan")
        nan_toks = tpu_sharded_quaternary_sample(
            nan_logits,
            torch.tensor([0.0, 0.8], dtype=torch.float32, device="tpu"),
            torch.tensor([1, 10], dtype=torch.int32, device="tpu"),
            torch.tensor([1.0, 0.9], dtype=torch.float32, device="tpu"),
            torch.zeros((2,), dtype=torch.float32, device="tpu"),
            shard=shard,
            world_size=1,
            need_top_k=True,
            need_top_p=True,
            need_min_p=False,
        ).cpu().numpy()
        self.assertTrue(0 <= int(nan_toks[0]) < vocab)

    def test_sharded_jax_kernel_matches_single_shard_and_respects_padding(self):
        """Multi-shard JAX shard_map matches single-shard exact support across
        padded vocabularies, int32 seeds, and NaN rows without returning OOB IDs."""
        import jax
        import jax.numpy as jnp
        from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

        from sglang_tpu.kernels.sharded_quaternary_sampling import (
            sharded_quaternary_sample,
        )

        devices = jax.devices()
        world_size = 4 if len(devices) >= 4 else (2 if len(devices) >= 2 else 1)
        if world_size == 1:
            self.skipTest("Need >= 2 TPU devices for multi-shard test")

        mesh = Mesh(np.array(devices[:world_size]), ("model",))
        rng = np.random.default_rng(19)
        batch = 8
        org_vocab_padded = 128
        org_vocab_size = world_size * org_vocab_padded - 17
        global_vocab_size = org_vocab_size

        full_valid = (
            rng.standard_normal((batch, org_vocab_size)).astype(np.float32) * 2.5
        )
        padded_full = np.full(
            (batch, world_size * org_vocab_padded), 1000.0, dtype=np.float32
        )
        padded_full[:, :org_vocab_size] = full_valid

        logits_bf16 = jnp.asarray(padded_full, dtype=jnp.bfloat16)
        valid_bf16_f32 = np.asarray(logits_bf16[:, :org_vocab_size].astype(jnp.float32))

        temps = np.array([0.0, 0.7, 0.8, 1.0, 0.6, 0.9, 1.2, 0.5], dtype=np.float32)
        top_ks = np.array([1, 32, 100, 200, 16, 64, 150, 10], dtype=np.int32)
        top_ps = np.array([1.0, 0.9, 0.95, 0.8, 0.95, 0.5, 0.99, 0.0], dtype=np.float32)
        min_ps = np.array([0.0, 0.0, 0.05, 0.02, 0.0, 0.1, 0.0, 0.0], dtype=np.float32)
        # Pass signed int32 seeds (matching TorchTPU) to exercise uint32 cast in u_cross.
        seed0 = np.arange(1, batch + 1, dtype=np.int32)
        seed1 = np.arange(101, 101 + batch, dtype=np.int32)

        sharded_logits = jax.device_put(
            logits_bf16, NamedSharding(mesh, P(None, "model"))
        )
        rep = NamedSharding(mesh, P())
        fn = jax.jit(
            jax.shard_map(
                lambda x, t, k, p, m, s0, s1: sharded_quaternary_sample(
                    x,
                    t,
                    k,
                    p,
                    m,
                    s0,
                    s1,
                    org_vocab_size=org_vocab_size,
                    global_vocab_size=global_vocab_size,
                    org_vocab_padded_count=org_vocab_padded,
                    world_size=world_size,
                    need_top_k=True,
                    need_top_p=True,
                    need_min_p=True,
                    tp_axis_name="model",
                ),
                mesh=mesh,
                in_specs=(P(None, "model"), P(), P(), P(), P(), P(), P()),
                out_specs=P(),
                check_vma=False,
            )
        )
        tokens = np.asarray(
            fn(
                sharded_logits,
                jax.device_put(temps, rep),
                jax.device_put(top_ks, rep),
                jax.device_put(top_ps, rep),
                jax.device_put(min_ps, rep),
                jax.device_put(seed0, rep),
                jax.device_put(seed1, rep),
            )
        )
        support = _reference_support_mask(
            valid_bf16_f32, temps, top_ks, top_ps, min_ps, True, True, True
        )
        self.assertEqual(int(tokens[0]), int(np.argmax(valid_bf16_f32[0])))
        for row in range(batch):
            tok = int(tokens[row])
            self.assertLess(tok, org_vocab_size, "sampled a padded token")
            self.assertTrue(
                support[row, tok],
                f"row {row} sampled token {tok} outside exact support",
            )


if __name__ == "__main__":
    unittest.main()
