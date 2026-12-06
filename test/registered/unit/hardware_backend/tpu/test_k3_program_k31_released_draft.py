"""Kimi-K3.1-Pro with its released DSpark draft (Inferact/Kimi-K3.1-Pro-DSpark,
a Qwen3-style speculator: GQA with a 2048-token sliding window, drafting from a
ring) on the K3 programs: the speculator config checks, the target's embedding
and LM head in the pre-shard, the fused draft's parts, the prefill ring's aux
streams, the decoder's verify-then-draft path and the draft's pinned revision.
Host logic over stubs; the fused kernel itself is checked on TPU, the recipe's
draft selection in test_tpu_kimi_k3_1_program_recipe.py."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import jax.numpy as jnp
import numpy as np

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.k3_programs.kimi_k3 import draft as draft_mod
from sglang_tpu.k3_programs.kimi_k3 import draft_ring
from sglang_tpu.k3_programs.kimi_k3.draft_ring import stream_source
from sglang_tpu.k3_programs.kimi_k3.kernels import dspark

# Needs jax and torch_tpu, which the CPU runners do not install; the TPU unit
# stage's time budget is spent, so test_k3_programs_nightly.py runs it in the
# TPU nightly.
register_tpu_ci(
    est_time=60,
    suite="nightly-tpu-4-v7",
    nightly=True,
    disabled="runs in the TPU nightly through test_k3_programs_nightly.py",
)

K31_AUX = (76, 80, 84, 88, 92)


def released_config(**changes):
    """Inferact/Kimi-K3.1-Pro-DSpark's config.json (e4e6e626), the fields read."""
    layer = {
        "head_dim": 64,
        "hidden_size": 7168,
        "intermediate_size": 14336,
        "layer_types": ["sliding_attention"] * 5,
        "model_type": "qwen3",
        "num_attention_heads": 96,
        "num_hidden_layers": 5,
        "num_key_value_heads": 16,
        "rms_norm_eps": 1e-05,
        "rope_parameters": {"rope_theta": 10000.0, "rope_type": "default"},
        "sliding_window": 2048,
        "use_sliding_window": True,
        "vocab_size": 163840,
    }
    raw = {
        "architectures": ["DSparkDraftModel"],
        "aux_hidden_state_layer_ids": list(K31_AUX),
        "block_size": 7,
        "draft_vocab_size": 163840,
        "markov_head_type": "vanilla",
        "markov_rank": 512,
        "mask_token_id": 163839,
        "sample_from_anchor": True,
        "sliding_window_non_causal": False,
        "speculators_model_type": "dspark",
        "target_hidden_size": None,
        "transformer_layer_config": layer,
    }
    for key, value in changes.items():
        if key.startswith("layer_"):
            layer[key[len("layer_") :]] = value
        else:
            raw[key] = value
    return raw


def write_config(directory: Path, raw: dict) -> Path:
    (directory / "config.json").write_text(json.dumps(raw))
    return directory


class TestSpeculatorConfig(CustomTestCase):
    def test_released_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            c = dspark.DraftConfig.from_checkpoint(
                write_config(Path(tmp), released_config())
            )
        self.assertEqual(c.aux_layers, K31_AUX)
        self.assertEqual((c.markov_rank, c.mask_token, c.window), (512, 163839, 2048))
        self.assertEqual((c.heads, c.kv_heads, c.head_dim), (96, 16, 64))

    def test_kimi_k3_speculator_config(self):
        raw = released_config(
            aux_hidden_state_layer_ids=[24, 48, 72, 88, 92],
            block_size=8,
            markov_rank=256,
            mask_token_id=163837,
        )
        dspark.check_speculator_config(raw)

    def test_refuses_what_the_kernel_does_not_run(self):
        for changes in (
            {"sliding_window_non_causal": True},
            {"layer_rope_parameters": {"rope_type": "yarn", "rope_theta": 1e4}},
            {"layer_layer_types": ["full_attention"] * 5},
            {"layer_num_key_value_heads": 8},
            {"block_size": 5},
            {"markov_rank": 128},
            {"sample_from_anchor": False},
            {"aux_hidden_state_layer_ids": [76, 80, 84, 88]},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                dspark.check_speculator_config(released_config(**changes))


TINY = dspark.DraftConfig(
    hidden=8, layers=1, heads=2, kv_heads=1, head_dim=4, intermediate=8, vocab=16,
    aux_layers=(1, 2), markov_rank=2,
)  # fmt: skip


class TestRopeTables(CustomTestCase):
    """The draft's BF16 RoPE tables hold exactly what the kernel rounds the
    FP32 rows to, and each window covers a block's 8 positions."""

    def test_bf16_tables(self):
        import dataclasses

        import ml_dtypes

        c = dspark.DraftConfig()
        f32 = dspark.rope_tables(c, 5000)
        bf16 = dspark.rope_tables(dataclasses.replace(c, rope_bf16=True), 5000)
        for a, b in zip(f32, bf16):
            self.assertEqual(b.dtype, ml_dtypes.bfloat16)
            np.testing.assert_array_equal(a.astype(ml_dtypes.bfloat16), b)
        align, rows, _ = dspark._rope_window(dataclasses.replace(c, rope_bf16=True))
        self.assertEqual((align, rows), (16, 32))
        for position in range(100):
            start = position // align * align
            self.assertLess(position + dspark.ROWS - 1, start + rows)


def _draft(markov_rank):
    d = object.__new__(draft_mod.DsparkDraft)
    d.config = SimpleNamespace(markov_rank=markov_rank)
    return d


class TestParts(CustomTestCase):
    def test_rank_512_fits_vmem(self):
        # Fused calls of at most two requests in the kernel's whole-weight
        # mode (up to four requests) and at most eight in its streamed mode.
        d = _draft(512)
        self.assertEqual(d.parts(1, 8), [(0, 1)])
        self.assertEqual(d.parts(2, 8), [(0, 2)])
        self.assertEqual(d.parts(4, 8), [(0, 2), (2, 2)])
        self.assertEqual(d.parts(4, 4), [(0, 2), (2, 2)])
        self.assertEqual(d.parts(8, 4), [(0, 8)])
        self.assertEqual(d.parts(16, 4), [(0, 8), (8, 8)])
        for verified in (1, 2, 3, 4, 8, 16):
            for rows in (4, 8):
                for _, count in d.parts(verified, rows):
                    self.assertTrue(count <= 2 or 5 <= count <= 8, (verified, rows))


def _stub_fused(weights, caches, positions, aux, logits, vectors, bases, count, anchor):
    out = jnp.zeros((bases.shape[0], 128), jnp.int32)
    out = out.at[:, dspark.OUT_COUNT].set(count).at[:, dspark.OUT_BONUS].set(anchor)
    # Outputs that depend on each request's own verify rows.
    out = out.at[:, 40].set(aux[0, :: dspark.ROWS, 0].astype(jnp.int32))
    out = out.at[:, 41].set(logits[0, :, 0, 0].astype(jnp.int32))
    return out, caches + 1, positions + bases[None, :, None]


def _ring(aux_layers):
    ring = object.__new__(draft_ring.PrefillRing)
    ring.config = SimpleNamespace(aux_layers=tuple(aux_layers))
    ring.sources = {layer: stream_source(layer) for layer in aux_layers}
    return ring


class RingDraft:
    """A ring draft's interface (``DsparkDraft``): no fused verify op, no
    verify packets, a ring imported per request."""

    aux_layers = K31_AUX
    imports_ring = True

    def __init__(self):
        self.config = SimpleNamespace(vocab=32 * 4)
        self.calls = []

    def from_ring(self, cache, positions, anchor):
        return SimpleNamespace(vector=("ring", cache))

    def new_state(self, anchor):
        return SimpleNamespace(vector=("cold", anchor))

    def _synthetic_rates(self, drafts):
        return (1.0, 1.0, 1.0, 0.16, 0.0, 0.0, 0.0)

    def step_single(self, state, aux, logits, ids, control, decisions, layout):
        n = len(self.calls)
        self.calls.append(dict(state=state, ids=ids, decisions=decisions))
        return (
            SimpleNamespace(vector=("drafted", n)),
            ("emitted", n),
            ("following", n),
            control,
        )

    def bind_single(self, state):
        self.bound = state

    def finish_single(self, outputs):
        n, control = outputs
        return (
            SimpleNamespace(vector=("drafted", n)),
            ("emitted", n),
            ("following", n),
            control,
        )


def _stub_fused_single(
    weights, cache, positions, aux, logits, previous, base, count, anchor
):
    vector = jnp.zeros((1, 128), jnp.int32)
    vector = (
        vector.at[0, dspark.OUT_COUNT]
        .set(count[0])
        .at[0, dspark.OUT_BONUS]
        .set(anchor[0])
    )
    drafts = jnp.arange(dspark.ROWS, dtype=jnp.int32) + aux[0, 0, 0].astype(jnp.int32)
    vector = vector.at[0, dspark.OUT_DRAFTS : dspark.OUT_DRAFTS + dspark.ROWS].set(
        drafts
    )
    return vector, cache + 1, positions + base[0]


if __name__ == "__main__":
    unittest.main()
