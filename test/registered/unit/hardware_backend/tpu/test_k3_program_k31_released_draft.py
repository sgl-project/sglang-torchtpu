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
from unittest import mock

import jax.numpy as jnp
from jax.sharding import PartitionSpec as P
import numpy as np
import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.k3_programs import sglang_colocated, sglang_program
from sglang_tpu.k3_programs.kimi_k3 import draft as draft_mod
from sglang_tpu.k3_programs.kimi_k3 import draft_ring, prefill
from sglang_tpu.k3_programs.kimi_k3.decode import KimiDecoder
from sglang_tpu.k3_programs.kimi_k3.decode_ops import GREEDY, Control
from sglang_tpu.k3_programs.kimi_k3.draft_mla_prefill import stream_source
from sglang_tpu.k3_programs.kimi_k3.kernels import dspark
from sglang_tpu.k3_programs.program import RequestInput, SamplingSpec
from sglang_tpu.k3_programs.tools import preshard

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


class TestSharedEmbedding(CustomTestCase):
    """A speculator without its own embedding and LM head takes the target's."""

    def _checkpoint(self, tmp: Path) -> dict:
        from safetensors.numpy import save_file

        rng = np.random.default_rng(0)
        own = {
            name: rng.standard_normal(shape).astype(np.float32)
            for name, shape in dspark.weight_shapes(TINY).items()
            if name not in dspark.SHARED_WITH_TARGET
        }
        save_file(own, str(tmp / "model.safetensors"))
        return own

    def test_shared_tensors(self):
        with tempfile.TemporaryDirectory() as tmp:
            own = self._checkpoint(Path(tmp))
            self.assertEqual(
                dspark.missing_shared(Path(tmp)),
                ("embed_tokens.weight", "lm_head.weight"),
            )
            with self.assertRaises(ValueError):
                dspark.load_checkpoint_weights(Path(tmp), TINY)
            shared = {
                name: np.full((TINY.vocab, TINY.hidden), i + 1, np.float32)
                for i, name in enumerate(dspark.SHARED_WITH_TARGET)
            }
            weights = dspark.load_checkpoint_weights(Path(tmp), TINY, shared)
        self.assertEqual(float(weights["embed_tokens.weight"][3, 2]), 1.0)
        self.assertEqual(float(weights["lm_head.weight"][5, 1]), 2.0)
        np.testing.assert_array_equal(
            weights["fc.weight"].astype(np.float32),
            own["fc.weight"].astype(weights["fc.weight"].dtype).astype(np.float32),
        )

    def test_preshard_reads_the_target(self):
        reads, loaded = [], {}

        class Target:
            def __init__(self, path):
                self.path = path

            def read(self, key):
                reads.append((self.path, key))
                return key

        def load_weights(directory, config, shared=None):
            loaded["shared"] = shared
            return {}

        stub = SimpleNamespace(
            DraftConfig=SimpleNamespace(from_checkpoint=lambda d: TINY),
            missing_shared=lambda d: ("embed_tokens.weight", "lm_head.weight"),
            SHARED_WITH_TARGET=dspark.SHARED_WITH_TARGET,
            load_checkpoint_weights=load_weights,
            kernel_weight_shards=lambda c, w, max_position: "shards",
        )
        mla = SimpleNamespace(is_mla_draft=lambda d: False)
        with (
            mock.patch.object(preshard, "_mla_module", return_value=mla),
            mock.patch.object(
                preshard,
                "_modules",
                return_value=(SimpleNamespace(Checkpoint=Target), stub),
            ),
        ):
            with self.assertRaises(ValueError):
                preshard.draft_shards(stub, "/draft", 16384)
            out = preshard.draft_shards(stub, "/draft", 16384, "/k31")
        self.assertEqual(out, "shards")
        self.assertEqual(
            reads,
            [
                ("/k31", "language_model.model.embed_tokens.weight"),
                ("/k31", "language_model.lm_head.weight"),
            ],
        )
        self.assertEqual(
            sorted(loaded["shared"]), ["embed_tokens.weight", "lm_head.weight"]
        )


class TestRopeTables(CustomTestCase):
    """KernelConfig.draft_rope_bf16: BF16 tables hold exactly what the kernel
    rounds the FP32 rows to, and each window covers a block's 8 positions."""

    def test_bf16_tables(self):
        import dataclasses

        import ml_dtypes

        c = dspark.DraftConfig()
        f32 = dspark.rope_tables(c, 5000)
        bf16 = dspark.rope_tables(dataclasses.replace(c, rope_bf16=True), 5000)
        for a, b in zip(f32, bf16):
            self.assertEqual(b.dtype, ml_dtypes.bfloat16)
            np.testing.assert_array_equal(a.astype(ml_dtypes.bfloat16), b)
        for rope_bf16 in (False, True):
            align, rows, _ = dspark._rope_window(
                dataclasses.replace(c, rope_bf16=rope_bf16)
            )
            self.assertEqual((align, rows), (16, 32) if rope_bf16 else (8, 16))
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

    def test_rank_256_unchanged(self):
        d = _draft(256)
        self.assertEqual(d.parts(16, 4), [(0, 16)])
        self.assertEqual(d.parts(8, 8), [(0, 8)])
        self.assertEqual(d.parts(16, 8), [(0, 8), (8, 8)])


def _stub_fused(weights, caches, positions, aux, logits, vectors, bases, count, anchor):
    out = jnp.zeros((bases.shape[0], 128), jnp.int32)
    out = out.at[:, dspark.OUT_COUNT].set(count).at[:, dspark.OUT_BONUS].set(anchor)
    # Outputs that depend on each request's own verify rows.
    out = out.at[:, 40].set(aux[0, :: dspark.ROWS, 0].astype(jnp.int32))
    out = out.at[:, 41].set(logits[0, :, 0, 0].astype(jnp.int32))
    return out, caches + 1, positions + bases[None, :, None]


class TestDraftingInParts(CustomTestCase):
    """The capped parts draft exactly what one fused call over the whole
    verify would (emitted tokens and control state)."""

    def test_parts_match_one_call(self):
        for verified, rows_per in ((4, 8), (4, 4), (16, 4)):
            with self.subTest(verified=verified, rows_per=rows_per):
                self._check(verified, rows_per)

    def _check(self, verified, rows_per):
        rng = np.random.default_rng(verified * rows_per)
        pages = 3
        control = Control(slots=65, rows=64, pages=pages)
        slots = rng.permutation(np.arange(1, 65))[:verified]
        slots[[0, verified - 1]] = 0  # padding requests share the null slot
        entries = [
            (int(s), i % 3 == 0, int(rng.integers(5, 999)), int(rng.integers(9, 9000)),
             (0.0, 1.0, 0, 0))
            for i, s in enumerate(slots)
        ]  # fmt: skip
        plan = control.plan(entries, [np.arange(pages, dtype=np.int32)] * verified)
        state = np.concatenate([rng.integers(0, 50, 3 * control.slots), plan])
        state = jnp.asarray(state.astype(np.int32))
        total = verified * rows_per
        ids = jnp.asarray(
            rng.integers(0, 1000, 4 * total + verified * pages), jnp.int32
        )
        aux = jnp.asarray(rng.integers(0, 99, (5, total, 16)), jnp.bfloat16)
        logits = jnp.asarray(rng.integers(0, 99, (32, total, 32)), jnp.float32)
        decisions = jnp.asarray(
            np.stack(
                [rng.integers(0, rows_per, verified), rng.integers(0, 999, verified)], 1
            ),
            jnp.int32,
        )

        def draft(requests, first, state):
            fn = draft_mod._batched_fn(
                dspark, _stub_fused, control, (), requests, rows_per, first, verified
            )
            return fn(
                jnp.zeros((1, requests, 2, 4, 8), jnp.bfloat16),
                jnp.zeros((1, requests, 4), jnp.int32),
                jnp.zeros((1, requests, 128), jnp.int32),
                aux, logits, ids, state, decisions,
            )  # fmt: skip

        whole = draft(verified, 0, state)
        parts, part_state = [], state
        for first, requests in _draft(512).parts(verified, rows_per):
            out = draft(requests, first, part_state)
            parts.append(out)
            part_state = out[4]
        np.testing.assert_array_equal(
            np.concatenate([p[0] for p in parts], axis=1), whole[0]
        )
        np.testing.assert_array_equal(np.concatenate([p[3] for p in parts]), whole[3])
        np.testing.assert_array_equal(part_state, whole[4])


def _ring(aux_layers):
    ring = object.__new__(draft_ring.PrefillRing)
    ring.config = SimpleNamespace(aux_layers=tuple(aux_layers))
    ring.sources = {layer: stream_source(layer) for layer in aux_layers}
    return ring


class TestPrefillRingStreams(CustomTestCase):
    def test_k31_taps(self):
        ring = _ring(K31_AUX)
        # 84 is a block snapshot; 76 is pair 9's input (kept), 80 / 88 pair
        # 9's / 10's middles, 92 the final op's input.
        self.assertEqual(ring.entering_layers, (76, 80, 88, 92))
        rows, hidden = 3, 4
        blocks = jnp.arange(8 * rows * hidden, dtype=jnp.float32).reshape(
            8, rows, hidden
        )
        taps = {
            layer: jnp.full((rows, hidden), layer, jnp.float32)
            for layer in ring.entering_layers
        }
        aux = draft_ring.aux_streams(K31_AUX, blocks, taps)
        self.assertEqual(aux.shape, (5, rows, hidden))
        for i, layer in enumerate(K31_AUX):
            expected = blocks[7] if layer == 84 else taps[layer]
            np.testing.assert_array_equal(aux[i], expected)

    def test_kimi_k3_taps_as_before(self):
        # The vendored stack: blocks 2, 4, 6, the pair-10 middle, the prefix.
        ring = _ring((24, 48, 72, 88, 92))
        self.assertEqual(ring.entering_layers, (88, 92))
        blocks = jnp.arange(8 * 2 * 2, dtype=jnp.float32).reshape(8, 2, 2)
        middle, prefix = jnp.full((2, 2), -1.0), jnp.full((2, 2), -2.0)
        aux = draft_ring.aux_streams(
            (24, 48, 72, 88, 92), blocks, {88: middle, 92: prefix}
        )
        old = jnp.stack((blocks[2], blocks[4], blocks[6], middle, prefix))
        np.testing.assert_array_equal(aux, old)

    def test_prefill_keeps_the_ring_streams(self):
        prefiller = object.__new__(prefill.KimiPrefiller)
        prefiller.draft_latents, prefiller.ring = None, _ring(K31_AUX)
        self.assertEqual(prefiller._draft_keep(), (76, 80, 88, 92))
        prefiller.ring = None
        self.assertEqual(prefiller._draft_keep(), ())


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


class TestDecoderWithRingDraft(CustomTestCase):
    def _decoder(self):
        dec = KimiDecoder.__new__(KimiDecoder)
        dec.layout = Control(5, 4, 4)
        dec.control = torch.zeros(dec.layout.size, dtype=torch.int32)
        dec.device_plan, dec.first_aux = None, None
        dec.stats = dict.fromkeys(
            ("plans", "enters", "chained", "packets", "plain", "batched", "predrafts"),
            0,
        )
        dec.draft, dec.verifies = RingDraft(), []

        def verify_packed(ids, aux_layers, layout, control, mode, rates, packet=None):
            dec.verifies.append(dict(ids=ids, mode=mode, packet=packet, rates=rates))
            return ("sharded",), ("aux",), ("decisions",)

        dec.ops = SimpleNamespace(verify_packed=verify_packed)
        dec.spec_req = dec.draft_state = dec.next_ids = dec.next_packet = None
        dec._drafts, dec._fresh = {}, {}
        dec._offered = {"a": ("ring_a", "positions_a")}
        dec._zero = torch.zeros(1, dtype=torch.int32)
        dec._modes = {0: "mode0", 1: "mode1"}
        dec._sync_plan = lambda entries, tables: False
        dec._enter = lambda: lambda control, vector, keep: (("entered", keep),)
        return dec

    def test_verify_then_draft(self):
        dec = self._decoder()
        table = np.array([3, 5, 0, 0], np.int32)
        request = RequestInput(
            req_id="a", computed=10, scheduled=8,
            token_ids=np.arange(11, dtype=np.int32), num_tokens=11, num_prompt_tokens=10,
            block_tables=(table,), sampling=SamplingSpec(),
        )  # fmt: skip
        entry = (1, True, 10, 10, GREEDY)
        first = dec._speculate(request, [entry], [table], False)
        # The first step drafts from the imported ring; placeholder rows (mode 0).
        self.assertEqual(dec.draft.calls[0]["state"].vector, ("ring", "ring_a"))
        self.assertEqual(dec.verifies[0]["mode"], "mode0")
        self.assertEqual(dec.verifies[0]["rates"], dec.draft._synthetic_rates(7))
        self.assertIsNone(dec.next_packet)
        self.assertEqual(first, ("emitted", 0))
        # The next step chains: the draft op's operand, no packet.
        second = dec._speculate(request, [(1, False, 0, 11, GREEDY)], [table], False)
        self.assertEqual(dec.verifies[1]["ids"], ("following", 0))
        self.assertEqual(dec.verifies[1]["mode"], "mode1")
        self.assertIsNone(dec.verifies[1]["packet"])
        self.assertEqual(second, ("emitted", 1))
        self.assertEqual(dec.stats["packets"], 0)

    def test_no_first_step_drafts(self):
        prefiller = SimpleNamespace(draft_latents=None, ring=object())
        decoder = SimpleNamespace(draft=RingDraft())
        self.assertFalse(sglang_colocated.share_first_aux(prefiller, decoder))


class TestRingFirstStepDrafts(CustomTestCase):
    """KernelConfig.ring_draft_first_step: first-step drafts for the ring draft."""

    def _share(self, knob, prefiller, draft):
        from sglang_tpu.k3_programs.kimi_k3 import config

        decoder = SimpleNamespace(draft=draft)
        with mock.patch.object(
            config,
            "active",
            return_value=config.KernelConfig(ring_draft_first_step=knob),
        ):
            return (
                sglang_colocated.share_first_aux(prefiller, decoder),
                prefiller,
                decoder,
            )

    def test_gate(self):
        def ring_prefiller():
            return SimpleNamespace(draft_latents=None, ring=_ring(K31_AUX))

        on, _, _ = self._share(False, ring_prefiller(), RingDraft())
        self.assertFalse(on)
        on, prefiller, decoder = self._share(True, ring_prefiller(), RingDraft())
        self.assertTrue(on)
        self.assertIs(prefiller.first_aux, decoder.first_aux)
        # The MLA draft's gate is unchanged by the knob.
        for knob in (False, True):
            mla = SimpleNamespace(draft_latents=object(), ring=None)
            on, _, _ = self._share(knob, mla, SimpleNamespace(imports_ring=False))
            self.assertTrue(on)

    def test_prefill_keeps_the_last_rows(self):
        calls = {}

        def register(name, mesh, fn, in_specs, out_specs, export_key=None):
            calls.update(name=name, specs=(in_specs, out_specs), key=export_key)
            return lambda *operands: calls.setdefault("operands", operands)

        ring = _ring(K31_AUX)
        ring.mesh, ring.axis, ring._ops = None, "tp", {}
        entering = {layer: ("stream", layer) for layer in (3, 76, 80, 84, 88, 92)}
        with (
            mock.patch.object(draft_ring, "register_op", register),
            mock.patch.object(torch.Tensor, "to", lambda self, device: self),
        ):
            ring.first_aux(256, "blocks", entering, np.array([5, -1], np.int32))
        self.assertIn("first_aux_w256_s2", calls["name"])
        blocks, *taps, picked = calls["operands"]
        self.assertEqual(blocks, "blocks")
        self.assertEqual(taps, [("stream", layer) for layer in (76, 80, 88, 92)])
        self.assertEqual(picked.tolist(), [5, -1])
        self.assertEqual(len(calls["specs"][0]), 1 + 4 + 1)

    def test_first_verify_takes_the_predrafts(self):
        dec = TestDecoderWithRingDraft._decoder(self)
        dec.first_aux = {"a": "aux_a"}
        dec._predraft_logits = torch.zeros((1, 8, 4), dtype=torch.float32)
        table = np.array([3, 5, 0, 0], np.int32)
        request = RequestInput(
            req_id="a", computed=10, scheduled=8,
            token_ids=np.arange(11, dtype=np.int32), num_tokens=11, num_prompt_tokens=10,
            block_tables=(table,), sampling=SamplingSpec(),
        )  # fmt: skip
        emitted = dec._speculate(request, [(1, True, 10, 10, GREEDY)], [table], False)
        predraft, after = dec.draft.calls
        # The draft op drafts from the imported ring and the prompt's last
        # streams, none accepted and the prefill's token as the bonus.
        self.assertEqual(predraft["state"].vector, ("ring", "ring_a"))
        self.assertEqual(predraft["decisions"].tolist(), [[0, 10]])
        # The first verify then verifies those drafts (mode 1, chained).
        self.assertEqual(dec.verifies[0]["ids"], ("following", 0))
        self.assertEqual(dec.verifies[0]["mode"], "mode1")
        self.assertIsNone(dec.verifies[0]["packet"])
        self.assertEqual(emitted, ("emitted", 1))
        self.assertEqual(dec.stats["predrafts"], 1)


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


class TestRingDraftWithVerify(CustomTestCase):
    """KernelConfig.ring_draft_with_verify: the ring draft's single op inside the
    verify's op computes what its own op does."""

    def _draft(self):
        d = object.__new__(draft_mod.DsparkDraft)
        d.dspark, d.config, d.mesh, d.max_position = (
            dspark,
            dspark.DraftConfig(),
            None,
            99,
        )
        d.names, d._ops = ("w",), {}
        return d

    def test_single_parts_match_the_single_op(self):
        d, control = self._draft(), Control(5, 4, 2)
        captured = {}

        def register_global_op(name, mesh, fn, *rest, **kwargs):
            captured["fn"] = fn
            return fn

        with (
            mock.patch.object(
                dspark, "make_fused_draft", lambda *a, **k: _stub_fused_single
            ),
            mock.patch.object(draft_mod, "register_global_op", register_global_op),
        ):
            op = d._build_single(control)
            step, d_in, d_out, donated, _ = d.single_parts(control)
        rng = np.random.default_rng(1)
        rows = dspark.ROWS
        ids = jnp.asarray(
            rng.integers(1, 50, 3 * rows + 1 + rows * control.pages), jnp.int32
        )
        ids = ids.at[2 * rows].set(3)  # slot 3
        state = jnp.asarray(rng.integers(0, 9, control.size), jnp.int32)
        operands = (
            jnp.zeros((1, 4)),  # the weight
            jnp.zeros((1, 2, 4, 8), jnp.bfloat16),
            jnp.zeros((1, 4), jnp.int32),
            jnp.full((5, rows, 16), 7, jnp.bfloat16),
            jnp.zeros((1, rows, 32), jnp.float32),
            jnp.zeros((1, 128), jnp.int32),
            ids,
            state,
            jnp.asarray([[3, 42]], jnp.int32),
        )
        ours = step(*operands)
        theirs = op(*operands)
        self.assertEqual(len(ours), len(theirs))
        for a, b in zip(ours, theirs):
            np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
        self.assertEqual(donated, (1, 2))
        self.assertEqual(len(d_in), 1 + 8)
        self.assertEqual(len(d_out), 6)
        with self.assertRaises(NotImplementedError):
            d.single_parts(control, packet=True)

    def test_lean_epilogue_matches(self):
        # KernelConfig.ring_draft_lean_epilogue: the same outputs, any slot
        # (0 included), accepted count and bonus.
        import dataclasses

        control = Control(5, 4, 3)
        ops = {}
        for lean in (False, True):
            d = self._draft()
            d.config = dataclasses.replace(d.config, lean_epilogue=lean)
            with (
                mock.patch.object(
                    dspark, "make_fused_draft", lambda *a, **k: _stub_fused_single
                ),
                mock.patch.object(
                    draft_mod, "register_global_op", lambda n, m, fn, *a, **k: fn
                ),
            ):
                ops[lean] = (d._build_single(control), d.single_parts(control)[0])
        rows = dspark.ROWS
        rng = np.random.default_rng(7)
        for trial in range(12):
            ids = rng.integers(1, 99, 3 * rows + 1 + rows * control.pages)
            ids[2 * rows] = trial % 5  # the slot, 0 included
            operands = (
                jnp.zeros((1, 4)),
                jnp.zeros((1, 2, 4, 8), jnp.bfloat16),
                jnp.zeros((1, 4), jnp.int32),
                jnp.full((5, rows, 16), trial, jnp.bfloat16),
                jnp.zeros((1, rows, 32), jnp.float32),
                jnp.zeros((1, 128), jnp.int32),
                jnp.asarray(ids, jnp.int32),
                jnp.asarray(rng.integers(0, 9, control.size), jnp.int32),
                jnp.asarray([[trial % rows, 40 + trial]], jnp.int32),
            )
            for which in (0, 1):  # the single op, then the verify op's step
                for a, b in zip(
                    ops[False][which](*operands), ops[True][which](*operands)
                ):
                    np.testing.assert_array_equal(np.asarray(a), np.asarray(b))

    def test_operands_and_finish(self):
        d = self._draft()
        d.weights = {"w": "weight"}
        shapes = [tuple(t.shape) for t in d.single_operands()[1:]]
        self.assertEqual(shapes, [(1, 5, 2048, 128), (1, 2048)])
        d.bind_single(SimpleNamespace(cache="ring", positions="pos"))
        self.assertEqual(d.single_operands(), ("weight", "ring", "pos"))
        with mock.patch.object(draft_mod, "_settled", lambda state: state):
            state, emitted, following, control = d.finish_single(
                ("vec", "ring2", "pos2", "emitted", "following", "control")
            )
        self.assertEqual(
            (state.cache, state.positions, state.vector), ("ring2", "pos2", "vec")
        )
        self.assertEqual(
            (emitted, following, control), ("emitted", "following", "control")
        )
        self.assertIsNone(d._single)

    def test_decoder_routes_through_the_verify_op(self):
        from sglang_tpu.k3_programs.kimi_k3 import config

        dec = TestDecoderWithRingDraft._decoder(self)
        draft = self._draft()
        draft.calls, draft._aux_layers = [], K31_AUX
        draft._synthetic_rates = lambda drafts: None
        calls = []

        def verify_and_draft(
            d, ids, aux_layers, layout, control, mode, previous, rates
        ):
            calls.append((d._single, previous, mode))
            return ("vec", "ring2", "pos2", "emitted", "following", control)

        dec.draft, dec.ops.verify_and_draft = draft, verify_and_draft
        dec.draft_state = SimpleNamespace(
            cache="ring", positions="pos", vector="vector"
        )
        for knob, expected in ((False, False), (True, True)):
            with mock.patch.object(
                config,
                "active",
                return_value=config.KernelConfig(
                    draft_with_verify=True, ring_draft_with_verify=knob
                ),
            ):
                self.assertEqual(dec._one_program(), expected)
        with (
            mock.patch.object(
                config,
                "active",
                return_value=config.KernelConfig(
                    draft_with_verify=True, ring_draft_with_verify=True
                ),
            ),
            mock.patch.object(draft_mod, "_settled", lambda state: state),
        ):
            emitted, following, packet = dec._verify_then_draft("ids", "mode1", None)
        self.assertEqual(calls[0][1:], ("vector", "mode1"))
        self.assertEqual(calls[0][0].cache, "ring")
        self.assertEqual((emitted, following, packet), ("emitted", "following", None))
        self.assertEqual(dec.draft_state.cache, "ring2")


class TestRingDraftEpilogueKernel(CustomTestCase):
    """KernelConfig.ring_draft_epilogue_kernel: dspark.single_epilogue (Pallas
    interpret mode) writes the draft kernel's new context rows into the ring at
    the slots its write_context_rows uses ((base + k) % window, k < block) and
    their positions, in place, and returns the vector and the emitted tokens,
    next ids and control state draft.lean_epilogue builds -- bit for bit, at
    every accepted count, slot 0 and others, bases inside one 128-row slab,
    across two and across the window's wrap."""

    def test_matches_lean_epilogue_and_the_kernel_ring_writes(self):
        import jax
        from jax.experimental.pallas import tpu as pltpu

        if not hasattr(pltpu, "InterpretParams"):
            self.skipTest("Pallas TPU interpret mode unavailable")
        c, control, rows = dspark.DraftConfig(), Control(3, 1, 64), dspark.ROWS
        width = 2 * c.head_dim
        size = 3 * rows + 1 + rows * control.pages  # the single op's ids
        call = jax.jit(
            lambda *a: dspark.single_epilogue(
                c, control, rows, *a, interpret=pltpu.InterpretParams()
            )
        )
        rng = np.random.default_rng(3)
        cases = [  # (base, accepted, slot)
            (0, 0, 0),
            (100, 7, 1),
            (120, 3, 2),
            (125, 5, 1),
            (2040, 7, 2),
            (2044, 2, 1),
            (2047, 6, 0),
            (344064, 4, 1),
            (344061, 1, 2),
        ]
        for base, accepted, slot in cases:
            ring = rng.standard_normal((1, c.layers, c.window, width)).astype(
                jnp.bfloat16
            )
            positions = rng.integers(-1, 9999, (1, c.window)).astype(np.int32)
            new_rows = rng.standard_normal((c.layers, rows, width)).astype(jnp.bfloat16)
            vector = rng.integers(0, 163840, (1, 128)).astype(np.int32)
            vector[0, dspark.OUT_COUNT] = accepted
            ids = rng.integers(0, 163840, size).astype(np.int32)
            ids[rows], ids[2 * rows] = base, slot
            state = rng.integers(0, 99, control.size).astype(np.int32)
            out = [
                np.asarray(x)
                for x in call(
                    jnp.asarray(ids),
                    jnp.asarray(vector),
                    jnp.asarray(state),
                    jnp.asarray(new_rows),
                    jnp.asarray(ring),
                    jnp.asarray(positions),
                )
            ]
            emitted, following, control_state = draft_mod.lean_epilogue(
                dspark,
                control,
                rows,
                jnp.asarray(vector),
                jnp.asarray(ids),
                jnp.asarray(state),
            )
            want_ring, want_positions = ring.copy(), positions.copy()
            for k in range(rows):  # block = ROWS rows, as single_parts calls it
                want_ring[0, :, (base + k) % c.window] = new_rows[:, k]
                want_positions[0, (base + k) % c.window] = base + k
            want = [
                vector,
                np.asarray(emitted)[None],
                np.asarray(following),
                np.asarray(control_state),
                want_ring,
                want_positions,
            ]
            self.assertEqual(len(out), len(want))
            for got, ref in zip(out, want):
                self.assertEqual(got.shape, ref.shape)
                np.testing.assert_array_equal(
                    got.view(np.int16) if got.dtype == jnp.bfloat16 else got,
                    ref.view(np.int16) if ref.dtype == jnp.bfloat16 else ref,
                    err_msg=str((base, accepted, slot)),
                )

    def test_single_parts_route_through_the_epilogue(self):
        import dataclasses

        d, control = TestRingDraftWithVerify._draft(self), Control(3, 1, 64)
        d.config = dataclasses.replace(d.config, epilogue_kernel=True)
        calls = []

        def make_fused_draft(*a, **k):
            calls.append(("fused", k.get("epilogue")))
            return lambda *args: ("vector", "rows")

        def single_epilogue(c, ctl, block, ids, vector, state, rows, cache, pos):
            calls.append(("epilogue", block, ids, vector, state, rows, cache, pos))
            return ("vector2", "emitted", "following", "state2", "ring2", "pos2")

        with (
            mock.patch.object(dspark, "make_fused_draft", make_fused_draft),
            mock.patch.object(dspark, "single_epilogue", single_epilogue),
        ):
            step, d_in, d_out, donated, _ = d.single_parts(control)
            out = step("w", "ring", "pos", "aux", "logits", "prev", "ids", "st", "dec")
        self.assertEqual(calls[0], ("fused", True))
        self.assertEqual(
            calls[1],
            ("epilogue", dspark.ROWS, "ids", "vector", "st", "rows", "ring", "pos"),
        )
        self.assertEqual(
            out, ("vector2", "ring2", "pos2", "emitted", "following", "state2")
        )
        self.assertEqual(donated, (1, 2))


class TestRingDraftDecides(CustomTestCase):
    """KernelConfig.ring_draft_decides: the verify-and-draft op passes the
    verify's pending decisions to the draft step, then commits the draft's
    count and bonus (its vector's lanes) through the verify's ``finish``;
    the op's outputs are the commits' and the draft's, as without the knob.
    The draft kernel needs its epilogue (it reads the ids)."""

    def test_the_commits_follow_the_draft(self):
        import dataclasses

        from sglang_tpu.k3_programs.kimi_k3 import decode_ops

        d, control = TestRingDraftWithVerify._draft(self), Control(3, 1, 64)
        d.config = dataclasses.replace(d.config, epilogue_kernel=True, decides=True)
        d.target_weights = {}
        rows = dspark.ROWS
        vector = np.full((1, 128), -1, np.int32)
        vector[0, dspark.OUT_COUNT], vector[0, dspark.OUT_BONUS] = 3, 4242
        seen = {}

        def step(*args):
            seen["step"] = args
            return (jnp.asarray(vector), "ring2", "pos2", "emitted", "next", "state2")

        def finish(decisions):
            seen["finish"] = np.asarray(decisions)
            return ("conv", "recurrent", "pool")

        def verify(*args):
            seen["verify"] = args
            return "logits", "aux", "pending", finish

        def verify_parts(aux_layers, ctl, rates, decides=False):
            seen["decides"] = decides
            return verify, (P(),) * 3, (P(),) * 6, (1,), "vkey"

        captured = {}

        def register_op(name, mesh, body, in_specs, out_specs, **kwargs):
            captured["body"] = body
            return body

        ops = object.__new__(decode_ops.DecodeOps)
        ops.names, ops.mesh, ops._ops = ("x",), None, {}
        with (
            mock.patch.object(ops, "_verify_parts", verify_parts, create=True),
            mock.patch.object(
                d,
                "single_parts",
                lambda ctl, packet=False: (
                    step,
                    (P(),) * 9,
                    (P(),) * 6,
                    (1, 2),
                    "dkey",
                ),
                create=True,
            ),
            mock.patch.object(decode_ops, "register_op", register_op),
        ):
            ops._build_verify_draft(d, K31_AUX, control)
        self.assertTrue(seen["decides"])
        ids = jnp.zeros(3 * rows + 1 + rows * control.pages, jnp.int32)
        state = jnp.zeros(control.size, jnp.int32)
        modes = jnp.ones((1,), jnp.int32)
        out = captured["body"](
            "v0", "v1", "w", "ring", "pos", "prev", ids, state, modes
        )
        self.assertEqual(seen["verify"][:2], ("v0", "v1"))
        self.assertEqual(seen["step"][:3], ("w", "ring", "pos"))
        self.assertEqual(seen["step"][3:6], ("aux", "logits", "prev"))
        self.assertEqual(seen["step"][-1], "pending")
        np.testing.assert_array_equal(seen["finish"], [[3, 4242]])
        self.assertEqual(out[:3], ("conv", "recurrent", "pool"))
        self.assertEqual(out[4:], ("ring2", "pos2", "emitted", "next", "state2"))

    def test_needs_the_epilogue(self):
        with self.assertRaises(ValueError):
            dspark.make_fused_draft(
                dspark.DraftConfig(),
                SimpleNamespace(size=dspark.RANKS),
                dspark.ROWS,
                local_only=True,
                decides=True,
            )


class TestRingDraftLocalAnchor(CustomTestCase):
    """KernelConfig.ring_draft_local_anchor: the single op takes the decoder's
    replicated embedding (``embedding_full``) as its ``embed_full`` weight --
    from the verify's own operand, not the draft's -- and the draft's
    operands leave it out; the kernel reads the anchor rows from it."""

    def test_the_table_comes_from_the_decoder(self):
        import dataclasses

        from sglang_tpu.k3_programs.kimi_k3 import decode_ops

        d, control = TestRingDraftWithVerify._draft(self), Control(3, 1, 64)
        d.config = dataclasses.replace(d.config, local_anchor=True)
        d.single_names = ("w", "embed_full")
        d.target_weights = {"embed_full": "embedding_full"}
        d.weights = {"w": "weight"}
        self.assertEqual(d.single_operands()[0], "weight")
        self.assertNotIn("embed_full", d.single_operands())
        seen = {}

        def make_fused_draft(*a, **k):
            def local(weights, *rest):
                seen["weights"] = dict(weights)
                return ("vector", "ring2", "pos2")

            return local

        with mock.patch.object(dspark, "make_fused_draft", make_fused_draft):
            step, d_in, d_out, donated, _ = d.single_parts(control)
        self.assertEqual(donated, (2, 3))  # the ring and positions follow both weights
        self.assertEqual(len(d_in), 2 + 8)
        captured = {}

        def register_op(name, mesh, body, in_specs, out_specs, **kwargs):
            captured["body"], captured["donate"] = body, kwargs["donate_argnums"]
            return body

        def verify_parts(aux_layers, ctl, rates, decides=False):
            def verify(*args):
                return "logits", "aux", jnp.zeros((1, 2), jnp.int32), "conv", "rec"

            return verify, (P(),) * 3, (P(),) * 5, (1,), "vkey"

        def fake_step(*args):
            seen["step"] = args
            return ("vector", "ring2", "pos2", "emitted", "next", "state2")

        ops = object.__new__(decode_ops.DecodeOps)
        ops.names, ops.mesh, ops._ops = ("x", "embedding_full"), None, {}
        with (
            mock.patch.object(ops, "_verify_parts", verify_parts, create=True),
            mock.patch.object(
                d,
                "single_parts",
                lambda ctl, packet=False: (fake_step, d_in, d_out, donated, "dkey"),
                create=True,
            ),
            mock.patch.object(decode_ops, "register_op", register_op),
        ):
            ops._build_verify_draft(d, K31_AUX, control)
        rows = dspark.ROWS
        ids = jnp.zeros(3 * rows + 1 + rows * control.pages, jnp.int32)
        state = jnp.zeros(control.size, jnp.int32)
        captured["body"](
            "x0",
            "table",
            "w",
            "ring",
            "pos",
            "prev",
            ids,
            state,
            jnp.ones(1, jnp.int32),
        )
        self.assertEqual(seen["step"][:4], ("w", "table", "ring", "pos"))
        self.assertEqual(captured["donate"], (1, 3, 4))

    def test_only_the_single_op_reads_the_table(self):
        # The standalone ops (first-step drafts) keep the owner broadcast:
        # the table operand comes with the single op's weights only.
        with self.assertRaises(ValueError):
            dspark.make_fused_draft(
                dspark.DraftConfig(local_anchor=True),
                SimpleNamespace(size=dspark.RANKS),
                dspark.ROWS,
                local_anchor=True,
            )


class TestDraftRevision(CustomTestCase):
    def test_revision_pinned_checkpoint(self):
        with mock.patch(
            "huggingface_hub.snapshot_download", return_value="/snap"
        ) as snap:
            sglang_program._local_checkpoint("Inferact/Kimi-K3.1-Pro-DSpark@e4e6e626")
            sglang_program._local_checkpoint("Inferact/Kimi-K3.1-Pro-DSpark-preview")
            sglang_program._local_checkpoint(
                "Inferact/Kimi-K3.1-Pro-DSpark-preview", "6a2ef20a"
            )
            # Two different pins of one draft.
            with self.assertRaisesRegex(ValueError, "revision"):
                sglang_program._local_checkpoint(
                    "Inferact/Kimi-K3.1-Pro-DSpark@e4e6e626", "6a2ef20a"
                )
        self.assertEqual(
            snap.call_args_list,
            [
                mock.call(
                    "Inferact/Kimi-K3.1-Pro-DSpark",
                    revision="e4e6e626",
                    local_files_only=True,
                ),
                mock.call(
                    "Inferact/Kimi-K3.1-Pro-DSpark-preview",
                    revision=None,
                    local_files_only=True,
                ),
                mock.call(
                    "Inferact/Kimi-K3.1-Pro-DSpark-preview",
                    revision="6a2ef20a",
                    local_files_only=True,
                ),
            ],
        )


if __name__ == "__main__":
    unittest.main()
