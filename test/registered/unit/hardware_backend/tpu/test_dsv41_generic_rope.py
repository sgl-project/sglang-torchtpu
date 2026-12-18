# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for SGLANG_TPU_DSV41_DROP_GENERIC_ROPE: the generic RoPE wrappers
of a DeepSeek-V4.1 TPU target are freed after load, readers fail loudly, and the
release refuses when a reader could remain."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import gc
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.rotary_embedding.factory import _ROPE_DICT
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41 import generic_rope
from sglang_tpu.models.deepseek_v41 import hooks as dsv41_hooks
from sglang_tpu.models.deepseek_v41.generic_rope import (
    DroppedRope,
    drop_generic_rope,
)

MAX_POS = 4096
HEAD = 64


class _Rope(torch.nn.Module):
    """A generic wrapper's tables: [max_pos, head] cos/sin + the TPU [max_pos, 2 head]."""

    def __init__(self):
        super().__init__()
        self.register_buffer("cos_sin_cache", torch.ones(MAX_POS, HEAD))
        self.register_buffer("_tpu_cos_sin", torch.ones(MAX_POS, 2 * HEAD))
        self.register_buffer("_tpu_rot", torch.ones(HEAD, HEAD))


def _shared_rope(base: int) -> torch.nn.Module:
    """As core's factory: one cached module per configuration, shared by layers."""
    key = (HEAD, HEAD, MAX_POS, base)
    if key not in _ROPE_DICT:
        _ROPE_DICT[key] = _Rope()
    return _ROPE_DICT[key]


class MQALayer(torch.nn.Module):
    """Stand-in for core's MQALayer: the release matches the class name and reads
    compress_ratio, freqs_cis and rotary_emb only."""

    def __init__(self, compress_ratio: int, base: int):
        super().__init__()
        self.compress_ratio = compress_ratio
        self.register_buffer("freqs_cis", torch.ones(MAX_POS, HEAD // 2))
        self.rotary_emb = _shared_rope(base)


def _model(ratios, bases):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(MQALayer(r, b) for r, b in zip(ratios, bases))
    return model


class TestDropGenericRope(CustomTestCase):
    def setUp(self):
        self._saved = dict(_ROPE_DICT)
        _ROPE_DICT.clear()
        self.addCleanup(self._restore)

    def _restore(self):
        _ROPE_DICT.clear()
        _ROPE_DICT.update(self._saved)

    def test_frees_every_shared_wrapper(self):
        # Two RoPE configurations shared by four layers, as SWA / compressed YaRN.
        model = _model([0, 1, 2, 0], [10000, 160000, 160000, 10000])
        ropes = {id(m.rotary_emb): m.rotary_emb for m in model.layers}
        self.assertEqual(len(ropes), 2)
        self.assertEqual(len(_ROPE_DICT), 2)
        expected = sum(
            b.untyped_storage().nbytes() for r in ropes.values() for b in r.buffers()
        )
        refs = [weakref.ref(r) for r in ropes.values()]
        del ropes

        freed = drop_generic_rope(model)

        self.assertEqual(freed, expected)
        self.assertGreater(freed, 0)
        self.assertEqual(len(_ROPE_DICT), 0)
        gc.collect()
        self.assertTrue(all(r() is None for r in refs))
        for layer in model.layers:
            self.assertIsInstance(layer.rotary_emb, DroppedRope)
            # The layer's own table stays.
            self.assertEqual(tuple(layer.freqs_cis.shape), (MAX_POS, HEAD // 2))
        self.assertEqual(sum(b.numel() for b in model.buffers()), 4 * MAX_POS * 32)
        self.assertEqual(drop_generic_rope(model), 0)

    def test_a_reader_fails_loudly(self):
        model = _model([0], [10000])
        drop_generic_rope(model)
        rope = model.layers[0].rotary_emb
        with self.assertRaisesRegex(RuntimeError, "freqs_cis"):
            rope(torch.zeros(1, dtype=torch.long), torch.zeros(1, HEAD))
        for name in ("cos_sin_cache", "_tpu_cos_sin", "_tpu_rot"):
            with self.assertRaisesRegex(RuntimeError, name):
                getattr(rope, name)
        # Generic module walks probing other attributes see a plain missing one.
        self.assertIsNone(getattr(rope, "quant_method", None))

    def test_refuses_a_layer_whose_compressor_reads_the_wrapper(self):
        model = _model([0, 4], [10000, 160000])
        before = [m.rotary_emb for m in model.layers]
        with self.assertRaisesRegex(RuntimeError, r"ratio \[4\]"):
            drop_generic_rope(model)
        self.assertEqual([m.rotary_emb for m in model.layers], before)

    def test_refuses_when_a_reference_survives(self):
        model = _model([0], [10000])
        held = model.layers[0].rotary_emb.cos_sin_cache  # an unlisted reader
        with self.assertRaisesRegex(RuntimeError, "still referenced"):
            drop_generic_rope(model)
        del held

    def test_refuses_when_a_storage_alias_survives(self):
        # A detached alias shares the table's storage while the tensor itself dies.
        for alias in (lambda t: t.detach(), lambda t: t.data, lambda t: t[:1]):
            _ROPE_DICT.clear()
            model = _model([0], [10000])
            held = alias(model.layers[0].rotary_emb._tpu_cos_sin)
            with self.assertRaisesRegex(RuntimeError, r"1 of 3 table storage"):
                drop_generic_rope(model)
            del held


class TestGenericRopeHooks(CustomTestCase):
    def test_registered_only_with_the_flag(self):
        with tpu_envs.SGLANG_TPU_DSV41_DROP_GENERIC_ROPE.override(False):
            self.assertEqual(dsv41_hooks.generic_rope_hook_specs(), [])
        with tpu_envs.SGLANG_TPU_DSV41_DROP_GENERIC_ROPE.override(True):
            (spec,) = dsv41_hooks.generic_rope_hook_specs()
        self.assertEqual(
            spec[0],
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
        )
        self.assertIs(spec[1], dsv41_hooks.drop_tpu_dsv41_generic_rope)

    def test_hook_runs_on_tpu_targets_only(self):
        with patch.object(generic_rope, "drop_generic_rope") as drop:
            out = dsv41_hooks.drop_tpu_dsv41_generic_rope(
                "r", "m", SimpleNamespace(type="cpu")
            )
            drop.assert_not_called()
            dsv41_hooks.drop_tpu_dsv41_generic_rope(
                "r", "m", SimpleNamespace(type="tpu")
            )
            drop.assert_called_once_with("m")
        self.assertEqual(out, "r")


if __name__ == "__main__":
    unittest.main()
