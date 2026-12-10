# SPDX-License-Identifier: Apache-2.0
"""The plugin LayerSplit (sglang_tpu.models.deepseek_v41.layer_split) end to end
on CPU, core unchanged: one forward run as a head
program (embed + layers [0, cut)) and a tail program (layers [cut, end) from the
head's carry) equals the uncut forward bit for bit -- the outputs (hidden and
pre-head rows, or the logits processor's inputs through the real
DeepseekV4ForCausalLM.forward), the DSpark aux captures, and every KV pool
state tensor.

Built on the decoder-replay CPU fixture (test_dsv41_decoder_replay_model): the
real core forward and layer loop, the real DeepSeek-V4.1 TPU attention backend
and KV pool, the TPU plugin hooks on core, small deterministic layer bodies.
The fixture has no Engram; here layers 2 and 4 get a stub Engram (a hashed
row-wise residual update) and a stub hasher, and the cut is before one of them.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=600, suite="base-a-test-cpu")

import contextlib
import functools
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.models.deepseek_v4_mhc import HcState
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.models.deepseek_v41 import decoder_replay
from sglang_tpu.models.deepseek_v41 import layer_split as split_mod
from sglang_tpu.models.deepseek_v41.hooks import tpu_dsv41_hc_combine
from sglang_tpu.models.deepseek_v41.layer_split import LayerSplit, SplitHeadDone

# The decoder-replay fixture sits next to this file (no package: import by path).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_dsv41_decoder_replay_model import (  # noqa: E402
    _TOKENS,
    CHUNK1,
    CHUNK2,
    HC,
    LATE,
    H,
    _captures,
    _loc,
    _Run,
    _stub_combine,
)

ENGRAM_LAYERS = (2, 4)  # LATE == 4: a cut at the late-layer start is allowed
NUM_HASH = 64


class _StubEngram(nn.Module):
    """Row-wise: a hashed per-stream update of the residual."""

    def __init__(self, hash_index: int, g: torch.Generator):
        super().__init__()
        self.layer_hash_index = hash_index
        self.table = torch.randn(NUM_HASH, HC, H, generator=g) * 0.1

    def forward(
        self, x, hash_ids, forward_batch=None, *, input_ids, cp_all_tokens=False
    ):
        return (x.float() + self.table[hash_ids.long() % NUM_HASH]).to(x.dtype)


def _stub_hasher(input_ids, forward_batch):
    ids = input_ids.long()
    return torch.stack([ids * 7 + 3, ids * 13 + 5], 1) % NUM_HASH


def _step(start, count):
    """Slot 1 past its 600-token prompt: a 1-token (decode) or a short (verify)
    extend; the fixture builds EXTEND batches only."""
    fill = max(_TOKENS[1].shape[0], start + count)
    ids = torch.randint(
        0, 4096, (count,), generator=torch.Generator().manual_seed(start)
    )
    return [(1, start, count, fill, ids)]


# Chunked prefill (two chunks over three requests), then decode and verify.
STEPS = (
    ("chunk1", CHUNK1),
    ("chunk2", CHUNK2),
    ("decode", _step(600, 1)),
    ("verify", _step(601, 6)),
)


def _pool_tensors(pool):
    """Every tensor the pool reaches (attributes, lists, dicts, nested objects),
    by attribute path; each storage once."""
    out, seen = {}, set()

    def walk(obj, path, depth):
        if isinstance(obj, torch.Tensor):
            if id(obj) not in seen:
                seen.add(id(obj))
                out[path] = obj
            return
        if (
            depth > 6
            or id(obj) in seen
            or isinstance(
                obj,
                (str, bytes, int, float, bool, type(None), torch.dtype, torch.device),
            )
        ):
            return
        seen.add(id(obj))
        if isinstance(obj, dict):
            items = obj.items()
        elif isinstance(obj, (list, tuple)):
            items = enumerate(obj)
        elif hasattr(obj, "__dict__") and type(obj).__module__.startswith(
            ("sglang", "types")
        ):
            items = vars(obj).items()
        else:
            return
        for k, v in items:
            walk(v, f"{path}.{k}", depth + 1)

    walk(pool, "pool", 0)
    return out


class _SplitRun(_Run):
    """The fixture's run with Engram at ENGRAM_LAYERS; ``forward(split=cut)`` runs
    the step as a head and a tail call of the model (or of the causal LM)."""

    def __init__(self, testcase, *, mode, aux_layers, window=False):
        super().__init__(
            testcase, mode=mode, window=window, aux_layers=aux_layers or []
        )
        g = torch.Generator().manual_seed(1234)
        for idx, layer_id in enumerate(ENGRAM_LAYERS):
            # Instance __dict__: the stub layer's class attribute engram=None
            # would shadow a module registered through nn.Module.__setattr__.
            self.model.layers[layer_id].__dict__["engram"] = _StubEngram(idx, g)
        self.model.engram_hasher = _stub_hasher
        self.model.layer_split = None
        if not aux_layers:
            self.model.dspark_layers_to_capture = None
        self.carries = []

    def _batch(self, chunk):
        positions = torch.cat([torch.arange(s, s + n) for _, s, n, _, _ in chunk])
        ids = torch.cat([t for *_, t in chunk])
        locs = torch.cat(
            [_loc(slot, torch.arange(s, s + n)) for slot, s, n, _, _ in chunk]
        )
        pad = 3
        return SimpleNamespace(
            batch_size=len(chunk),
            positions=torch.cat([positions, torch.zeros(pad, dtype=torch.int64)]),
            input_ids=torch.cat([ids, torch.zeros(pad, dtype=torch.int64)]),
            out_cache_loc=torch.cat([locs, torch.zeros(pad, dtype=torch.int64)]),
            forward_mode=ForwardMode.EXTEND,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            return_logprob=False,
            extend_seq_lens_cpu=[n for _, _, n, _, _ in chunk],
            extend_seq_lens=torch.tensor([n for _, _, n, _, _ in chunk]),
            extend_prefix_lens_cpu=[s for _, s, _, _, _ in chunk],
            req_pool_indices=torch.tensor([slot for slot, *_ in chunk]),
            encoder_swa_row_floor=None,
            encoder_swa_compress_rows=None,
            attn_cp_metadata=None,
            decoder_fill_lens=[f for *_, f, _ in chunk],
            decoder_rows_bucket=None,
        )

    def forward(
        self, chunk, *, split=None, causal_lm=False, buffers=False, split_obj=None
    ):
        """Returns (hidden, pre_hc, aux list) -- or, with ``causal_lm``, what
        the stub logits processor saw (hidden, input ids, aux list)."""
        from sglang.srt.models import deepseek_v4 as core_model
        from sglang.srt.plugins.hook_registry import HookType, _wrap_fn
        from sglang_tpu.models.deepseek_v41.decoder_replay import (
            clear_full_layout_head,
            scatter_decoder_rows,
            scatter_dspark_capture,
            skip_empty_decoder,
        )

        fb = self._batch(chunk)
        self.backend.init_forward_metadata(fb)
        # The TPU hooks on core (decoder_replay_sync.hook_specs), as the fixture.
        hooks = (
            patch.object(
                core_model.DeepseekV4Model,
                "forward",
                _wrap_fn(
                    core_model.DeepseekV4Model.forward,
                    scatter_dspark_capture,
                    HookType.AROUND,
                ),
            ),
            patch.object(
                core_model,
                "_scatter_tail_rows",
                _wrap_fn(
                    core_model._scatter_tail_rows, scatter_decoder_rows, HookType.AROUND
                ),
            ),
            patch.object(
                core_model.DeepseekV4Model,
                "_forward_layers_hc_pre_from_prev",
                _wrap_fn(
                    core_model.DeepseekV4Model._forward_layers_hc_pre_from_prev,
                    skip_empty_decoder,
                    HookType.AROUND,
                ),
            ),
            # SPLIT_CUT's hook (layer_split.hook_specs targets the platform
            # layers' forward_hc_pre_from_prev; here the stub layers').
            patch.object(
                type(self.model.layers[0]),
                "forward_hc_pre_from_prev",
                _wrap_fn(
                    type(self.model.layers[0]).forward_hc_pre_from_prev,
                    split_mod.stand_in_carry,
                    HookType.AROUND,
                ),
            ),
            patch.object(
                HcState,
                "materialized",
                _wrap_fn(
                    HcState.materialized,
                    decoder_replay.record_final_hc_state,
                    HookType.AROUND,
                ),
            ),
        )
        with contextlib.ExitStack() as stack:
            for h in hooks:
                stack.enter_context(h)
            stack.enter_context(
                forward_context(ForwardContext(attn_backend=self.backend))
            )
            stack.enter_context(
                patch(
                    "sglang.kernels.ops.layernorm.mhc.mhc_combine",
                    lambda x, pre, hc, dtype: tpu_dsv41_hc_combine(
                        None, x, pre, hc, dtype
                    ),
                )
            )
            stack.enter_context(
                patch("sglang.srt.models.deepseek_v4_mhc.combine", _stub_combine)
            )
            stack.enter_context(torch.no_grad())
            if causal_lm:
                call = self._causal_lm(fb, core_model, clear_full_layout_head)
            else:
                call = functools.partial(
                    self.model.forward,
                    fb.input_ids,
                    fb.positions,
                    fb,
                    self.embed[fb.input_ids],
                )
            try:
                if split_obj is not None:
                    # One split forward as given (the guard tests).
                    self.model.layer_split = split_obj
                    out = call()
                elif split is None:
                    out = call()
                elif buffers:
                    # Fixed-size buffers (as the TPU policy keeps in donated state),
                    # oversized and filled with junk: the tail must read exactly the
                    # head's rows.
                    bufs = self._carry_buffers(core_model, fb.input_ids.shape[0], split)
                    self.model.layer_split = LayerSplit("head", split, buffers=bufs)
                    head_out = self._head(call)
                    assert tuple(head_out.shape) == (
                        1,
                    )  # the carry stays in the buffers
                    self.model.layer_split = LayerSplit("tail", split, buffers=bufs)
                    out = call()
                else:
                    self.model.layer_split = LayerSplit("head", split)
                    carry = self._head(call)
                    assert isinstance(carry, dict), type(carry)
                    self.carries.append(carry)
                    self.model.layer_split = LayerSplit("tail", split, carry)
                    out = call()
            finally:
                self.model.layer_split = None
                self.backend.head_full_layout = None
                self.backend.forward_metadata = None
        if causal_lm:
            return out.seen
        if self.model.dspark_layers_to_capture is None:
            hidden, pre_hc = out
            return hidden, pre_hc, []
        (hidden, pre_hc), aux = out
        return hidden, pre_hc, _captures(aux)

    def _head(self, call):
        """The head call ends at the cut with SplitHeadDone (compile_policy's
        fn_head returns its output); the model's attributes are restored."""
        model = self.model
        before = (
            model.start_layer,
            model.end_layer,
            model.decoder_replay_tail,
            model.dspark_layers_to_capture,
        )
        try:
            call()
        except SplitHeadDone as done:
            out = done.output
        else:
            raise AssertionError("the head forward did not stop at the cut")
        after = (
            model.start_layer,
            model.end_layer,
            model.decoder_replay_tail,
            model.dspark_layers_to_capture,
        )
        assert after == before, (before, after)
        assert split_mod._STAND_IN.get() is None
        return out

    def _carry_buffers(self, core_model, rows, cut):
        model = self.model  # the DeepseekV4Model instance (core_model is its module)
        hc, hidden = model.hc_mult, self.embed.shape[-1]
        dtype, pad = self.embed.dtype, rows + 7
        n_aux = sum(1 for i in (model.dspark_layers_to_capture or ()) if i < cut)
        return {
            "residual": torch.full((pad, hc, hidden), 123.0, dtype=dtype),
            "pre": torch.full((pad, hc), -7.0, dtype=torch.float32),
            "aux": [torch.full((pad, hidden), 55.0, dtype=dtype) for _ in range(n_aux)],
        }

    def _causal_lm(self, fb, core_model, clear_hook):
        """The real DeepseekV4ForCausalLM.forward around the model, with a stub
        logits processor that returns what it was handed."""
        from sglang.srt.layers.logits_processor import LogitsMetadata
        from sglang.srt.plugins.hook_registry import HookType, _wrap_fn

        def logits_processor(
            input_ids, hidden, lm_head, metadata, aux, hidden_states_before_norm=None
        ):
            return SimpleNamespace(
                seen=(hidden, input_ids, _captures(aux) if aux is not None else []),
                hidden_states_token_indices=None,
            )

        lm = SimpleNamespace(
            vision=None,
            model=self.model,
            pp_group=SimpleNamespace(is_last_rank=True),
            capture_aux_hidden_states=self.model.dspark_layers_to_capture is not None,
            logits_processor=logits_processor,
            lm_head=None,
            config=self.model.config,
        )
        for name in (
            "prepare_language_model_inputs",
            "_postprocess_output",
            "_get_dspark_prefill_tail",
        ):
            setattr(
                lm,
                name,
                functools.partial(getattr(core_model.DeepseekV4ForCausalLM, name), lm),
            )
        head_forward = _wrap_fn(
            core_model.DeepseekV4ForCausalLM.forward, clear_hook, HookType.AROUND
        )

        def call():
            with patch.object(
                LogitsMetadata,
                "from_forward_batch",
                staticmethod(lambda fb: SimpleNamespace()),
            ):
                return head_forward(
                    lm, fb.input_ids, fb.positions, fb, self.embed[fb.input_ids]
                )

        return call


class _LayerSplitCase:
    mode = "full"  # "replay": the decoder-replay late-layer tail from LATE
    aux_layers = None
    window = False

    def setUp(self):
        from sglang_tpu.envs import envs as tpu_envs

        for ctx in (
            tpu_envs.SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS.override("chunk"),
            tpu_envs.SGLANG_TPU_DSV41_TAIL_AT_SOURCE.override(False),
        ):
            ctx.__enter__()
            self.addCleanup(ctx.__exit__, None, None, None)

    def _new(self):
        return _SplitRun(
            self, mode=self.mode, aux_layers=self.aux_layers, window=self.window
        )

    def _assert_equal(self, a, b, what):
        self.assertEqual(a.shape, b.shape, msg=what)
        self.assertEqual(a.dtype, b.dtype, msg=what)
        if not torch.equal(a, b):
            diff = (a.float() - b.float()).abs()
            rows = (
                torch.nonzero(diff.reshape(diff.shape[0], -1).amax(-1)).flatten()
                if diff.dim()
                else []
            )
            self.fail(
                f"{what}: max |delta| {diff.max().item():.4g}, {int((diff > 0).sum())} elements, rows {list(rows[:8])}"
            )

    def _check_cut(self, cut, buffers=False):
        uncut, split = self._new(), self._new()
        for name, chunk in STEPS:
            a = uncut.forward(chunk)
            b = split.forward(chunk, split=cut, buffers=buffers)
            self._assert_equal(a[0], b[0], f"{name} cut {cut}: hidden")
            self._assert_equal(a[1], b[1], f"{name} cut {cut}: pre-head")
            self.assertEqual(len(a[2]), len(self.aux_layers or ()))
            self.assertEqual(len(a[2]), len(b[2]))
            for layer, x, y in zip(self.aux_layers or (), a[2], b[2]):
                self._assert_equal(x, y, f"{name} cut {cut}: aux layer {layer}")
            if not buffers:
                carry = split.carries[-1]
                self.assertEqual(
                    set(carry), {"residual", "pre", "input_ids_global", "aux"}
                )
                self.assertEqual(
                    len(carry["aux"]), sum(1 for i in self.aux_layers or () if i < cut)
                )
            # The pool after every step, every tensor it holds.
            pa, pb = _pool_tensors(uncut.pool), _pool_tensors(split.pool)
            self.assertEqual(set(pa), set(pb))
            for key in pa:
                self._assert_equal(pa[key], pb[key], f"{name} cut {cut}: {key}")
        self.assertGreater(len(pa), 10)

    def test_split_before_first_engram(self):
        self._check_cut(ENGRAM_LAYERS[0])

    def test_split_at_late_layer_start(self):
        self._check_cut(ENGRAM_LAYERS[1])

    def test_split_through_buffers(self):
        """The TPU policy's form: the head writes fixed-size buffers, the tail
        reads this batch's rows of them."""
        self._check_cut(ENGRAM_LAYERS[0], buffers=True)
        self._check_cut(ENGRAM_LAYERS[1], buffers=True)

    def test_causal_lm_head_returns_carry_and_tail_matches(self):
        """Through the real DeepseekV4ForCausalLM.forward: the head call hands
        back the carry, the tail call's logits-processor inputs equal the uncut
        forward's."""
        uncut, split = self._new(), self._new()
        for name, chunk in STEPS[:2]:
            a = uncut.forward(chunk, causal_lm=True)
            b = split.forward(chunk, split=ENGRAM_LAYERS[0], causal_lm=True)
            self._assert_equal(a[0], b[0], f"{name}: logits-processor hidden")
            self._assert_equal(a[1], b[1], f"{name}: logits-processor ids")
            self.assertEqual(len(a[2]), len(b[2]))
            for x, y in zip(a[2], b[2]):
                self._assert_equal(x, y, f"{name}: logits-processor aux")


class TestLayerSplit(_LayerSplitCase, CustomTestCase):
    """No DSpark capture, no late-layer tail."""


class TestLayerSplitCapture(_LayerSplitCase, CustomTestCase):
    """DSpark captures before the cut (1), at it (2) and after it (6, 7)."""

    aux_layers = [1, 2, 6, 7]


class TestLayerSplitReplayCapture(_LayerSplitCase, CustomTestCase):
    """The decoder-replay late-layer tail from LATE (>= the cut), captures on."""

    mode = "replay"
    aux_layers = [1, 2, 6, 7]


class TestLayerSplitReplayCaptureRequestWindow(TestLayerSplitReplayCapture):
    window = True


class TestLayerSplitGuard(CustomTestCase):
    def setUp(self):
        self.run_ = _SplitRun(self, mode="replay", aux_layers=None)
        self.model = self.run_.model

    def _raises(self, split, exc=ValueError, *, forward=True):
        with self.assertRaises(exc):
            split_mod.check(self.model, split)
        if not forward:
            return
        # Wired into the layer loop: the split forward raises, leaving the model
        # as it was.
        before = (self.model.start_layer, self.model.end_layer)
        with self.assertRaises(exc):
            self.run_.forward(STEPS[0][1], split=split.layer, split_obj=split)
        self.assertEqual((self.model.start_layer, self.model.end_layer), before)
        self.assertIsNone(self.model.layer_split)

    def test_non_engram_layer(self):
        self.assertIsNone(self.model.layers[3].engram)
        self._raises(LayerSplit("head", 3))
        self._raises(LayerSplit("tail", 3, carry={}))

    def test_tail_without_carry(self):
        self._raises(LayerSplit("tail", ENGRAM_LAYERS[0]))

    def test_outside_the_stack_and_bad_phase(self):
        self.model.layers[0].__dict__["engram"] = self.model.layers[2].engram
        self._raises(LayerSplit("head", 0))
        self._raises(LayerSplit("middle", 2))

    def test_behind_the_late_layer_tail(self):
        self.assertEqual(self.model.late_layer_start, LATE)
        self.model.late_layer_start = 1
        self._raises(LayerSplit("head", ENGRAM_LAYERS[0]))

    def test_needs_pre_from_prev(self):
        self.model.hc_pre_from_prev_sublayer = False
        # Off that path the forward never reaches the layer-loop hook; the policy
        # checks before tracing (test_dsv41_split_policy).
        self._raises(
            LayerSplit("head", ENGRAM_LAYERS[0]), NotImplementedError, forward=False
        )

    def test_valid_splits_pass(self):
        for cut in ENGRAM_LAYERS:
            split_mod.check(self.model, LayerSplit("head", cut))
            split_mod.check(self.model, LayerSplit("tail", cut, carry={}))

    def _attrs(self):
        m = self.model
        return (
            m.start_layer,
            m.end_layer,
            m.decoder_replay_tail,
            m.dspark_layers_to_capture,
            m.layer_split,
        )

    def test_failures_mid_forward_leave_no_state(self):
        """A head whose carry store fails after the loop, and a tail whose layer
        raises mid-loop: the model's attributes and the stand-in are restored.
        A full-stack run (the replay fixture without captures fails core's
        tail-reader check whether split or not)."""
        self.run_ = _SplitRun(self, mode="full", aux_layers=None)
        self.model = self.run_.model
        before = self._attrs()
        cut = ENGRAM_LAYERS[0]
        bad = {
            "residual": torch.zeros(4, 1, 1, dtype=torch.float64),  # wrong shape/dtype
            "pre": torch.zeros(4, 1),
        }
        with self.assertRaises(ValueError):
            self.run_.forward(
                STEPS[0][1], split=cut, split_obj=LayerSplit("head", cut, buffers=bad)
            )
        self.assertEqual(self._attrs(), before)
        self.assertIsNone(split_mod._STAND_IN.get())
        layer = self.model.layers[cut + 1]
        with patch.object(
            type(layer), "forward_hc_pre_from_prev", side_effect=RuntimeError("boom")
        ):
            with self.assertRaises(Exception):  # noqa: B017 - any failure mid-loop
                self.run_.forward(
                    STEPS[0][1],
                    split=cut,
                    split_obj=LayerSplit(
                        "tail",
                        cut,
                        carry={
                            "residual": torch.zeros(1),
                            "pre": torch.zeros(1),
                            "input_ids_global": None,
                            "aux": [],
                        },
                    ),
                )
        self.assertEqual(self._attrs(), before)
        self.assertIsNone(split_mod._STAND_IN.get())

    def test_engram_before_the_cut(self):
        """The tail stands the carry in for layer ``cut - 1``: it must have no
        Engram."""
        self.model.layers[1].__dict__["engram"] = self.model.layers[2].engram
        self._raises(LayerSplit("head", ENGRAM_LAYERS[0]))


if __name__ == "__main__":
    unittest.main()
