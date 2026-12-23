# SPDX-License-Identifier: Apache-2.0
"""GLM LoopLM image prefill on TPU: EXTEND batches are embedded outside the
whole-model compiled forward (sglang_tpu/compilation/glm_loop_compile_policy.py)."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import contextlib
import functools
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from sglang.srt.managers import mm_schedule, mm_utils
from sglang.srt.managers.schedule_batch import (
    Modality,
    MultimodalDataItem,
    MultimodalInputs,
)
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.srt.models import glm5_next
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import mm_embed_tpu
from sglang_tpu.compilation import glm_loop_compile_policy as policy

_VOCAB, _HIDDEN = 32, 4


class _Batch(SimpleNamespace):
    def contains_mm_inputs(self):
        return any(m is not None for m in self.mm_inputs or ())


def _batch(mode, *, input_ids, mm_inputs=None):
    return _Batch(
        forward_mode=mode,
        input_ids=input_ids,
        input_embeds=None,
        mm_inputs=mm_inputs if mm_inputs is not None else [None],
        mm_input_embeds=None,
        mrope_positions=None,
        extend_prefix_lens_cpu=[0],
        extend_seq_lens_cpu=[input_ids.shape[0]],
        spec_algorithm=SpeculativeAlgorithm.from_string("NEXTN"),
    )


class _Model:
    """The outer GLM LoopLM wrapper as embed_extend_outside_graph sees it."""

    def __init__(self):
        torch.manual_seed(0)
        self.embed_tokens = torch.nn.Embedding(_VOCAB, _HIDDEN)

    def get_input_embeddings(self):
        return self.embed_tokens

    def get_image_feature(self, items):
        # The TPU ViT runner hands its merged rows back on the host.
        rows = sum(end - start + 1 for item in items for start, end in item.offsets)
        return torch.zeros((rows, _HIDDEN), dtype=self.embed_tokens.weight.dtype)


class _OpLog(TorchDispatchMode):
    """Every aten op with its tensor operands' dtype, shape and device."""

    def __init__(self):
        super().__init__()
        self.ops = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        operands = tuple(
            (t.dtype, tuple(t.shape), t.device.type)
            for t in tree_leaves((args, kwargs or {}))
            if isinstance(t, torch.Tensor)
        )
        self.ops.append((str(func), operands))
        return func(*args, **(kwargs or {}))


class TestEmbedExtendOutsideGraph(CustomTestCase):
    def setUp(self):
        self._ctx = contextlib.ExitStack()
        self._ctx.enter_context(get_context().override_server_args())
        self._ctx.enter_context(patch.object(mm_schedule, "embedding_cache", None))
        mm_schedule.init_mm_embedding_cache(1 << 20)
        self.model = _Model()

    def tearDown(self):
        self._ctx.close()

    def test_image_rows_reach_the_compiled_forward(self):
        """The merged rows must be what the language model sees: the wrapper
        forward takes runner embeds once mm_inputs are consumed, and the MTP
        draft gets its own copy of them."""
        ids = torch.tensor([3, 7, 9, 2])
        merged = torch.arange(16, dtype=torch.float32).reshape(4, _HIDDEN)
        batch = _batch(ForwardMode.EXTEND, input_ids=ids, mm_inputs=[SimpleNamespace()])
        routine = functools.partial(
            mm_utils.general_mm_embed_routine,
            mm_embedder=Mock(return_value=(merged.clone(), {})),
        )
        with patch.object(policy, "general_mm_embed_routine", routine):
            policy.embed_extend_outside_graph(self.model, batch)

        torch.testing.assert_close(batch.input_embeds, merged)
        self.assertIsNone(batch.mm_inputs)
        torch.testing.assert_close(batch.mm_input_embeds, merged)
        self.assertNotEqual(
            batch.mm_input_embeds.data_ptr(), batch.input_embeds.data_ptr()
        )

        language_model = Mock(return_value=torch.zeros(4, _HIDDEN))
        outer = SimpleNamespace(
            is_mrope_enabled=False,
            model=language_model,
            capture_aux_hidden_states=False,
            pp_group=SimpleNamespace(is_last_rank=False),
        )
        tp_context = SimpleNamespace(
            maybe_input_scattered=lambda _batch: contextlib.nullcontext()
        )
        with patch.object(glm5_next, "get_attn_tp_context", return_value=tp_context):
            glm5_next.Glm5NextForConditionalGeneration.forward(
                outer, ids, ids, batch, input_embeds=batch.input_embeds
            )
        self.assertIs(
            language_model.call_args.kwargs["input_embeds"], batch.input_embeds
        )

    def test_text_prefill_embeds_token_ids(self):
        # Text prefills take the same graph family, with no draft copy.
        ids = torch.tensor([1, 5, 8])
        batch = _batch(ForwardMode.EXTEND, input_ids=ids)
        policy.embed_extend_outside_graph(self.model, batch)
        torch.testing.assert_close(batch.input_embeds, self.model.embed_tokens(ids))
        self.assertIsNone(batch.mm_input_embeds)

    def test_decode_verify_and_prebuilt_embeds_untouched(self):
        # Decode / verify graphs take token ids; a warmup or input_embeds
        # request that already carries embeds keeps them.
        ids = torch.tensor([1, 2])
        for mode in (ForwardMode.DECODE, ForwardMode.TARGET_VERIFY, ForwardMode.IDLE):
            batch = _batch(mode, input_ids=ids)
            policy.embed_extend_outside_graph(self.model, batch)
            self.assertIsNone(batch.input_embeds, mode)
        prebuilt = torch.ones(2, _HIDDEN)
        batch = _batch(ForwardMode.EXTEND, input_ids=ids)
        batch.input_embeds = prebuilt
        policy.embed_extend_outside_graph(self.model, batch)
        self.assertIs(batch.input_embeds, prebuilt)

    def test_image_warmup_replays_the_serving_ops(self):
        """The warmup must issue an image prefill's eager ops in serving order
        with serving operands (a synthetic sequence warms other programs).

        Both take the TPU placement branch on any host, and each starts from an
        empty reused host-row buffer: whether the buffer already exists only
        changes host ops (its allocation or the reset of rows a previous batch
        wrote), never the ops that reach the device.
        """
        num_tokens, image_rows, pad_value = 16, 6, _VOCAB + 100

        def tpu_placement():
            stack = contextlib.ExitStack()
            stack.enter_context(patch.object(mm_utils, "_is_tpu", True))
            stack.enter_context(patch.object(mm_schedule, "_is_tpu", True))
            stack.enter_context(patch.dict(mm_embed_tpu._host_row_buffers, clear=True))
            return stack

        def batch():
            # Two requests at the bucket, as a padded serving batch arrives.
            fb = _batch(ForwardMode.EXTEND, input_ids=torch.ones(num_tokens).long())
            fb.extend_prefix_lens_cpu, fb.extend_seq_lens_cpu = [0, 0], [10, 6]
            fb.mm_inputs = [None, None]
            return fb

        serving = batch()
        serving.input_ids[:image_rows] = pad_value
        image = MultimodalDataItem(
            modality=Modality.IMAGE,
            hash=pad_value,
            pad_value=pad_value,
            offsets=[(0, image_rows - 1)],
        )
        serving.mm_inputs = [MultimodalInputs(mm_items=[image]), None]
        with tpu_placement(), _OpLog() as served:
            policy.embed_extend_outside_graph(self.model, serving)

        warmed = _OpLog()
        real_embed = policy.embed_extend_outside_graph

        def logged_embed(*args, **kwargs):
            with warmed:
                real_embed(*args, **kwargs)

        warmup = batch()
        with (
            tpu_placement(),
            patch.object(policy, "_WARMUP_IMAGE_TOKENS", image_rows),
            patch.object(policy, "embed_extend_outside_graph", logged_embed),
        ):
            policy.warm_image_prefill(self.model, warmup)

        self.assertIn("aten.index_put_.default", [op for op, _ in served.ops])
        self.assertEqual(warmed.ops, served.ops)
        torch.testing.assert_close(warmup.input_embeds, serving.input_embeds)


class TestExtendGraphFamily(CustomTestCase):
    def test_only_a_vision_target_compiles_extend_on_embeds(self):
        # The draft and a language-only target keep the token-id extend graphs;
        # a vision target warms only the embeds family serving will call.
        def variants(*, is_draft_worker, visual):
            runner = SimpleNamespace(
                is_draft_worker=is_draft_worker, model=SimpleNamespace(visual=visual)
            )
            compile_policy = policy.GlmLoopDecoderTpuCompilePolicy(model_runner=runner)
            return compile_policy._extend_serving_variants()

        self.assertEqual(
            variants(is_draft_worker=False, visual=object()), (policy._MM_EMBEDS,)
        )
        self.assertEqual(variants(is_draft_worker=False, visual=None), ("plain",))
        self.assertEqual(variants(is_draft_worker=True, visual=None), ("plain",))


class TestDraftEmbedsPadding(CustomTestCase):
    def test_mm_embeds_keep_the_target_hidden_rows(self):
        """TpuChainSpecWorker._extend_draft asserts the merged rows the draft
        reads have as many rows as the target hidden; the shim's trim of
        mm_input_embeds (keeps_padded_mm_embeds) must follow finalize's rule."""
        from sglang_tpu.compilation import spec_decode_compile_policy as spec_policy
        from sglang_tpu.compilation.compiled_forward_shim import (
            _REAL_B_KEY,
            _REAL_Q_KEY,
        )

        padded_rows, real_rows = 16, 11
        host_padded = lambda info: info == "host_padded"  # noqa: E731
        compile_policy = policy.GlmLoopDecoderTpuCompilePolicy(
            model_runner=SimpleNamespace(
                is_draft_worker=False, model=SimpleNamespace(visual=object())
            )
        )
        for sampling_info in ("host_padded", "device", None):
            for mode in (ForwardMode.EXTEND, ForwardMode.TARGET_VERIFY):
                batch = SimpleNamespace(
                    forward_mode=mode,
                    sampling_info=sampling_info,
                    capture_hidden_mode=SimpleNamespace(is_last=lambda: False),
                    spec_info=None,
                    **{_REAL_Q_KEY: real_rows, _REAL_B_KEY: 1},
                )
                outputs = SimpleNamespace(
                    next_token_logits=None,
                    next_draft_tokens=None,
                    hidden_states=torch.zeros(padded_rows, _HIDDEN),
                )
                with (
                    patch.object(spec_policy, "is_host_padded", host_padded),
                    patch.object(policy, "is_host_padded", host_padded),
                    patch.object(spec_policy, "_restore_forward_batch_inputs"),
                ):
                    spec_policy.BaseSpecDecodeCompilePolicyMixin.finalize_forward_batch(
                        compile_policy, outputs, batch
                    )
                    mm_rows = (
                        padded_rows
                        if compile_policy.keeps_padded_mm_embeds(batch)
                        else real_rows
                    )
                self.assertEqual(
                    mm_rows, outputs.hidden_states.shape[0], (sampling_info, mode)
                )


if __name__ == "__main__":
    unittest.main()
