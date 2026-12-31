"""A platform's multimodal embed policy decides how prefill encodes items and
places their embeddings; the base policy keeps core's single encoder call and
scatter. CPU-only, with a fake platform."""

import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

from sglang.srt.managers import mm_schedule, mm_utils
from sglang.srt.managers.req_types import MultimodalDataItem, MultimodalInputs
from sglang.srt.multimodal.embed_policy import (
    MultimodalEmbedPolicy,
    resolve_mm_embed_policy,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=8, suite="base-a-test-cpu")

VOCAB = 32
HIDDEN = 4
SEQ_LEN = 10
# Inclusive (start, end) offsets, as processors emit them.
OFFSETS = [(2, 4), (6, 7)]


class _OneItemPerCall(MultimodalEmbedPolicy):
    def encode_items(self, data_embedding_func, items):
        return torch.cat([data_embedding_func([item]) for item in items])


class _PlacesOnes(MultimodalEmbedPolicy):
    def place_embeddings(self, input_embeds, *, deepstack_shape, **kwargs):
        return torch.ones_like(input_embeds), None


class _FakePlatform(SRTPlatform):
    def get_mm_embed_policy_cls(self, *, default):
        return _OneItemPerCall


def _feature(item):
    start, end = item.offsets[0]
    return torch.full((end - start + 1, HIDDEN), float(item.hash % 97))


def _request():
    items = []
    input_ids = torch.randint(0, VOCAB, (SEQ_LEN,), generator=torch.Generator())
    for i, offset in enumerate(OFFSETS):
        item = MultimodalDataItem(
            modality=Modality.IMAGE, feature=torch.zeros(1), offsets=[offset]
        )
        item.set_hash(11 * i + 5)
        start, end = offset
        input_ids[start : end + 1] = torch.tensor(
            item.padding_sequence(end - start + 1)
        )
        items.append(item)
    return MultimodalInputs(mm_items=items), input_ids


class TestMultimodalEmbedPolicy(CustomTestCase):
    def setUp(self):
        # The embedding path reads the config namespaces and the attention-TP rank.
        self._server_args = get_context().override_server_args(tp_size=1)
        self._server_args.install()
        self._parallel = get_parallel().override(
            attn_tp_rank=0, attn_tp_size=1, tp_size=1
        )
        self._parallel.__enter__()
        mm_schedule.init_mm_embedding_cache(1 << 30)

    def tearDown(self):
        self._parallel.__exit__(None, None, None)
        self._server_args.restore()

    def _embed(self, policy):
        mm_inputs, input_ids = _request()
        encoder = Mock(
            side_effect=lambda items: torch.cat([_feature(i) for i in items])
        )
        embedding = nn.Embedding(VOCAB, HIDDEN)
        with patch.object(mm_schedule, "mm_embed_policy", policy):
            embeds, _ = mm_utils.embed_mm_inputs(
                mm_inputs_list=[mm_inputs],
                extend_prefix_lens=[0],
                extend_seq_lens=[SEQ_LEN],
                input_ids=input_ids.clone(),
                input_embedding=embedding,
                data_embedding_func_mapping={Modality.IMAGE: encoder},
            )
        expected = embedding(input_ids.clamp(0, VOCAB - 1)).detach().clone()
        for item in mm_inputs.mm_items:
            start, end = item.offsets[0]
            expected[start : end + 1] = _feature(item)
        return embeds, expected, encoder

    def test_platform_picks_the_policy_class(self):
        self.assertIs(
            SRTPlatform().get_mm_embed_policy_cls(default=MultimodalEmbedPolicy),
            MultimodalEmbedPolicy,
        )
        with patch("sglang.srt.platforms.current_platform", _FakePlatform()):
            self.assertIs(type(resolve_mm_embed_policy()), _OneItemPerCall)

    def test_base_policy_keeps_one_encoder_call_and_core_scatter(self):
        embeds, expected, encoder = self._embed(MultimodalEmbedPolicy())
        self.assertEqual(encoder.call_count, 1)
        self.assertTrue(torch.equal(embeds, expected))

    def test_policy_encode_items_runs_the_encoder(self):
        embeds, expected, encoder = self._embed(_OneItemPerCall())
        self.assertEqual(encoder.call_count, len(OFFSETS))
        self.assertTrue(torch.equal(embeds, expected))

    def test_policy_place_embeddings_replaces_core_scatter(self):
        embeds, expected, _ = self._embed(_PlacesOnes())
        self.assertTrue(torch.equal(embeds, torch.ones_like(expected)))

    def test_tpu_policy_on_device_flag_places_embeddings_via_masked_scatter(self):
        from sglang.srt.environ import envs
        from sglang_tpu.mm_embed_policy import TpuMultimodalEmbedPolicy

        policy = TpuMultimodalEmbedPolicy()
        with (
            envs.SGLANG_TPU_MM_EMBED_ON_DEVICE.override(True),
            patch.object(
                mm_utils,
                "_scatter_mm_embedding",
                side_effect=AssertionError("core scatter must not run"),
            ),
        ):
            # Test place_embeddings directly (encode_items needs TPU compile policy).
            mm_inputs, input_ids = _request()
            embedding = nn.Embedding(VOCAB, HIDDEN)
            base_embeds = embedding(input_ids.clamp(0, VOCAB - 1)).detach().clone()
            mask = torch.zeros((SEQ_LEN, 1), dtype=torch.bool)
            src_rows = []
            for item in mm_inputs.mm_items:
                start, end = item.offsets[0]
                mask[start : end + 1] = True
                src_rows.append(_feature(item))
            src = torch.cat(src_rows, dim=0)
            deepstack_src = torch.full((src.shape[0], HIDDEN * 2), 7.0)

            placed = policy.place_embeddings(
                base_embeds.clone(),
                deepstack_shape=torch.Size((SEQ_LEN, HIDDEN * 2)),
                modalities=[Modality.IMAGE],
                embeddings=[src],
                masks=[mask],
                deepstack_embeddings=[deepstack_src],
                use_deepstack={Modality.IMAGE: True},
            )
            self.assertIsNotNone(placed)
            out_embeds, out_deepstack = placed
            expected = base_embeds.clone()
            expected.masked_scatter_(mask.expand_as(expected), src.to(expected.dtype))
            self.assertTrue(torch.equal(out_embeds, expected))
            expected_ds = torch.zeros((SEQ_LEN, HIDDEN * 2), dtype=expected.dtype)
            expected_ds.masked_scatter_(
                mask.expand_as(expected_ds), deepstack_src.to(expected.dtype)
            )
            self.assertTrue(torch.equal(out_deepstack, expected_ds))


if __name__ == "__main__":
    unittest.main()
