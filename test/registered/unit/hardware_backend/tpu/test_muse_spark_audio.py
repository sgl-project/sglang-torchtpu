# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Muse Spark TPU waveform audio tower and processor wiring."""

from __future__ import annotations

import asyncio
import random
import re
import sys
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

import pytest
import torch
from PIL import Image
from torch import nn

from sglang.srt.configs.muse_spark import MuseSparkAudioConfig
from sglang.srt.layers.muse_spark.muse_spark_audio import (
    AudioEncoder as UpstreamAudioEncoder,
)
from sglang.srt.multimodal.modality import Modality
from sglang.srt.multimodal.processors.base_processor import MultimodalSpecialTokens
from sglang.srt.utils import next_power_of_2
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.mm_embedding import PaddedEmbedding
from sglang_tpu.models.muse_spark import _rms_normalize
from sglang_tpu.models.muse_spark_audio import (
    AudioEncoder,
    audio_bucket_tokens,
    max_batch_rows,
    reachable_audio_shapes,
)
from sglang_tpu.models.muse_spark_omni import MuseSparkForConditionalGeneration as Omni
from sglang_tpu.models.muse_spark_omni import (
    _AudioWeightLoader,
)
from sglang_tpu.multimodal.muse_spark_processor import (
    AUDIO_SAMPLE_RATE,
    AUDIO_SAMPLES_PER_TOKEN,
    MAX_AUDIO_SECONDS,
    MuseSpark1xOmniMultimodalProcessor,
    PreprocessConfig,
    _optional_token_id,
    _token_id,
    preprocess_audio,
)

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_PATCH_SIZES = (2, 3)
_PATCH_SIZE = 6
_OUT_HIDDEN = 8


def _small_audio_config(*, out_hidden_size: int = _OUT_HIDDEN) -> MuseSparkAudioConfig:
    return MuseSparkAudioConfig(
        conv_kernel_size=3,
        depths=[2, 2],
        hidden_act="gelu",
        hidden_sizes=[4, 8],
        mlp_ratio=2.0,
        num_hidden_layers=2,
        out_hidden_size=out_hidden_size,
        patch_sizes=list(_PATCH_SIZES),
        rms_norm_eps=1e-6,
    )


def _seeded_encoder(out_hidden_size: int = _OUT_HIDDEN) -> AudioEncoder:
    encoder = AudioEncoder(_small_audio_config(out_hidden_size=out_hidden_size)).eval()
    generator = torch.Generator().manual_seed(5)
    with torch.no_grad():
        for param in encoder.parameters():
            param.normal_(0.0, 0.3, generator=generator)
    return encoder


def _waveforms(*lengths: int) -> list[torch.Tensor]:
    generator = torch.Generator().manual_seed(11)
    return [torch.randn(n, generator=generator) for n in lengths]


def _forward_shapes(
    token_counts: list[int], max_batch_tokens: int
) -> set[tuple[int, int]]:
    sizes: dict[int, int] = {}
    for count in token_counts:
        bucket = audio_bucket_tokens(count, max_batch_tokens)
        sizes[bucket] = sizes.get(bucket, 0) + 1
    shapes: set[tuple[int, int]] = set()
    for bucket, n in sizes.items():
        rows = max_batch_rows(bucket, max_batch_tokens)
        if n >= rows:
            shapes.add((bucket, rows))
        if n % rows:
            shapes.add((bucket, next_power_of_2(n % rows)))
    return shapes


def _requests(max_tokens: int, max_items: int, max_step_tokens: int, seed: int):
    rng = random.Random(seed)
    for _ in range(100):
        counts: list[int] = []
        for _ in range(rng.randint(1, max_items)):
            room = min(max_tokens, max_step_tokens - sum(counts))
            if room < 1:
                break
            counts.append(rng.randint(1, room))
        yield counts


class _FakeTokenizer:
    """Minimal deterministic tokenizer supporting optional soft-audio delimiters."""

    _SPLIT_RE = re.compile(r"(<\|[^|]*\|>|<image>|<video>|<audio>|\s+)")

    def __init__(self, *, with_audio_delimiters: bool) -> None:
        vocab = [
            "<|image_start|>",
            "<|image_end|>",
            "<|patch|>",
            "<|vid_start|>",
            "<|vid_end|>",
            "<|vid_frame_separator|>",
            "<|video|>",
            "<|audio|>",
            "<image>",
            "<video>",
            "<audio>",
        ]
        if with_audio_delimiters:
            vocab.extend(["<|soft_audio_start|>", "<|soft_audio_end|>"])
        self._to_id = {tok: idx + 100 for idx, tok in enumerate(vocab)}
        self._to_tok = {idx: tok for tok, idx in self._to_id.items()}
        self._next_id = 500
        self.unk_token_id = 0

    def convert_tokens_to_ids(self, token: str) -> int | None:
        return self._to_id.get(token)

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids: list[int] = []
        for piece in self._SPLIT_RE.split(text):
            if not piece:
                continue
            if piece in self._to_id:
                ids.append(self._to_id[piece])
                continue
            if piece.startswith("<|") and piece.endswith("|>"):
                # Split unknown special markers into multiple tokens so _token_id rejects them.
                ids.extend([self._intern(piece[:2]), self._intern(piece[2:])])
                continue
            ids.append(self._intern(piece))
        return ids

    def decode(self, ids: list[int]) -> str:
        return "".join(self._to_tok[i] for i in ids)

    def _intern(self, piece: str) -> int:
        if piece not in self._to_id:
            self._to_id[piece] = self._next_id
            self._to_tok[self._next_id] = piece
            self._next_id += 1
        return self._to_id[piece]


def _make_processor(
    *, with_audio_delimiters: bool, samples_per_token: int = _PATCH_SIZE
) -> MuseSpark1xOmniMultimodalProcessor:
    tokenizer = _FakeTokenizer(with_audio_delimiters=with_audio_delimiters)
    processor = MuseSpark1xOmniMultimodalProcessor.__new__(
        MuseSpark1xOmniMultimodalProcessor
    )
    processor._tokenizer = tokenizer
    processor.server_args = SimpleNamespace(base_gpu_id=0)
    processor.audio_samples_per_token = samples_per_token
    processor.preprocess_config = PreprocessConfig(use_rust_resize=False)
    processor.mm_preprocess_cache = SimpleNamespace(enabled=False)
    processor.io_executor = None
    processor.image_start_id = _token_id(tokenizer, "<|image_start|>")
    processor.image_end_id = _token_id(tokenizer, "<|image_end|>")
    processor.patch_id = _token_id(tokenizer, "<|patch|>")
    processor.video_start_id = _token_id(tokenizer, "<|vid_start|>")
    processor.video_end_id = _token_id(tokenizer, "<|vid_end|>")
    processor.video_separator_id = _token_id(tokenizer, "<|vid_frame_separator|>")
    processor.video_id = _token_id(tokenizer, "<|video|>")
    processor.audio_id = _token_id(tokenizer, "<|audio|>")
    processor.audio_start_id = _optional_token_id(tokenizer, "<|soft_audio_start|>")
    processor.audio_end_id = _optional_token_id(tokenizer, "<|soft_audio_end|>")
    processor.audio_supported = (
        processor.audio_start_id is not None and processor.audio_end_id is not None
    )
    processor.mm_tokens = MultimodalSpecialTokens(
        image_token="<image>",
        video_token="<video>",
        audio_token="<audio>",
    )
    processor.image_placeholder_ids = tokenizer.encode("<image>")
    processor.video_placeholder_ids = tokenizer.encode("<video>")
    processor.audio_placeholder_ids = tokenizer.encode("<audio>")
    return processor


@pytest.mark.parametrize(
    ("num_tokens", "max_bucket", "expected"),
    [
        (1, None, 16),
        (16, None, 16),
        (17, None, 32),
        (33, None, 64),
        (513, None, 1024),
        (17, 40, 32),
        (35, 40, 40),
        (50, 40, 50),
    ],
)
def test_audio_bucket_tokens_rounds_up_within_cap(num_tokens, max_bucket, expected):
    assert audio_bucket_tokens(num_tokens, max_bucket) == expected


@pytest.mark.parametrize(
    ("max_tokens", "max_items", "budget"),
    [(100, 8, 200), (200, 8, 200), (600, 64, 76800)],
)
def test_reachable_audio_shapes_cover_every_request_within_budget(
    max_tokens, max_items, budget
):
    shapes = set(reachable_audio_shapes(max_tokens, max_items, budget))
    assert max(bucket * batch for bucket, batch in shapes if batch > 1) <= min(
        budget, 4096
    )
    for counts in _requests(max_tokens, max_items, budget, seed=0):
        assert _forward_shapes(counts, budget) <= shapes, counts


@torch.no_grad()
def test_bucketed_forward_matches_upstream_and_preserves_order():
    encoder = _seeded_encoder()
    wavs = _waveforms(200, 1, 6, 7, 95, 96, 97)
    expected = UpstreamAudioEncoder.forward(encoder, wavs)
    shapes: list[tuple[int, ...]] = []
    encode = encoder._encode

    def record(x: torch.Tensor) -> torch.Tensor:
        shapes.append(tuple(x.shape))
        return encode(x)

    encoder._encode = record
    actual = encoder(wavs)

    assert len(actual) == len(expected)
    for got, want in zip(actual, expected, strict=True):
        assert got.shape == want.shape
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)
    # 5 waveforms in 16-token bucket pad to batch 8; 32- and 64-token buckets run at batch 1.
    assert sorted(shapes) == [
        (1, 32 * _PATCH_SIZE, 1),
        (1, 64 * _PATCH_SIZE, 1),
        (8, 16 * _PATCH_SIZE, 1),
    ]


@torch.no_grad()
def test_bucketed_forward_splits_budget_and_applies_post_before_slicing():
    encoder = _seeded_encoder()
    wavs = _waveforms(*range(5, 96, 10))
    eps = 1e-5
    post = lambda x: _rms_normalize(x, eps).to(x.dtype)
    expected = [post(out) for out in UpstreamAudioEncoder.forward(encoder, wavs)]
    shapes: list[tuple[int, ...]] = []
    encode = encoder._encode

    def record(x: torch.Tensor) -> torch.Tensor:
        shapes.append(tuple(x.shape))
        return encode(x)

    encoder._encode = record
    actual = encoder(wavs, post=post, max_batch_tokens=64)

    assert shapes == [(4, 16 * _PATCH_SIZE, 1)] * 2 + [(2, 16 * _PATCH_SIZE, 1)]
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=1e-5, atol=1e-5)


def test_audio_encoder_rejects_empty_waveform():
    encoder = _seeded_encoder()
    with pytest.raises(ValueError, match="empty waveform"):
        encoder([torch.empty(0)])


def test_audio_weight_loader_completeness_and_vision_only_fallback():
    model = nn.Module()
    model.model = nn.Module()
    model.model.audio_tower = AudioEncoder(_small_audio_config())
    source = _seeded_encoder()
    audio_tensors = [
        (f"model.audio_tower.{name}", param.detach().clone())
        for name, param in source.named_parameters()
    ]
    text_tensor = ("model.language_model.norm.weight", torch.ones(4))

    # Vision-only checkpoint: zero audio weights returns False instead of raising.
    empty_loader = _AudioWeightLoader(model)
    assert [n for n, _ in empty_loader.filter_text([text_tensor])] == [text_tensor[0]]
    assert empty_loader.finish() is False

    # Partial audio checkpoint must fail loudly.
    partial_loader = _AudioWeightLoader(model)
    list(partial_loader.filter_text(audio_tensors[:-1]))
    with pytest.raises(ValueError, match="Missing Muse Spark audio weights"):
        partial_loader.finish()

    # Unknown audio key must fail loudly.
    bad_loader = _AudioWeightLoader(model)
    with pytest.raises(ValueError, match="Unexpected Muse Spark audio weight"):
        list(
            bad_loader.filter_text([("model.audio_tower.bogus.weight", torch.ones(1))])
        )

    # Complete audio checkpoint loads every weight and yields only non-audio tensors.
    full_loader = _AudioWeightLoader(model)
    remaining = list(full_loader.filter_text([text_tensor, *audio_tensors]))
    assert [n for n, _ in remaining] == [text_tensor[0]]
    assert full_loader.finish() is True
    for (name, got), (_, want) in zip(
        model.model.audio_tower.named_parameters(),
        source.named_parameters(),
        strict=True,
    ):
        torch.testing.assert_close(got, want, msg=name)


def test_omni_load_weights_disables_audio_tower_when_checkpoint_omits_audio():
    model = Omni.__new__(Omni)
    nn.Module.__init__(model)
    model.vision_enabled = True
    model.audio_enabled = True
    model.text_config = SimpleNamespace(hidden_size=_OUT_HIDDEN, rms_norm_eps=1e-5)
    model.model = nn.Module()
    model.model.vision_projection = nn.Linear(4, _OUT_HIDDEN, bias=False)
    model.model.audio_tower = AudioEncoder(_small_audio_config())

    vision_weight = ("model.vision_projection.weight", torch.ones(_OUT_HIDDEN, 4))
    text_weight = ("model.language_model.norm.weight", torch.ones(4))
    seen_by_text: list[str] = []

    def fake_text_load(self, weights):
        seen_by_text.extend(name for name, _ in weights)

    with patch(
        "sglang_tpu.models.muse_spark_omni.TextModel.load_weights", fake_text_load
    ):
        model.load_weights([vision_weight, text_weight])

    assert seen_by_text == [text_weight[0]]
    assert model.audio_enabled is False
    assert model.model.audio_tower is None
    with pytest.raises(RuntimeError, match="audio tower is not loaded"):
        model.get_audio_feature([SimpleNamespace(feature=torch.ones(6))])


@torch.no_grad()
def test_omni_get_audio_feature_applies_text_norm_and_returns_padded_embedding():
    encoder = _seeded_encoder()
    model = Omni.__new__(Omni)
    nn.Module.__init__(model)
    model.audio_enabled = True
    model.text_config = SimpleNamespace(hidden_size=_OUT_HIDDEN, rms_norm_eps=1e-5)
    model.model = nn.Module()
    model.model.audio_tower = encoder

    wavs = _waveforms(20, 5, 12)
    items = [SimpleNamespace(feature=w) for w in wavs]
    expected = torch.cat(
        [
            _rms_normalize(out, 1e-5).to(out.dtype)
            for out in UpstreamAudioEncoder.forward(encoder, wavs)
        ],
        dim=0,
    )

    with patch(
        "sglang_tpu.models.muse_spark_omni.get_parallel",
        return_value=SimpleNamespace(attn_tp_size=1, attn_tp_rank=0),
    ):
        embedding = model.get_audio_feature(items)

    assert isinstance(embedding, PaddedEmbedding)
    assert embedding.shape == expected.shape
    torch.testing.assert_close(
        embedding.spans[0].buffer, expected, rtol=1e-5, atol=1e-5
    )

    with pytest.raises(ValueError, match="non-empty 1D waveform"):
        model.get_audio_feature([SimpleNamespace(feature=torch.zeros(2, 6))])
    with pytest.raises(ValueError, match="non-empty 1D waveform"):
        model.get_audio_feature([SimpleNamespace(feature=torch.empty(0))])


def test_omni_forward_registers_audio_modality():
    model = Omni.__new__(Omni)
    nn.Module.__init__(model)
    model.vision_enabled = True
    model.language_model = nn.Identity()
    batch = SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_decode=lambda: False, is_target_verify=lambda: False
        )
    )
    captured: dict = {}

    def fake_routine(input_ids, forward_batch, *, data_embedding_funcs, **kwargs):
        captured["modalities"] = set(data_embedding_funcs)
        return "embedded"

    with patch(
        "sglang_tpu.models.muse_spark_omni.mm_utils.general_mm_embed_routine",
        fake_routine,
    ):
        result = model(torch.tensor([1, 2]), torch.tensor([0, 1]), batch)

    assert result == "embedded"
    assert captured["modalities"] == {Modality.IMAGE, Modality.VIDEO, Modality.AUDIO}


def test_preprocess_audio_token_count_stereo_empty_and_duration_cap():
    # Stereo [2, T] averages across channel dim and rounds token count up.
    stereo = torch.stack([torch.zeros(1921), torch.full((1921,), 2.0)])
    mono, tokens = preprocess_audio(stereo, AUDIO_SAMPLES_PER_TOKEN)
    assert mono.shape == (1921,)
    assert tokens == 2
    torch.testing.assert_close(mono, torch.ones(1921))

    # Exact cap boundary (600 s = 7,500 tokens) passes; one sample over fails.
    max_samples = MAX_AUDIO_SECONDS * AUDIO_SAMPLE_RATE
    _, cap_tokens = preprocess_audio(torch.zeros(max_samples), AUDIO_SAMPLES_PER_TOKEN)
    assert cap_tokens == 7500
    with pytest.raises(ValueError, match="exceeding the 7500-token"):
        preprocess_audio(torch.zeros(max_samples + 1), AUDIO_SAMPLES_PER_TOKEN)

    with pytest.raises(ValueError, match="empty audio"):
        preprocess_audio(torch.empty(0), AUDIO_SAMPLES_PER_TOKEN)


@pytest.mark.parametrize("mode", ["text", "hf_marker", "pretokenized"])
def test_processor_audio_with_delimiters_expands_spans(mode):
    processor = _make_processor(with_audio_delimiters=True, samples_per_token=6)
    wav = torch.arange(13, dtype=torch.float32)  # ceil(13 / 6) == 3 tokens
    loaded = SimpleNamespace(
        input_text="listen <audio> now", images=[], videos=[], audios=[wav]
    )
    processor.load_mm_data = AsyncMock(return_value=loaded)
    processor.fast_load_mm_data = AsyncMock(return_value=loaded)
    processor.validate_mm_data = lambda **kwargs: None

    if mode == "text":
        output = asyncio.run(
            processor.process_mm_data_async(
                audio_data=[wav], input_text="listen <audio> now"
            )
        )
    elif mode == "hf_marker":
        output = asyncio.run(
            processor.process_mm_data_async(
                audio_data=[wav], input_text="listen <|audio|> now"
            )
        )
    else:
        pretok_ids = processor._tokenizer.encode("listen <audio> now")
        output = asyncio.run(
            processor.process_mm_data_async(
                audio_data=[wav],
                request_obj=SimpleNamespace(input_ids=pretok_ids),
            )
        )

    assert output is not None
    assert len(output.mm_items) == 1
    item = output.mm_items[0]
    assert item.modality == Modality.AUDIO
    assert item.feature.shape == (13,)
    start, end = item.offsets[0]
    assert end - start + 1 == 3
    assert output.input_ids[start - 1] == processor.audio_start_id
    assert output.input_ids[start : end + 1] == [processor.audio_id] * 3
    assert output.input_ids[end + 1] == processor.audio_end_id
    assert output.audio_token_id == processor.audio_id
    assert output.audio_start_id == processor.audio_start_id
    assert output.audio_end_id == processor.audio_end_id


def test_processor_missing_soft_audio_delimiters_blocks_audio_preserves_image():
    processor = _make_processor(with_audio_delimiters=False, samples_per_token=6)
    assert processor.audio_supported is False
    assert processor.audio_start_id is None
    assert processor.audio_end_id is None

    # Audio input fails immediately with actionable error naming the missing delimiters.
    with pytest.raises(
        ValueError, match=r"<\|soft_audio_start\|>/<\|soft_audio_end\|>"
    ):
        asyncio.run(
            processor.process_mm_data_async(
                audio_data=[torch.ones(6)], input_text="listen <audio>"
            )
        )

    # Disaggregated get_mm_data path rejects audio consistently.
    with pytest.raises(
        ValueError, match=r"<\|soft_audio_start\|>/<\|soft_audio_end\|>"
    ):
        processor.get_mm_data(
            "listen <audio>",
            {Modality.AUDIO: torch.zeros(2, 8)},
            audio_feature_lens=[2],
        )

    # Image processing on the exact same processor continues to work.
    img = Image.new("RGB", (56, 56), (128, 64, 32))
    loaded = SimpleNamespace(
        input_text="see <image>", images=[img], videos=[], audios=[]
    )
    processor.load_mm_data = AsyncMock(return_value=loaded)
    output = asyncio.run(
        processor.process_mm_data_async(image_data=[img], input_text="see <image>")
    )
    assert output is not None
    assert len(output.mm_items) == 1
    assert output.mm_items[0].modality == Modality.IMAGE


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
