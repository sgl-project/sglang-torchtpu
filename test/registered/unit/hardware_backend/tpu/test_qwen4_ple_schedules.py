"""The Qwen4-Exp PLE layer gives one result however a sequence is scheduled.

Drives the real PLE layer, its short-conv and N-gram pools and the commit
through the TPU batch layout (bucket-padded tokens and rows) over chunked
prefill, prefill then decode, and a batch of two requests, against core's
one-shot prefill. Any state carried wrongly across forwards shows up as a
row mismatch. Pure CPU, fake router and backend.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")

import functools
import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
from sglang.srt.mem_cache.ple_state_pool import NGramPool, ShortConvPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import qwen4_exp
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hooks.qwen4_ngram_shift import shift_right_ignore_eos
from sglang_tpu.hooks.qwen4_ple_batch import prepare_ple_batch

VOCAB, EOS, NGRAM, HEADS_PER_NGRAM = 1000, 7, 3, 2
HIDDEN, HC, EMBED, KERNEL = 8, 4, 16, 4
CHANNELS = HIDDEN * HC
LAYER_ID, NUM_SLOTS, TOKEN_BUCKET, ROW_BUCKET = 1, 8, 256, 4


class _Linear(nn.Linear):
    def forward(self, x):
        return super().forward(x), None


class _Embedding(nn.Embedding):
    def __init__(self, rows, dim):
        super().__init__(rows, dim)
        self.register_buffer("weight_scale", torch.ones(1))


def _ple_layer(generator):
    embedding = qwen4_exp.Qwen4ExpNGramEmbedding.__new__(
        qwen4_exp.Qwen4ExpNGramEmbedding
    )
    nn.Module.__init__(embedding)
    embedding.config = SimpleNamespace()
    embedding.ngram_size, embedding.heads_per_ngram = NGRAM, HEADS_PER_NGRAM
    embedding.ngram_heads = (NGRAM - 1) * HEADS_PER_NGRAM
    embedding.ple_layer_index, embedding.unigram_vocab_size = 0, VOCAB
    embedding.ngram_vocab_size_base, embedding.eos_token_id = 50, EOS
    embedding.enable_ple_fusion = embedding.gather_dp_tokens = False
    sizes, offsets, total = embedding._build_head_vocab_and_offsets()
    embedding.layer_multipliers = embedding._build_layer_multipliers(NGRAM)
    embedding.ngram_heads_vocab_sizes = torch.tensor(sizes)
    embedding.ngram_heads_offsets = torch.tensor(offsets)
    embedding.ngram_embedding = _Embedding(total, EMBED // embedding.ngram_heads)

    layer = qwen4_exp.Qwen4ExpPLELayer.__new__(qwen4_exp.Qwen4ExpPLELayer)
    nn.Module.__init__(layer)
    layer.layer_id, layer.hidden_size, layer.hc_count = LAYER_ID, HIDDEN, HC
    layer.ple_embedding = embedding
    layer.short_conv_dilation = NGRAM
    layer.short_conv_state_len = (KERNEL - 1) * NGRAM
    layer.conv_channels = CHANNELS
    layer.key_proj = _Linear(EMBED, CHANNELS, bias=False)
    layer.value_proj = _Linear(EMBED, HIDDEN, bias=False)
    for name in ("norm_key", "norm_query", "norm_conv"):
        setattr(
            layer, name, qwen4_exp.Qwen4ExpPLEGroupedNorm(CHANNELS, group_size=HIDDEN)
        )
    layer.conv1d = nn.Conv1d(
        CHANNELS, CHANNELS, KERNEL, groups=CHANNELS, dilation=NGRAM, bias=False
    )
    layer._prefetch_stream, layer._prefetch_state = None, None
    with torch.no_grad():
        for param in layer.parameters():
            param.copy_(torch.randn(param.shape, generator=generator) * 0.5)
    return layer


class TestQwen4PLESchedules(CustomTestCase):
    def setUp(self):
        self.generator = torch.Generator().manual_seed(0)
        self.layer = _ple_layer(self.generator)
        self.conv = ShortConvPool(
            size=NUM_SLOTS,
            state_shape=(CHANNELS, (KERNEL - 1) * NGRAM),
            layer_ids=[LAYER_ID],
            dtype=torch.float32,
            device="cpu",
        )
        self.ngram = NGramPool(
            size=NUM_SLOTS, context_len=NGRAM - 1, eos_token_id=EOS, device="cpu"
        )
        # A previous occupant's state in every slot; requests reset theirs.
        self.conv.conv_state.normal_(generator=self.generator)
        self.ngram.context.random_(0, VOCAB, generator=self.generator)
        self.slots = None
        router = SimpleNamespace(
            read=lambda layer_id, part: SimpleNamespace(
                view=self.conv, view_layer_id=layer_id
            ),
            wait_for_part=lambda part: None,
            part_view=lambda part: self.ngram,
        )
        backend = SimpleNamespace(
            forward_state_slots=lambda n, track: ForwardStateSlots(self.slots[:n]),
            linear_attn_backend=SimpleNamespace(state_tracking_indices=None),
        )
        req_pool = SimpleNamespace(ple_window_cache=None, size=NUM_SLOTS)
        for target, value in (
            ("get_token_to_kv_pool", lambda: SimpleNamespace(layer_router=router)),
            ("get_req_to_token_pool", lambda: req_pool),
            ("get_attn_backend", lambda: backend),
        ):
            patcher = mock.patch.object(qwen4_exp, target, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        for patcher in (
            mock.patch.object(qwen4_exp.layernorm_sp, "runs_sp", return_value=False),
            mock.patch.object(
                qwen4_exp.Qwen4ExpNGramEmbedding,
                "_shift_right_ignore_eos",
                shift_right_ignore_eos,
            ),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)

    def _request(self, length):
        ids = torch.randint(0, VOCAB, (length,), generator=self.generator)
        ids[::13] = EOS
        return ids, torch.randn(length, CHANNELS, generator=self.generator)

    def _reset(self, slots):
        rows = torch.tensor(slots)
        self.conv.reset_slots(rows)
        self.ngram.reset_slots(rows)

    def _forward(self, decode, parts, slots, *, tpu):
        """One forward over [(ids, hidden)] per request; each request's output rows."""
        lens = [ids.shape[0] for ids, _ in parts]
        real = sum(lens)
        rows = ROW_BUCKET if tpu else len(lens)
        tokens = (rows if decode else TOKEN_BUCKET) if tpu else real
        self.slots = torch.tensor(slots + [-1] * (rows - len(slots)), dtype=torch.int32)
        all_lens = lens + [0] * (rows - len(lens))
        out_cache_loc = torch.zeros(tokens, dtype=torch.long)
        out_cache_loc[:real] = torch.arange(1, real + 1)
        batch = SimpleNamespace(
            forward_mode=ForwardMode.DECODE if decode else ForwardMode.EXTEND,
            _original_forward_mode=None,
            tbo_parent_token_range=None,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            spec_info=None,
            extend_seq_lens=None
            if decode
            else torch.tensor(all_lens, dtype=torch.int32),
            extend_seq_lens_cpu=None if decode else all_lens,
            global_num_token_non_padded_cpu=real,
            out_cache_loc=out_cache_loc,
            mamba_track_indices=None,
            mamba_track_mask=None,
        )
        ids = torch.zeros(tokens, dtype=torch.long)
        ids[:real] = torch.cat([i for i, _ in parts])
        hidden = torch.zeros(tokens, CHANNELS)
        hidden[:real] = torch.cat([h for _, h in parts])
        core = qwen4_exp._prepare_ple_batch
        prepare = functools.partial(prepare_ple_batch, core) if tpu else core
        with torch.no_grad():
            ple = prepare(ids, batch, ngram_size=NGRAM, ngram_eos_token_id=EOS)
            out = self.layer(hidden, batch, ple)
            qwen4_exp._commit_ple_batch(ple, batch)
        return list(out[:real].split(lens))

    def _one_shot(self, ids, hidden, slot):
        self._reset([slot])
        return self._forward(False, [(ids, hidden)], [slot], tpu=False)[0]

    def _assert_rows(self, actual, expected):
        torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-5)

    def test_chunked_prefill(self):
        ids, hidden = self._request(200)
        expected = self._one_shot(ids, hidden, 1)
        for cuts in ([64], [1], [2], [7, 9], [64, 128, 192]):
            with self.subTest(cuts=cuts):
                self._reset([3])
                bounds = [0, *cuts, 200]
                chunks = [
                    self._forward(False, [(ids[a:b], hidden[a:b])], [3], tpu=True)[0]
                    for a, b in zip(bounds, bounds[1:])
                ]
                self._assert_rows(torch.cat(chunks), expected)

    def test_prefill_then_decode(self):
        ids, hidden = self._request(120)
        expected = self._one_shot(ids, hidden, 1)
        self._reset([4])
        rows = self._forward(False, [(ids[:110], hidden[:110])], [4], tpu=True)
        for t in range(110, 120):
            rows += self._forward(
                True, [(ids[t : t + 1], hidden[t : t + 1])], [4], tpu=True
            )
        self._assert_rows(torch.cat(rows), expected)

    def test_batched_chunks_and_decode(self):
        (ids_a, hid_a), (ids_b, hid_b) = self._request(150), self._request(90)
        expected_a = self._one_shot(ids_a, hid_a, 1)
        expected_b = self._one_shot(ids_b, hid_b, 2)
        self._reset([5, 6])
        out_a, out_b = [], []
        for (a0, a1), (b0, b1) in (((0, 60), (0, 30)), ((60, 146), (30, 86))):
            a, b = self._forward(
                False,
                [(ids_a[a0:a1], hid_a[a0:a1]), (ids_b[b0:b1], hid_b[b0:b1])],
                [5, 6],
                tpu=True,
            )
            out_a.append(a)
            out_b.append(b)
        for t in range(4):
            a, b = self._forward(
                True,
                [
                    (ids_a[146 + t : 147 + t], hid_a[146 + t : 147 + t]),
                    (ids_b[86 + t : 87 + t], hid_b[86 + t : 87 + t]),
                ],
                [5, 6],
                tpu=True,
            )
            out_a.append(a)
            out_b.append(b)
        self._assert_rows(torch.cat(out_a), expected_a)
        self._assert_rows(torch.cat(out_b), expected_b)


if __name__ == "__main__":
    unittest.main()
