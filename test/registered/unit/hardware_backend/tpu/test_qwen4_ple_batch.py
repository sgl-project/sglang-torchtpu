"""The TPU PLE batch layout matches Qwen4-Exp's on every real token.

The TPU layout takes its shapes from the token and batch buckets only, so a
compiled graph serves every batch of its bucket; core's takes them from host
fields and is the reference for the real tokens. Pure CPU, fake pools.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.layers.attention.mamba.mamba2_metadata import ForwardStateSlots
from sglang.srt.mem_cache.ple_state_pool import NGramPool
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import qwen4_exp
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.hooks.qwen4_ple_batch import PLEBatch, prepare_ple_batch

EOS = 7
NGRAM_SIZE = 3
NUM_SLOTS = 16


class _Router:
    def __init__(self, ngram_pool: NGramPool):
        self.ngram_pool = ngram_pool

    def wait_for_part(self, part: str) -> None:
        pass

    def part_view(self, part: str) -> NGramPool:
        return self.ngram_pool


class _Backend:
    def __init__(self, slots: torch.Tensor):
        self.slots = slots

    def forward_state_slots(self, num_requests, track_ids) -> ForwardStateSlots:
        return ForwardStateSlots(self.slots[:num_requests])


def _forward_batch(mode, *, extend_lens, num_tokens, pad_rows, generator):
    """A bucket-padded batch as the TPU compiled-forward shim presents it."""
    real_tokens = sum(extend_lens) if mode.is_extend() else len(extend_lens)
    out_cache_loc = torch.zeros(num_tokens, dtype=torch.long)
    out_cache_loc[:real_tokens] = torch.randint(
        1, 1000, (real_tokens,), generator=generator
    )
    lens = [*extend_lens, *[0] * pad_rows]
    return SimpleNamespace(
        forward_mode=mode,
        _original_forward_mode=None,
        tbo_parent_token_range=None,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        spec_info=None,
        extend_seq_lens=torch.tensor(lens, dtype=torch.int32)
        if mode.is_extend()
        else None,
        extend_seq_lens_cpu=lens if mode.is_extend() else None,
        global_num_token_non_padded_cpu=real_tokens,
        out_cache_loc=out_cache_loc,
    )


class TestQwen4PLEBatch(CustomTestCase):
    def setUp(self):
        self.generator = torch.Generator().manual_seed(0)
        ngram_pool = NGramPool(
            size=NUM_SLOTS, context_len=NGRAM_SIZE - 1, eos_token_id=EOS, device="cpu"
        )
        ngram_pool.context.copy_(
            torch.randint(0, 9, ngram_pool.context.shape, generator=self.generator)
        )
        self.req_pool = SimpleNamespace(ple_window_cache=None)
        self.backend = _Backend(
            torch.randperm(NUM_SLOTS, generator=self.generator)[:8] + 1
        )
        kv_pool = SimpleNamespace(layer_router=_Router(ngram_pool))
        for name, value in (
            ("get_req_to_token_pool", lambda: self.req_pool),
            ("get_attn_backend", lambda: self.backend),
            ("get_token_to_kv_pool", lambda: kv_pool),
        ):
            patcher = mock.patch.object(qwen4_exp, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def _both(self, forward_batch, input_ids):
        kwargs = dict(ngram_size=NGRAM_SIZE, ngram_eos_token_id=EOS)
        core = qwen4_exp._prepare_ple_batch(input_ids, forward_batch, **kwargs)
        tpu = prepare_ple_batch(
            qwen4_exp._prepare_ple_batch, input_ids, forward_batch, **kwargs
        )
        return core, tpu

    def _assert_real_tokens_match(self, core, tpu, real_tokens):
        windows = lambda b: b.ngram_context.unfold(1, NGRAM_SIZE, 1)[
            b.req_indices[:real_tokens], b.token_offsets[:real_tokens]
        ]
        self.assertTrue(torch.equal(windows(core), windows(tpu)))
        for field in ("req_indices", "token_offsets", "valid_tokens"):
            self.assertTrue(
                torch.equal(
                    getattr(core, field)[:real_tokens],
                    getattr(tpu, field)[:real_tokens],
                ),
                field,
            )

    def test_extend_matches_core_on_real_tokens(self):
        """Padded rows and tokens stay invalid; every committed context matches."""
        for _ in range(100):
            real_rows = int(torch.randint(1, 5, (1,), generator=self.generator))
            pad_rows = int(torch.randint(0, 3, (1,), generator=self.generator))
            extend_lens = torch.randint(
                1, 12, (real_rows,), generator=self.generator
            ).tolist()
            num_tokens = sum(extend_lens) + int(
                torch.randint(0, 9, (1,), generator=self.generator)
            )
            batch = _forward_batch(
                ForwardMode.EXTEND,
                extend_lens=extend_lens,
                num_tokens=num_tokens,
                pad_rows=pad_rows,
                generator=self.generator,
            )
            input_ids = torch.randint(0, 9, (num_tokens,), generator=self.generator)
            core, tpu = self._both(batch, input_ids)
            self._assert_real_tokens_match(core, tpu, sum(extend_lens))
            self.assertFalse(tpu.valid_tokens[sum(extend_lens) :].any())
            for field in ("lengths", "state_indices", "query_start_loc"):
                self.assertTrue(
                    torch.equal(getattr(core, field), getattr(tpu, field)), field
                )
            cols = torch.arange(NGRAM_SIZE - 1)
            committed = lambda b: b.ngram_context.gather(
                1, b.lengths.unsqueeze(1) + cols
            )
            self.assertTrue(torch.equal(committed(core), committed(tpu)))

    def test_decode_matches_core_on_real_rows(self):
        for real_rows, num_tokens in ((1, 1), (3, 4), (5, 8)):
            batch = _forward_batch(
                ForwardMode.DECODE,
                extend_lens=[1] * real_rows,
                num_tokens=num_tokens,
                pad_rows=0,
                generator=self.generator,
            )
            input_ids = torch.randint(0, 9, (num_tokens,), generator=self.generator)
            core, tpu = self._both(batch, input_ids)
            self._assert_real_tokens_match(core, tpu, real_rows)
            self.assertTrue(
                torch.equal(core.state_indices, tpu.state_indices[:real_rows])
            )
            self.assertTrue(
                torch.equal(core.ngram_context, tpu.ngram_context[:real_rows])
            )
            # Padded decode rows have no cache slot: they read and write dummy slot 0.
            self.assertFalse(tpu.state_indices[real_rows:].any())
            self.assertTrue(tpu.use_decode_fast_path)

    def test_layout_ignores_host_lengths(self):
        """The graph is keyed by bucket shapes; host lengths must not reach it."""
        batch = _forward_batch(
            ForwardMode.EXTEND,
            extend_lens=[9, 3],
            num_tokens=16,
            pad_rows=2,
            generator=self.generator,
        )
        input_ids = torch.randint(0, 9, (16,), generator=self.generator)
        call = lambda: prepare_ple_batch(
            None, input_ids, batch, ngram_size=NGRAM_SIZE, ngram_eos_token_id=EOS
        )
        first = call()
        batch.extend_seq_lens_cpu = [1, 1, 0, 0]
        batch.global_num_token_non_padded_cpu = 2
        second = call()
        for name, a, b in zip(PLEBatch._fields, first, second):
            same = torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b
            self.assertTrue(same, name)
        self.assertEqual((first.row_width, first.processed_tokens), (16, 16))

    def test_runs_no_64_bit_scan(self):
        batch = _forward_batch(
            ForwardMode.EXTEND,
            extend_lens=[4, 6],
            num_tokens=12,
            pad_rows=1,
            generator=self.generator,
        )
        real_cumsum = torch.cumsum

        def int32_cumsum(*args, **kwargs):
            out = real_cumsum(*args, **kwargs)
            self.assertEqual(out.dtype, torch.int32)
            return out

        with (
            mock.patch("torch.cumsum", int32_cumsum),
            mock.patch("torch.cummax", side_effect=AssertionError("cummax")),
        ):
            prepare_ple_batch(
                None,
                torch.zeros(12, dtype=torch.long),
                batch,
                ngram_size=NGRAM_SIZE,
                ngram_eos_token_id=EOS,
            )

    def test_fields_follow_core(self):
        self.assertEqual(PLEBatch._fields, qwen4_exp._PLEBatch.__struct_fields__)

    def test_speculative_batches_keep_core_layout(self):
        batch = _forward_batch(
            ForwardMode.TARGET_VERIFY,
            extend_lens=[1],
            num_tokens=1,
            pad_rows=0,
            generator=self.generator,
        )
        original = mock.Mock(return_value="core")
        result = prepare_ple_batch(
            original,
            torch.zeros(1),
            batch,
            ngram_size=NGRAM_SIZE,
            ngram_eos_token_id=EOS,
        )
        self.assertEqual(result, "core")


if __name__ == "__main__":
    unittest.main()
