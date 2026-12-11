# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the DeepSeek-V4.1 TPU request-window workspace size: it
must hold the precompile's fixed-batch extend at any --max-running-requests
(regression: max_running_requests 8 = 2 request slots per DP rank with 2048-token
chunks failed the warmup with "workspace holds 40 pages, this extend needs 64")."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.models.deepseek_v41 import request_window as rw

CHUNK = 2048  # tokens per DP rank
MAX_BS = 64  # torch_compile_max_bs: the fixed extend batch of the TPU graphs


def _warmup_extend(bs, capacity_pages):
    """The precompile's EXTEND dummy: bs requests of one token at position 0."""
    return rw._assign_workspace_pages(
        first=torch.zeros(bs, dtype=torch.int64),
        counts=torch.ones(bs, dtype=torch.int64),
        columns=8,
        base_page=1,
        capacity_pages=capacity_pages,
    )


def _chunk_extend(first, count, capacity_pages):
    return rw._assign_workspace_pages(
        first=torch.tensor([first]),
        counts=torch.tensor([count]),
        columns=(first + count) // rw.SWA_PAGE_TOKENS + 2,
        base_page=1,
        capacity_pages=capacity_pages,
    )


class TestRequestWindowWorkspace(CustomTestCase):
    def test_slot_only_size_misses_the_fixed_batch_warmup(self):
        # The failing configuration: 2 request slots per rank, 2048-token chunks.
        cap = rw._workspace_pages(num_slots=2, chunk_tokens=CHUNK)
        self.assertEqual(cap, 40)
        with self.assertRaisesRegex(RuntimeError, "workspace holds 40 pages"):
            _warmup_extend(MAX_BS, cap)

    def test_batch_rows_hold_the_warmup_and_a_full_chunk(self):
        cap = rw._workspace_pages(num_slots=2, chunk_tokens=CHUNK, batch_rows=MAX_BS)
        self.assertEqual(cap, MAX_BS)
        _warmup_extend(MAX_BS, cap)
        _chunk_extend(100_000, CHUNK, cap)

    def test_default_slot_counts_are_unchanged(self):
        # 16 requests per rank (17 slots): the chunk + history size already covers it.
        for slots in (17, 33, 65):
            self.assertEqual(
                rw._workspace_pages(
                    num_slots=slots, chunk_tokens=1024, batch_rows=MAX_BS
                ),
                rw._workspace_pages(num_slots=slots, chunk_tokens=1024),
            )

    def test_window_uses_the_extend_batch(self):
        graph = SimpleNamespace(torch_compile_max_bs=MAX_BS)
        with mock.patch(
            "sglang.srt.runtime_context.get_exec",
            return_value=SimpleNamespace(graph=graph),
        ):
            self.assertEqual(rw.extend_batch_rows(), MAX_BS)
        self.assertEqual(
            rw.window_buffer_pages(num_slots=2, chunk_tokens=CHUNK, batch_rows=MAX_BS)
            - rw.window_buffer_pages(num_slots=2, chunk_tokens=CHUNK),
            MAX_BS - 40,
        )


class TestSpecContextClamp(CustomTestCase):
    """A request must finish ("length") before a DSpark verify block can run past
    the page tables, which are sized from the model context (regression: a request
    at 1,048,576 tokens raised "position 1048580 is past the SWA table" in the
    verify extend and the exception killed the scheduler). get_worker_info's
    max_req_len is lowered by core's speculative headroom."""

    CONTEXT = 1 << 20
    BLOCK = 5  # DSpark verify rows per request
    # get_req_to_token_extra_context_len() is computed by core; it logged 267 at c256
    # serving (paged spec, 256-token pages). The tests patch it, so the value is illustrative.
    HEADROOM = 267

    def _hooked(self, spec, max_req_len, dsv41=True):
        from sglang_tpu.models.deepseek_v41 import hooks
        from sglang_tpu.models.deepseek_v41.attention_backend import DSV41TPUAttnBackend

        info = (0, 0, 0, 0, max_req_len, max_req_len - 5, 7)
        backend = object.__new__(DSV41TPUAttnBackend) if dsv41 else object()
        worker = SimpleNamespace(
            model_config=SimpleNamespace(context_len=self.CONTEXT),
            model_runner=SimpleNamespace(attn_backend=backend),
        )
        with (
            mock.patch(
                "sglang.srt.runtime_context.get_spec",
                return_value=SimpleNamespace(speculative_algorithm=spec),
            ),
            mock.patch(
                "sglang.srt.mem_cache.allocation_sizing.get_req_to_token_extra_context_len",
                return_value=self.HEADROOM,
            ),
        ):
            return hooks.tpu_dsv41_spec_context_headroom(lambda w: info, worker)

    def test_spec_lowers_max_req_len_by_the_headroom(self):
        out = self._hooked("DSPARK", self.CONTEXT - 1)
        cap = self.CONTEXT - 1 - self.HEADROOM
        self.assertEqual((out[4], out[5]), (cap, cap - 5))
        self.assertEqual(out[6], 7)

    def test_no_spec_other_backend_or_smaller_pool_is_unchanged(self):
        self.assertEqual(self._hooked(None, self.CONTEXT - 1)[4], self.CONTEXT - 1)
        # Another TPU model with speculative decoding keeps its full context.
        other = self._hooked("EAGLE", self.CONTEXT - 1, dsv41=False)
        self.assertEqual(other[4], self.CONTEXT - 1)
        small = self.CONTEXT // 2  # a KV pool smaller than the context already binds
        self.assertEqual(self._hooked("DSPARK", small)[4], small)

    def _swa_columns(self, max_context_len):
        from sglang_tpu.models.deepseek_v41.attention_backend import _full_page_columns
        from sglang_tpu.models.deepseek_v41.memory_pool import FULL_PAGE_TOKENS

        return _full_page_columns(max_context_len) * (
            FULL_PAGE_TOKENS // rw.SWA_PAGE_TOKENS
        )

    def _verify(self, first, columns):
        return rw._assign_workspace_pages(
            first=torch.tensor([first]),
            counts=torch.tensor([self.BLOCK]),
            columns=columns,
            base_page=1,
            capacity_pages=64,
        )

    def test_clamped_request_stays_inside_the_tables(self):
        """The furthest a request reaches: the hooked length cap, one accepted run
        past the budget, and one more verify block launched before the finish is
        seen. Without the hook (cap = context - 1) the same reach overflows."""
        columns = self._swa_columns(self.CONTEXT)
        cap = self._hooked("DSPARK", self.CONTEXT - 1)[4]
        for k in range(2 * self.BLOCK + 1):
            self._verify(cap + k, columns)
        with self.assertRaisesRegex(RuntimeError, "past the SWA table"):
            self._verify(self.CONTEXT - 1, columns)

    def test_hook_is_registered_on_get_worker_info(self):
        from sglang.srt.plugins.hook_registry import HookType
        from sglang_tpu.models.deepseek_v41 import hooks

        self.assertIn(
            (
                "sglang.srt.managers.tp_worker.TpModelWorker.get_worker_info",
                hooks.tpu_dsv41_spec_context_headroom,
                HookType.AROUND,
            ),
            [tuple(spec[:3]) for spec in hooks.hook_specs()],
        )


if __name__ == "__main__":
    unittest.main()
