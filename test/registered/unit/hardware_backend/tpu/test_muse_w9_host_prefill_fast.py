# SPDX-License-Identifier: Apache-2.0
"""Wave-9 k-pre-other unit tests for prefill host-relay skip, fast-filter any(), and pack eff_max_reqs."""

from __future__ import annotations

import ast
import builtins
import inspect
import os
import symtable
from types import SimpleNamespace
import unittest
from unittest.mock import MagicMock, patch

import torch


def _make_req(
    *,
    max_new_tokens: int = 1,
    output_len: int = 0,
    input_len: int = 8192,
    extend_end: int | None = None,
    finished: bool = False,
):
    return SimpleNamespace(
        sampling_params=SimpleNamespace(max_new_tokens=max_new_tokens),
        output_ids=[0] * output_len,
        origin_input_ids=[1] * input_len,
        extend_end=input_len if extend_end is None else extend_end,
        finished=lambda: finished,
    )


class TestMuseW9HostPrefillFast(unittest.TestCase):
    def test_changed_files_hygiene_and_symtable(self) -> None:
        """Verify modified files compile, have 0 unbound globals, and preserve default-off flags."""
        from sglang.srt.managers import scheduler
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.hooks import host_padding

        self.assertFalse(tpu_envs.SGLANG_TPU_FAST_FILTER_FINISHED_BATCH.get())
        built = set(dir(builtins)) | {
            "__name__", "__file__", "__doc__", "__package__", "__spec__", "__annotations__", "__class__"
        }
        unbound: list[tuple[str, str, int, str]] = []
        for mod in (host_padding, scheduler):
            fp = inspect.getfile(mod)
            src = inspect.getsource(mod)
            compile(ast.parse(src, filename=fp), fp, "exec")
            st = symtable.symtable(src, fp, "exec")
            mod_defs = {s.get_name() for s in st.get_symbols() if not s.is_free()}

            def _walk(tbl: symtable.SymbolTable, outer: set[str]) -> None:
                loc = {s.get_name() for s in tbl.get_symbols() if not s.is_free() and not s.is_global()}
                defs = outer | loc
                for sym in tbl.get_symbols():
                    if (
                        (sym.is_free() or sym.is_global())
                        and sym.get_name() not in defs
                        and sym.get_name() not in built
                        and sym.is_referenced()
                    ):
                        unbound.append((fp, tbl.get_name(), tbl.get_lineno(), sym.get_name()))
                for ch in tbl.get_children():
                    _walk(ch, defs)

            for ch in st.get_children():
                _walk(ch, mod_defs)
        self.assertEqual(unbound, [])

    def test_relay_forward_payload_skips_dead_store_on_one_token_extend(self) -> None:
        """Verify all-finishing max_new_tokens<=1 final extend skips HostPaddingFutureMap.relay."""
        from sglang.srt.managers import overlap_utils
        from sglang_tpu.host_padding_relay import HostPaddingFutureMap
        from sglang_tpu.hooks.host_padding import relay_forward_payload

        fake_fmap = object.__new__(HostPaddingFutureMap)
        future_indices = torch.arange(4, dtype=torch.int64)

        def _make_scheduler(*, overlap: bool = True, live_beam_groups: int = 0, uocr=None):
            return SimpleNamespace(
                future_map=fake_fmap,
                enable_overlap=overlap,
                uocr_runtime=uocr,
                spec_algorithm=SimpleNamespace(is_ngram=lambda: False),
                beam_coordinator=SimpleNamespace(_num_live_groups=live_beam_groups),
            )

        def _make_batch(*, is_extend: bool = True, chunked_req=None, beam_tail=None, reqs=None):
            return SimpleNamespace(
                forward_mode=SimpleNamespace(is_extend=lambda: is_extend),
                chunked_req=chunked_req,
                beam_tail=beam_tail,
                reqs=reqs if reqs is not None else [_make_req(max_new_tokens=1)],
            )

        # 1. All-finishing overlap extend (8k/1, 4k/1): skips original relay completely
        orig = MagicMock(return_value="relayed")
        res = SimpleNamespace(
            has_sampled_token_ids=True,
            next_draft_input=None,
            next_token_ids=torch.arange(16, dtype=torch.int64),
        )
        with patch.object(overlap_utils, "_DEBUG_ASSERT", False):
            out = relay_forward_payload(
                orig, _make_scheduler(overlap=True), _make_batch(), future_indices, res
            )
        self.assertIsNone(out)
        orig.assert_not_called()
        self.assertEqual(res._tpu_live_token_rows, 4)

        # 2. Non-overlap mode still slices next_token_ids to live rows
        orig2 = MagicMock(return_value="relayed")
        res2 = SimpleNamespace(
            has_sampled_token_ids=True,
            next_draft_input=None,
            next_token_ids=torch.arange(16, dtype=torch.int64),
        )
        with patch.object(overlap_utils, "_DEBUG_ASSERT", False):
            out2 = relay_forward_payload(
                orig2, _make_scheduler(overlap=False), _make_batch(), future_indices, res2
            )
        self.assertIsNone(out2)
        orig2.assert_not_called()
        self.assertEqual(list(res2.next_token_ids.tolist()), [0, 1, 2, 3])

        # 3. Guarded cases must still call original relay
        guarded_cases = [
            (_make_scheduler(), _make_batch(is_extend=False)),
            (_make_scheduler(), _make_batch(chunked_req=object())),
            (_make_scheduler(), _make_batch(beam_tail=object())),
            (_make_scheduler(live_beam_groups=1), _make_batch()),
            (_make_scheduler(uocr=object()), _make_batch()),
            (_make_scheduler(), _make_batch(reqs=[_make_req(max_new_tokens=2)])),
            (_make_scheduler(), _make_batch(reqs=[_make_req(max_new_tokens=1, extend_end=4096, input_len=8192)])),
            (_make_scheduler(), _make_batch(reqs=[_make_req(max_new_tokens=1, output_len=1)])),
        ]
        for sched_c, batch_c in guarded_cases:
            orig_c = MagicMock(return_value="relayed")
            res_c = SimpleNamespace(
                has_sampled_token_ids=True,
                next_draft_input=None,
                next_token_ids=torch.arange(16, dtype=torch.int64),
            )
            with patch.object(overlap_utils, "_DEBUG_ASSERT", False):
                out_c = relay_forward_payload(orig_c, sched_c, batch_c, future_indices, res_c)
            self.assertEqual(out_c, "relayed")
            orig_c.assert_called_once()

    def test_pack_prefill_eff_max_reqs_unset_and_oversized(self) -> None:
        """Verify _should_defer_underfilled_prefill works when max_running_requests is unset or oversized."""
        from sglang.srt.managers.scheduler import DisaggregationMode, Scheduler

        def _make_sched(max_reqs: int | None):
            s = SimpleNamespace(
                chunked_prefill_size=16384,
                page_size=512,
                is_mixed_chunk=False,
                disaggregation_mode=DisaggregationMode.NULL,
                require_mlp_sync=False,
                chunked_req=None,
                waiting_queue=[],
                max_running_requests=max_reqs,
            )
            s._reset_tpu_prefill_pack_counters = Scheduler._reset_tpu_prefill_pack_counters.__get__(s, SimpleNamespace)
            s._tpu_pack_prefill_target_tokens = Scheduler._tpu_pack_prefill_target_tokens.__get__(s, SimpleNamespace)
            s._should_defer_underfilled_prefill = Scheduler._should_defer_underfilled_prefill.__get__(s, SimpleNamespace)
            return s

        def _make_running(n: int):
            return SimpleNamespace(
                reqs=[_make_req() for _ in range(n)],
                is_empty=lambda: n == 0,
                is_prefill_only=False,
            )

        wait_req = SimpleNamespace(
            finished=lambda: False,
            origin_input_ids=[1] * 8192,
            output_ids=[],
            num_matched_prefix_tokens=0,
        )

        with (
            patch("sglang.srt.managers.scheduler.current_platform.is_tpu", return_value=True),
            patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_PACK_PREFILL_TO_BUCKET": "1",
                    "SGLANG_TPU_PACK_PREFILL_MAX_DELAY_STEPS": "14",
                    "SGLANG_TPU_PACK_PREFILL_TARGET_TOKENS": "0",
                },
                clear=False,
            ),
        ):
            for max_reqs in (None, 512, 64):
                sched = _make_sched(max_reqs)
                sched.waiting_queue = [wait_req]
                # Peak concurrency observed at 64: running_bs=64 admits immediately (not deferred).
                self.assertFalse(sched._should_defer_underfilled_prefill(_make_running(64)))
                # 1 request finishes (running_bs=63, 1 waiting): defers to pair-pack 2x 8k into 16k.
                self.assertTrue(sched._should_defer_underfilled_prefill(_make_running(63)))
                # Low concurrency drop (running_bs=20 < 32): does not defer.
                self.assertFalse(sched._should_defer_underfilled_prefill(_make_running(20)))

    def test_scheduler_fast_filter_uses_any_finished(self) -> None:
        """Verify get_next_batch_to_run filters finished rows before merge_batch on any()."""
        from sglang.srt.managers.scheduler import Scheduler

        class _FakeBatch:
            def __init__(self, reqs, *, is_extend: bool = False):
                self.reqs = list(reqs)
                self.batch_is_full = True
                self.is_prefill_only = False
                self.chunked_req = None
                self.forward_mode = SimpleNamespace(is_extend=lambda: is_extend)
                self.merged_saw_finished: list[bool] = []

            def is_empty(self) -> bool:
                return len(self.reqs) == 0

            def batch_size(self) -> int:
                return len(self.reqs)

            def filter_batch(self, reqs_to_exclude=None) -> None:
                excl_ids = {id(r) for r in (reqs_to_exclude or ())}
                self.reqs = [
                    r for r in self.reqs if not r.finished() and id(r) not in excl_ids
                ]

            def merge_batch(self, other) -> None:
                self.merged_saw_finished.append(any(r.finished() for r in self.reqs))
                self.reqs.extend(other.reqs)

        def _run_step(fast_flag: str) -> list[bool]:
            r_done = _make_req(finished=True)
            r_live = _make_req(finished=False)
            r_new = _make_req(finished=False)
            running = _FakeBatch([r_done, r_live], is_extend=False)
            last = _FakeBatch([r_new], is_extend=True)
            sched = SimpleNamespace(
                process_pending_chunked_abort=lambda: None,
                _process_hicache_events=lambda: None,
                dllm_config=None,
                chunked_req=None,
                enable_hisparse=False,
                running_reqs=[],
                _should_defer_prefill=lambda b: False,
                _should_defer_underfilled_prefill=lambda b: False,
                get_new_batch_prefill=lambda b: SimpleNamespace(batch_to_run=None, running_batch=b),
                require_mlp_sync=False,
                spec_algorithm=SimpleNamespace(is_none=lambda: True),
                update_running_batch=lambda b: b,
                dp_attn_adapter=SimpleNamespace(
                    maybe_prepare_mlp_sync_batch=lambda ret, need_sync=False: ret,
                    maybe_convert_decode_to_extend=lambda ret: ret,
                ),
                _arm_prefill_decode_interval=lambda ret: None,
                ngram_embedding_manager=SimpleNamespace(
                    prepare_for_forward=lambda ret, chunked_req=None: ret
                ),
                scheduler_stage_metrics=None,
            )
            sched.get_next_batch_to_run = Scheduler.get_next_batch_to_run.__get__(
                sched, SimpleNamespace
            )
            with (
                patch("sglang.srt.managers.scheduler.current_platform.is_tpu", return_value=True),
                patch("sglang.srt.managers.scheduler.move", lambda items, dst: dst.extend(items)),
                patch.dict(os.environ, {"SGLANG_TPU_FAST_FILTER_FINISHED_BATCH": fast_flag}, clear=False),
            ):
                plan = sched.get_next_batch_to_run(running, last)
            self.assertEqual([id(r) for r in plan.running_batch.reqs], [id(r_live), id(r_new)])
            return running.merged_saw_finished

        self.assertEqual(_run_step("0"), [True])
        self.assertEqual(_run_step("1"), [False])


if __name__ == "__main__":
    unittest.main()
