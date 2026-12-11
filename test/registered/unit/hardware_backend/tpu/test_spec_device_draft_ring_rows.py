"""SGLANG_TPU_SPEC_DEVICE_DRAFT_RING_ROWS: through
TpuBlockSpecWorker.commit, the draft SWA write rows from the verify rows' device
positions equal the ones today's host ring window gives (seq_lens_cpu window,
padded_h2d, select_verify_rows), bucket padding rows included, with the device
seq_lens one commit ahead of the host; the engagement line reports used=True."""

import contextlib
import types
import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.experimental.speculative import block_spec_worker as bsw
from sglang_tpu.experimental.speculative.spec_ops import (
    VerifyRows,
    draft_ring_rows,
    finalize_accept,
    select_verify_rows,
)
from sglang_tpu.experimental.speculative.spec_types import SpecState
from sglang_tpu.models.deepseek_v41 import request_window

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

CAP = 6  # verify rows (N + 1)


class _RingPool:
    def swa_ring_rows(self, *, slots, positions, ends=None):
        assert ends is None
        return request_window.ring_rows(slots.to(torch.int64), positions)


def _worker(captured):
    cls = type("_Commit", (bsw.TpuBlockSpecWorker,), {})
    cls.__abstractmethods__ = frozenset()
    w = object.__new__(cls)
    draft = types.SimpleNamespace(
        kv_ring=None,
        kv_ring_floors=None,
        swa_ring_pool=_RingPool(),
        full_to_swa=None,
        draft_context=contextlib.nullcontext,
        write_draft_kv=lambda **kw: (captured.append(kw), torch.zeros(1))[1],
    )
    w._block_draft_worker = draft
    w._target_worker = types.SimpleNamespace(
        model_runner=types.SimpleNamespace(
            ngram_embedding_manager=types.SimpleNamespace(engram_hasher=None)
        )
    )
    w.device = torch.device("cpu")
    w.num_verify_rows = CAP
    return w


def _commit(worker, *, slots, host_lens, lead, pbs):
    bs = len(slots)
    host = torch.tensor(host_lens, dtype=torch.int64)
    device_lens = torch.zeros(pbs, dtype=torch.int64)
    device_lens[:bs] = host + torch.tensor(lead)
    req = torch.zeros(pbs, dtype=torch.int64)
    req[:bs] = torch.tensor(slots)
    committed = torch.zeros(pbs, dtype=torch.int64)
    committed[:bs] = host
    # The target's verify rows (their slots don't matter here).
    target_candidates = torch.arange(pbs * 2 * CAP).reshape(pbs, 2 * CAP) + 1000
    rows = select_verify_rows(target_candidates, committed, device_lens, CAP)
    verify_input = types.SimpleNamespace(
        seq_lens_cpu=host,
        req_pool_indices_cpu=req[:bs].clone(),
        committed_lens=committed,
    )
    state = SpecState(
        bonus_tokens=torch.zeros(pbs, dtype=torch.int64),
        seq_lens=device_lens,
        req_pool_indices=req,
    )
    live = req != 0
    accept = finalize_accept(
        torch.zeros((pbs, CAP - 1), dtype=torch.int64),
        torch.ones(pbs, dtype=torch.int64),
        torch.zeros(pbs, dtype=torch.int64),
        device_lens,
        live,
    )
    logits = types.SimpleNamespace(hidden_states=torch.zeros(pbs * CAP, 4))
    bsw.TpuBlockSpecWorker.commit(
        worker, None, state, rows, verify_input, logits, accept
    )


class DeviceDraftRingRowsTest(CustomTestCase):
    def test_device_rows_equal_the_host_ring_window(self):
        cases = [
            dict(slots=[3], host_lens=[10], lead=[0], pbs=1),
            dict(slots=[3, 7], host_lens=[10, 250], lead=[3, 6], pbs=4),
            dict(slots=[1, 2, 5], host_lens=[63, 64, 255], lead=[1, 0, 2], pbs=4),
        ]
        for case in cases:
            got = {}
            for on in (False, True):
                captured = []
                worker = _worker(captured)
                with (
                    tpu_envs.SGLANG_TPU_SPEC_DEVICE_DRAFT_RING_ROWS.override(on),
                    mock.patch.object(
                        type(worker), "verify_window_rows", property(lambda s: CAP)
                    ),
                ):
                    _commit(worker, **case)
                got[on] = captured[0]
            for key in ("cache_loc", "cache_loc_2d", "positions", "commit_lens"):
                self.assertTrue(
                    torch.equal(got[True][key], got[False][key]), (case, key)
                )
            # Padding rows write nothing.
            bs = len(case["slots"])
            self.assertTrue((got[True]["cache_loc_2d"][bs:] == 0).all())

    def test_op_equals_ring_rows_over_wraps_and_masks_dead_rows(self):
        """The op equals request_window.ring_rows over many 256-token ring wraps
        and widths, returns int64, and writes nothing for slot 0 or for a row
        whose target cache loc is 0 (dead)."""
        gen = torch.Generator().manual_seed(0)
        consts = bsw._ring_constants()
        for width in (1, 2, 4, 6):
            pbs = 8
            slots = torch.randint(0, 40, (pbs,), generator=gen)
            slots[0] = 0
            starts = torch.randint(0, 9000, (pbs, 1), generator=gen)
            positions = starts + torch.arange(width)
            target = torch.randint(1, 10**6, (pbs, width), generator=gen)
            target[2, -1] = 0  # a dead target row
            rows = VerifyRows(
                positions=positions,
                cache_locs=target,
                flat_positions=positions.reshape(-1),
                flat_cache_locs=target.reshape(-1),
            )
            out = draft_ring_rows(rows, slots, *consts)
            self.assertEqual(out.cache_locs.dtype, torch.int64)
            ref = request_window.ring_rows(
                slots[:, None].expand(pbs, width).reshape(-1), positions.reshape(-1)
            ).reshape(pbs, width)
            live = (slots[:, None] != 0) & (target != 0)
            expect = torch.where(live, ref, torch.zeros_like(ref))
            self.assertTrue(torch.equal(out.cache_locs, expect), width)
            self.assertTrue(torch.equal(out.flat_cache_locs, expect.reshape(-1)))
            self.assertEqual(int(out.cache_locs[2, -1]), 0)

    def test_warmup_rows_do_not_alias_and_match_serving(self):
        worker = _worker([])
        worker.verify_widths = lambda: (3, 6)
        worker._bucket_sizes = lambda: (1, 4)
        seen = []

        def spy(op, rows, slots, *consts):
            seen.append((rows, slots))

        with (
            tpu_envs.SGLANG_TPU_SPEC_DEVICE_DRAFT_RING_ROWS.override(True),
            mock.patch.object(bsw, "warmup_compiled_op", spy),
        ):
            worker._warmup_device_draft_ring_rows()
        self.assertEqual(len(seen), 4)
        for rows, slots in seen:
            leaves = list(rows)
            self.assertEqual(len({t.data_ptr() for t in leaves}), 4)
            self.assertTrue(all(t.dtype == torch.int64 for t in leaves + [slots]))
            bs, width = rows.positions.shape
            self.assertEqual(rows.cache_locs.shape, (bs, width))
            self.assertEqual(rows.flat_cache_locs.shape, (bs * width,))
            self.assertEqual(slots.shape, (bs,))

    def test_no_ring_pool_falls_back(self):
        draft = types.SimpleNamespace(swa_ring_pool=None)
        bsw._RING_ROWS_LOGGED.clear()
        with (
            tpu_envs.SGLANG_TPU_SPEC_DEVICE_DRAFT_RING_ROWS.override(True),
            self.assertLogs(bsw.logger, "INFO") as logs,
        ):
            self.assertFalse(bsw._device_draft_ring_rows(draft))
        self.assertTrue(
            any("site=device_draft_ring_rows used=False" in r for r in logs.output)
        )

    def test_engagement_line(self):
        worker = _worker([])
        bsw._RING_ROWS_LOGGED.clear()
        with (
            tpu_envs.SGLANG_TPU_SPEC_DEVICE_DRAFT_RING_ROWS.override(True),
            self.assertLogs(bsw.logger, "INFO") as logs,
        ):
            self.assertTrue(bsw._device_draft_ring_rows(worker._block_draft_worker))
        self.assertTrue(
            any("site=device_draft_ring_rows used=True" in r for r in logs.output)
        )


if __name__ == "__main__":
    unittest.main()
