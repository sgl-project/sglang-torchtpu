# SPDX-License-Identifier: Apache-2.0
"""GLM-5.3-Flash megakernel whole-verify path, on the host.

* page table: the table the kernel's verify uploads is the one a host-built forward
  over the same request rows reads, from the same cache slot; it is rebuilt when an
  entry the kernel can read (below the scan tile past the step's KV) or the request
  rows change, and only then.
* run_verify: an eligible verify launches once and needs no forward; a declined one
  is decided for the forward exactly once (no second decision there, which would
  also count twice in a per-step policy); an unknown bucket leaves the forward to
  decide.
"""

import unittest

import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.attention_pallas_rpa_base import (
    BaseTpuPallasRpaAttnBackend,
    _get_pages_per_seq,
)
from sglang_tpu.host_metadata_cache import HostMetadataCache
from sglang_tpu.megakernels.glm_flash_megakernel.ops import (
    GlmFlashMegakernel,
    _ReadPageTable,
)

register_tpu_ci(est_time=10, suite="stage-a-test-tpu-unit", chips=1)

PAGE, CTX, Q = 4, 64, 4


class _ReqPool:
    def __init__(self, req_to_token):
        self.req_to_token = req_to_token


def _backend(req_to_token):
    be = object.__new__(BaseTpuPallasRpaAttnBackend)
    be.page_size, be._dcp, be._page_stride = PAGE, 1, PAGE
    be.max_context_len = CTX
    be._host_page_cols = None
    be._host_metadata_cache = HostMetadataCache()
    be.req_to_token_pool = _ReqPool(req_to_token)
    return be


class TestPageTable(CustomTestCase):
    def test_kernel_table_is_the_forward_table(self):
        req_to_token = torch.randint(0, 1000, (5, CTX), dtype=torch.int32)
        be = _backend(req_to_token)
        req = torch.tensor([3, 1, 0, 0])
        tab, host = be.upload_page_table(req, "cpu")
        pps = _get_pages_per_seq(CTX, PAGE)
        want = (req_to_token[req][:, ::PAGE][:, :pps] // PAGE).reshape(-1)
        self.assertTrue(torch.equal(tab, want.to(torch.int32)))
        self.assertTrue(torch.equal(host, tab))
        # The forward's metadata builds the same host table and gets the same upload.
        again = be._value_metadata(
            name="page_indices",
            value=be._host_page_indices(req_to_token, req, pps),
            device="cpu",
        )
        self.assertIs(again, tab)

    def test_rebuilt_only_when_a_readable_entry_changes(self):
        req_to_token = torch.randint(0, 1000, (5, CTX), dtype=torch.int32)
        tables = _ReadPageTable(_backend(req_to_token), CTX // PAGE, tile=8)
        req, lens = torch.tensor([3, 1]), torch.tensor([9, 5])
        first = tables.get(req, lens, "cpu")
        # Readable: pages below the tile past the longest KV, (9 // 8 + 2) * 8 tokens.
        req_to_token[1, 24] += PAGE  # page 6: past the readable 6
        self.assertIs(tables.get(req, lens, "cpu"), first)
        self.assertEqual(tables.builds, 1)
        req_to_token[1, 20] += PAGE
        second = tables.get(req, lens, "cpu")
        self.assertEqual(tables.builds, 2)
        self.assertEqual(int(second[CTX // PAGE + 5]), int(req_to_token[1, 20]) // PAGE)
        # Other request rows rebuild even when every readable entry matches.
        tables.get(torch.tensor([1, 3]), lens, "cpu")
        self.assertEqual(tables.builds, 3)


class _Tables:
    def __init__(self):
        self.uploads = 0

    def get(self, req_cpu, seq_lens_cpu, device):
        self.uploads += 1
        return torch.zeros(req_cpu.shape[0] * 8, dtype=torch.int32)


class _Pool:
    def tpu_commit_pending_loads(self):
        pass


def _kernel(eligible: bool):
    mk = object.__new__(GlmFlashMegakernel)
    mk.Q, mk.kernel_verify, mk.vcalls = Q, True, {1: "call1", 2: "call2"}
    mk._tables, mk._pool, mk.wait_hicache_reload = _Tables(), _Pool(), None
    mk._declined, mk.kernel_verifies, mk.vocab = False, 0, 8
    mk.decisions, mk.invokes = 0, []

    def _eligible(bs, n, seq_lens_cpu, top_k):
        mk.decisions += 1
        return eligible

    def _invoke(key, call, args):
        mk.invokes.append(key)
        rows = key[1] * Q
        return [
            torch.zeros(rows, 8),
            torch.zeros(rows, 2),
            torch.zeros(rows, 1),
            torch.zeros(rows, 1),
        ]

    mk._eligible, mk._invoke = _eligible, _invoke
    mk._fused_args = lambda lead, n: lead
    return mk


def _verify(mk, bs):
    ids = torch.zeros(bs, dtype=torch.int64)
    return mk.run_verify(
        bonus_tokens=ids,
        draft_tokens=torch.zeros(bs, Q - 1, dtype=torch.int64),
        seq_lens=ids,
        req_pool_indices=ids,
        req_pool_indices_cpu=ids,
        seq_lens_cpu=torch.full((bs,), 10),
        top_k_output=False,
    )


class TestRunVerify(CustomTestCase):
    def test_eligible_runs_once_on_the_kernel(self):
        mk = _kernel(eligible=True)
        out = _verify(mk, 2)
        self.assertEqual(mk.invokes, [("v", 2)])
        self.assertEqual(out.next_token_logits.shape, (2 * Q, 8))
        # The forward never runs, so nothing is left for it to take.
        self.assertFalse(mk.take_declined())
        self.assertEqual((mk.decisions, mk.kernel_verifies), (1, 1))

    def test_declined_is_decided_for_the_forward(self):
        mk = _kernel(eligible=False)
        self.assertIsNone(_verify(mk, 1))
        self.assertEqual((mk.invokes, mk._tables.uploads, mk.decisions), ([], 0, 1))
        # The forward reads the decision once, without deciding again.
        self.assertTrue(mk.take_declined())
        self.assertFalse(mk.take_declined())

    def test_unknown_bucket_leaves_the_forward_to_decide(self):
        mk = _kernel(eligible=True)
        self.assertIsNone(_verify(mk, 4))
        self.assertFalse(mk.take_declined())
        self.assertEqual(mk.decisions, 0)


if __name__ == "__main__":
    unittest.main()
