"""A retracted request on a decode-context-parallel P/D decode resumes by
rebootstrap: the prefill recomputes it.

TpuDcpSplitMLATokenToKVPool keeps a rank's stripe of each page under the page
id, so the whole-page host copy (`cpu_tensor`) cannot take a backup: its
`get_cpu_copy` raises. The backup (`backup_kv_cache`) and the requeue
(`DecodePreallocQueue.add`) must both send such a request back to the prefill,
through the hybrid pool that wraps the DCP pool on Kimi-K3.1.
"""

import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.disaggregation.decode import DecodePreallocQueue
from sglang.srt.managers.schedule_batch import Req
from sglang.srt.managers.scheduler_components import request_retirer
from sglang.srt.managers.scheduler_components.request_list import (
    IndexedReqList,
    ListKind,
)
from sglang.srt.mem_cache.common import retraction_needs_rebootstrap
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.scheduler_test_utils import release_only_retirer
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.kv_pool import TpuDcpSplitMLATokenToKVPool, TpuSplitMLATokenToKVPool

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _allocator(full_pool_class):
    """An allocator over a hybrid KDA + MLA pool, as Kimi-K3.1 serves; its
    host copy is the pools' own (the DCP pool's raises)."""
    kvcache = object.__new__(HybridLinearKVPool)
    kvcache.full_kv_pool = object.__new__(full_pool_class)
    kvcache.device = "cpu"
    return SimpleNamespace(
        state=None,
        cpu_copy_carries_mamba=True,
        get_kvcache=lambda: kvcache,
        get_cpu_copy=kvcache.get_cpu_copy,
    )


def _make_req(multimodal: bool = False) -> Req:
    req = Req(
        rid="retracted",
        origin_input_text="",
        origin_input_ids=array("q", range(8)),
        sampling_params=SamplingParams(max_new_tokens=8),
    )
    req.time_stats.trace_ctx = MagicMock()
    req.output_ids = [1, 2, 3]
    req.kv.req_pool_idx = 0
    req.kv.kv_allocated_len = req.seqlen
    if multimodal:
        req.multimodal_inputs = object()
    return req


def _retract(req: Req, allocator, backend: str = "cpu_tensor") -> bool:
    reset_context()
    publish(
        ServerArgs(
            model_path="dummy",
            disaggregation_mode="decode",
            disaggregation_decode_retraction_backup=backend,
        ),
        role="test",
    )
    tree_cache = SimpleNamespace(
        req_to_token_pool=SimpleNamespace(
            req_to_token=torch.zeros((1, req.seqlen), dtype=torch.int64)
        ),
        token_to_kv_pool_allocator=allocator,
    )
    retirer = release_only_retirer(tree_cache)
    with patch.object(request_retirer, "release_kv_cache"):
        return retirer.retract(req, offload_kv=True)


def _requeue(req: Req, allocator):
    queue = SimpleNamespace(
        scheduler=SimpleNamespace(request_retirer=MagicMock()),
        token_to_kv_pool_allocator=allocator,
        retracted_queue=IndexedReqList(ListKind.PD_RETRACTED),
        pending_reqs=[],
        _check_if_req_exceed_kv_capacity=lambda req: False,
        _create_receiver_and_enqueue=MagicMock(),
        _resolve_prefill_dp_rank=lambda req: None,
    )
    with patch(
        "sglang.srt.disaggregation.decode._is_fake_transfer", return_value=False
    ):
        DecodePreallocQueue.add(queue, req, is_retracted=True)
    return queue


class TestDcpRetractionRebootstrap(CustomTestCase):
    def setUp(self):
        self.addCleanup(reset_context)

    def test_a_dcp_decode_has_the_prefill_recompute_a_retracted_request(self):
        allocator = _allocator(TpuDcpSplitMLATokenToKVPool)
        self.assertTrue(retraction_needs_rebootstrap(allocator))
        req = _make_req()
        # Retracted without a host copy (the pool's would raise) ...
        self.assertTrue(_retract(req, allocator))
        self.assertIsNone(req.kv.retraction_backup)
        # ... and requeued to bootstrap again, for the prefill to recompute it.
        queue = _requeue(req, allocator)
        self.assertEqual(list(queue.retracted_queue), [])
        (call,) = queue._create_receiver_and_enqueue.call_args_list
        self.assertTrue(call.kwargs["is_rebootstrap"])

    def test_the_replicated_split_pool_keeps_the_host_copy_path(self):
        self.assertFalse(
            retraction_needs_rebootstrap(_allocator(TpuSplitMLATokenToKVPool))
        )

    def test_a_dcp_request_the_prefill_cannot_rebuild_is_not_resumable(self):
        """The rules of a recompute hold: the `none` backend aborts, and so
        does a request whose prompt the prefill cannot rebuild from token ids."""
        for name, backend, multimodal in (
            ("none_backend", "none", False),
            ("multimodal", "cpu_tensor", True),
        ):
            with self.subTest(case=name):
                req = _make_req(multimodal=multimodal)
                allocator = _allocator(TpuDcpSplitMLATokenToKVPool)
                self.assertFalse(_retract(req, allocator, backend))
                self.assertIsNone(req.kv.retraction_backup)


if __name__ == "__main__":
    unittest.main()
