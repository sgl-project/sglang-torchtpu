"""Host-to-TPU uploads on hot paths must not wait for queued TPU work.

On torch_tpu a blocking H2D copy returns only after every program already
queued on the TPU has finished. In GLM-5.3-Flash MTP the track-id upload in
``_pad_mamba_tracking`` and the row-count uploads waited for the draft or the
whole target verify every round, and the TPU then idled while the host caught
up. Multimodal row placement had the same wait right after the vision encoder
launch. Each case below queues ~100 ms of TPU work and times the host call: a call
that waited for the queue takes ~100 ms instead of well under 5 ms.

The last case pins the torch_tpu behavior the helpers rely on: a non-blocking
upload copies the host bytes during the call, so callers may reuse or drop the
host tensor right away.
"""

import math
import time
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

DEV = torch.device("tpu")
QUEUED_MS = 50.0
MAX_HOST_MS = 5.0


def _sync() -> None:
    torch.accelerator.synchronize()


class TestHostUploadDoesNotWait(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        # Big enough that one step takes far longer on the TPU than to launch,
        # so launching the steps builds a backlog instead of draining as it goes.
        cls.a = torch.randn(4096, 4096, device=DEV)
        cls.b = torch.randn(4096, 4096, device=DEV) * 0.01
        cls.iters = 2
        cls._queue_work()  # compiles
        _sync()
        cls.iters = 20
        t0 = time.perf_counter()
        cls._queue_work()
        _sync()
        per_iter_ms = (time.perf_counter() - t0) * 1e3 / cls.iters
        cls.iters = max(20, math.ceil(2 * QUEUED_MS / per_iter_ms))

    @classmethod
    def _queue_work(cls) -> torch.Tensor:
        x = cls.a
        for _ in range(cls.iters):
            x = torch.tanh(x @ cls.b)
        return x

    def _assert_no_wait(self, name, call):
        call()  # the first call may compile; time a warm one
        _sync()
        self._queue_work()
        t0 = time.perf_counter()
        out = call()
        host_ms = (time.perf_counter() - t0) * 1e3
        remaining_t0 = time.perf_counter()
        _sync()
        remaining_ms = (time.perf_counter() - remaining_t0) * 1e3
        self.assertLess(
            host_ms,
            MAX_HOST_MS,
            f"{name} took {host_ms:.1f} ms while TPU work was queued "
            f"({remaining_ms:.1f} ms of it left afterwards): it waited for the queue",
        )
        # Guard the measurement itself: the work must still have been queued.
        self.assertGreater(
            remaining_ms,
            QUEUED_MS,
            f"only {remaining_ms:.1f} ms of TPU work was left after {name} "
            f"returned in {host_ms:.1f} ms; the test did not queue enough work",
        )
        return out

    def test_upload(self):
        from sglang_tpu.host_upload import upload

        src = torch.arange(8, dtype=torch.int32)
        out = self._assert_no_wait("upload", lambda: upload(src, DEV))
        self.assertEqual(out.cpu().tolist(), list(range(8)))

    def test_device_scalar_first_upload(self):
        from sglang_tpu.host_upload import device_scalar

        # Each call takes a value not cached yet, so it exercises the upload.
        values = iter(range(1_000_000, 1_000_010))
        out = self._assert_no_wait(
            "device_scalar", lambda: device_scalar(next(values), torch.int32, DEV)
        )
        self.assertEqual(out.item(), 1_000_001)

    def test_pad_mamba_tracking(self):
        """Bug regression: this upload ran just before every verify and waited
        for the draft still queued on the TPU (about 1.5 ms per round)."""
        from sglang_tpu.compilation.compiled_forward_shim import _pad_mamba_tracking

        def call():
            batch = SimpleNamespace(
                seq_lens=torch.zeros(8, dtype=torch.int64, device=DEV),
                mamba_track_indices=torch.tensor([3, 5, 7], dtype=torch.int64),
            )
            _pad_mamba_tracking(batch, 8)
            return batch

        batch = self._assert_no_wait("_pad_mamba_tracking", call)
        self.assertEqual(batch.mamba_track_indices.device.type, DEV.type)
        self.assertEqual(
            batch.mamba_track_indices.cpu().tolist(), [3, 5, 7, 0, 0, 0, 0, 0]
        )

    def test_scatter_mm_on_device(self):
        """Bug regression: the host-built row indices and mask were uploaded
        blocking right after the vision encoder launch, so the host waited for
        the encoder before it could prepare the next prefill chunk."""
        from sglang_tpu.mm_embed_tpu import scatter_mm_on_device

        rows = torch.tensor([1, 4, 6])
        mask = torch.zeros(8, 1, dtype=torch.bool)
        mask[rows] = True
        src = torch.arange(12, dtype=torch.bfloat16).reshape(3, 4).to(DEV)
        dest = torch.full((8, 4), -1.0, dtype=torch.bfloat16, device=DEV)

        self._assert_no_wait(
            "scatter_mm_on_device", lambda: scatter_mm_on_device(dest, mask, src)
        )
        expected = torch.full((8, 4), -1.0, dtype=torch.bfloat16)
        expected[rows] = src.cpu()
        self.assertTrue(torch.equal(dest.cpu(), expected))

    def test_decode_prealloc(self):
        """Bug regression: a P/D decode server uploaded the page indices of each
        new request's preallocation and read them straight back into the host
        request table, so every arrival waited for the decode step still queued
        on the TPU."""
        from sglang.srt.disaggregation.base.conn import StateType
        from sglang.srt.disaggregation.decode import (
            DecodePreallocQueue,
            DecodeReqToTokenPool,
        )
        from sglang.srt.managers.schedule_batch import ReqKvInfo
        from sglang.srt.mem_cache.allocator.swa import SWATokenToKVPoolAllocator
        from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
        from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
        from sglang.srt.runtime_context import get_context
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
        from sglang_tpu.kv_free_fence import install_kv_free_fence

        page, prompt, window = 128, 1024, 256
        allocator = SWATokenToKVPoolAllocator(
            size=4 * prompt,
            size_swa=4 * prompt,
            page_size=page,
            dtype=torch.bfloat16,
            device="tpu",
            # The allocator only registers its mapping with the KV pool.
            kvcache=Mock(
                spec=BaseSWAKVPool,
                full_kv_pool=None,
                swa_kv_pool=None,
                swa_req_ring_size=None,
                request_window=None,
            ),
            need_sort=False,
        )
        # As on a P/D decode server under overlap: without the KV free fence
        # the preallocation keeps the upload and the wait of its read-back.
        install_kv_free_fence(
            allocator,
            synchronize_device=_sync,
            spec_algorithm=SpeculativeAlgorithm.NONE,
            copies_draft_tail=False,
        )
        table = DecodeReqToTokenPool(
            size=1,
            max_context_len=prompt,
            device="tpu",
            enable_memory_saver=False,
            pre_alloc_size=1,
        )
        kv_storage_of(table, allocator).bind_window_retention(window, None)
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.req_to_token_pool = table
        queue.token_to_kv_pool_allocator = allocator
        queue.tree_cache = SimpleNamespace(maybe_hand_to_session=lambda req: None)
        queue.scheduler = SimpleNamespace(enable_hisparse=False)
        queue._uses_swa_tail_prealloc = lambda: True
        # The state entries the server registered with its peers: its paged
        # window and nothing else, so the fence holds every page a peer writes.
        queue.kv_manager = SimpleNamespace(
            kv_args=SimpleNamespace(state_types=[StateType.SWA])
        )

        def call():
            req = SimpleNamespace(
                kv=ReqKvInfo(), rid="r", origin_input_ids=[0] * prompt, output_ids=[]
            )
            queue._pre_alloc(req)
            return req

        # The preallocation reads the server's P/D switches.
        with get_context().override_server_args():
            req = self._assert_no_wait("decode preallocation", call)
        # The warm call took pages 1-8, this one the next eight.
        self.assertEqual(
            table.req_to_token[req.kv.req_pool_idx, :prompt].tolist(),
            list(range(9 * page, 17 * page)),
        )

    def test_prebuilt_batch(self):
        """Bug regression: a P/D decode server built the batch of newly landed
        requests with four blocking uploads (their rows, their lengths twice
        and their last tokens), so every admission waited for the decode step
        still queued on the TPU."""
        from sglang.srt.disaggregation import decode_schedule_batch_mixin as mixin
        from sglang.srt.managers.schedule_batch import ScheduleBatch
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        tokens = [11, 22, 33]
        relayed = []
        relay = SimpleNamespace(stash=lambda rows, payload: relayed.append(payload))

        def call():
            batch = ScheduleBatch(
                reqs=[
                    SimpleNamespace(
                        kv=SimpleNamespace(req_pool_idx=row),
                        prefix_len=0,
                        extend_len=4,
                        extend_end=4,
                        origin_input_ids=[0] * 4,
                        output_ids=[token],
                        retracted_stain=True,
                        is_retracted=False,
                        multimodal_inputs=None,
                        beam_group=None,
                        swa_branching_seqlen=None,
                        grammar=None,
                        finished=lambda: False,
                        skip_radix_cache_insert=True,
                    )
                    for row, token in enumerate(tokens, start=1)
                ],
                device="tpu",
                spec_algorithm=SpeculativeAlgorithm.NONE,
                req_to_token_pool=SimpleNamespace(
                    req_to_token=torch.zeros((4, 8), dtype=torch.int32)
                ),
                model_config=SimpleNamespace(
                    vocab_size=32,
                    is_generation=True,
                    is_multimodal=False,
                    is_encoder_decoder=False,
                    use_ngram_embedding=False,
                    use_engram=False,
                ),
            )
            batch.prepare_for_prebuilt()
            batch.process_prebuilt(relay)
            return batch

        with (
            # An overlap speculative batch keeps its rows and lengths on the
            # device, and a PD decode server's first tokens upload at once.
            patch.object(ScheduleBatch, "metadata_device", lambda batch: DEV),
            patch.object(
                mixin,
                "current_platform",
                SimpleNamespace(get_batch_input_device=lambda batch: None),
            ),
            # The speculative worker keeps the sampling parameters on the host.
            patch.object(
                mixin.SamplingBatchInfo, "from_schedule_batch", return_value=None
            ),
        ):
            batch = self._assert_no_wait("PREBUILT batch", call)
        for uploaded, dtype, values in (
            (batch.req_pool_indices, torch.int64, [1, 2, 3]),
            (batch.seq_lens, torch.int64, [4, 4, 4]),
            (batch.orig_seq_lens, torch.int32, [4, 4, 4]),
            (relayed[-1].bonus_tokens, torch.int64, tokens),
        ):
            self.assertEqual(uploaded.device.type, DEV.type)
            self.assertEqual(uploaded.dtype, dtype)
            self.assertEqual(uploaded.cpu().tolist(), values)

    def test_upload_copies_host_bytes_at_call_time(self):
        from sglang_tpu.host_upload import upload

        for _ in range(5):
            src = torch.full((8,), 7, dtype=torch.int32)
            self._queue_work()
            out = upload(src, DEV)
            # The copy has not run yet; the bytes it sends must already be taken.
            src.fill_(-1)
            del src
            _sync()
            self.assertEqual(out.cpu().tolist(), [7] * 8)


if __name__ == "__main__":
    unittest.main()
