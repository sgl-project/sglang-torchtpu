"""Unit tests for SHM feature wrapping in TokenizerManager: under
SGLANG_SHM_WRAP_OFF_LOOP wrap_shm_features runs on a worker thread and a
cancelled request releases what it wrapped, and a request that fails to
serialize for the scheduler releases its SHM segments."""

import asyncio
import os
import threading
import unittest
from array import array
from unittest.mock import AsyncMock, MagicMock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

maybe_stub_sgl_kernel()

from sglang.srt.managers import io_struct  # noqa: E402
from sglang.srt.managers import tokenizer_manager as tm_module  # noqa: E402
from sglang.srt.managers.io_struct import TokenizedGenerateReqInput  # noqa: E402
from sglang.srt.managers.mm_utils import ShmPointerMMData  # noqa: E402
from sglang.srt.managers.req_types import (  # noqa: E402
    MultimodalDataItem,
    MultimodalProcessorOutput,
)
from sglang.srt.managers.tokenizer_manager import TokenizerManager  # noqa: E402
from sglang.srt.multimodal.modality import Modality  # noqa: E402
from sglang.srt.observability.req_time_stats import (  # noqa: E402
    APIServerReqTimeStats,
)
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402


class TestWrapShmFeaturesOffLoop(CustomTestCase):
    def test_wraps_on_a_pool_thread(self):
        threads = []

        def wrap(obj, force=False):
            threads.append((threading.current_thread().name, force))
            return obj

        obj = object()
        with patch.object(tm_module, "wrap_shm_features", side_effect=wrap):
            result = asyncio.run(tm_module._wrap_shm_features_off_loop(obj, True))
        self.assertIs(result, obj)
        self.assertTrue(threads[0][0].startswith("shm-wrap"), threads)
        self.assertTrue(threads[0][1])

    def test_cancelled_caller_discards_the_wrapped_features(self):
        started, release = threading.Event(), threading.Event()
        discarded = threading.Event()
        obj = object()

        def wrap(o, force=False):
            started.set()
            release.wait(5)
            return o

        async def drive():
            task = asyncio.create_task(tm_module._wrap_shm_features_off_loop(obj))
            while not started.is_set():
                await asyncio.sleep(0.01)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            release.set()
            for _ in range(500):
                if discarded.is_set():
                    break
                await asyncio.sleep(0.01)

        discard = MagicMock(side_effect=lambda o: discarded.set())
        with (
            patch.object(tm_module, "wrap_shm_features", side_effect=wrap),
            patch.object(tm_module, "discard_shm_features", discard),
        ):
            asyncio.run(drive())
        discard.assert_called_once_with(obj)


class TestSendOneRequestShmWrap(CustomTestCase):
    def _run(self, env_value):
        tm = TokenizerManager.__new__(TokenizerManager)
        tm.cuda_vmm_feature_transport = MagicMock()
        tm.cuda_vmm_feature_transport.prepare_for_dispatch_async = AsyncMock(
            return_value=[]
        )
        tm._dispatch_to_scheduler = MagicMock()
        tm._mark_state_dispatched = MagicMock()
        tm.encoder_dispatch_ready = {}
        tm.rid_to_state = {}
        tm.positional_embeds_transport = MagicMock()
        tm.canary_info_hook = None
        tokenized = MagicMock()
        off_loop = AsyncMock(side_effect=lambda obj, force=False: obj)
        with (
            patch.dict(os.environ, {"SGLANG_SHM_WRAP_OFF_LOOP": env_value}),
            patch.object(tm_module, "_wrap_shm_features_off_loop", off_loop),
            patch.object(
                tm_module, "wrap_shm_features", side_effect=lambda obj, force=False: obj
            ) as wrap,
        ):
            asyncio.run(tm._send_one_request(tokenized))
        tm._dispatch_to_scheduler.assert_called_once_with(tokenized)
        return off_loop, wrap

    def test_default_wraps_inline(self):
        off_loop, wrap = self._run("0")
        off_loop.assert_not_called()
        wrap.assert_called_once()

    def test_flag_wraps_off_loop(self):
        off_loop, wrap = self._run("1")
        off_loop.assert_awaited_once()
        wrap.assert_not_called()


class TestSendOneRequestReleasesShmOnFailedDispatch(CustomTestCase):
    """The SHM segments a request wraps are unlinked when the request never
    reaches the scheduler, and left to the scheduler once it has it."""

    def _send(self, *, pickle_ipc, dispatch_error=None, bookkeeping_error=None):
        tm = TokenizerManager.__new__(TokenizerManager)
        tm.cuda_vmm_feature_transport = MagicMock()
        tm.cuda_vmm_feature_transport.prepare_for_dispatch_async = AsyncMock(
            return_value=[]
        )
        tm.positional_embeds_transport = MagicMock()
        tm.encoder_dispatch_ready = {}
        tm.rid_to_state = {}
        tm.canary_info_hook = None
        tm._dispatch_to_scheduler = MagicMock(side_effect=dispatch_error)
        tm._mark_state_dispatched = MagicMock(side_effect=bookkeeping_error)
        item = MultimodalDataItem(
            modality=Modality.IMAGE,
            offsets=[(0, 1)],
            # A tuple feature: msgpack IPC pickles it into a copy of mm_inputs;
            # pickle IPC (the default) leaves mm_inputs as it is.
            feature=(torch.ones(4, 1024),),
        )
        tokenized = TokenizedGenerateReqInput(
            input_text="",
            input_ids=array("q", [1, 2]),
            input_embeds=None,
            mm_inputs=MultimodalProcessorOutput(mm_items=[item], input_ids=[1, 2]),
            token_type_ids=[0, 0],
            sampling_params=SamplingParams(),
            return_logprob=False,
            logprob_start_len=0,
            top_logprobs_num=0,
            token_ids_logprob=None,
            stream=False,
            time_stats=APIServerReqTimeStats(),
        )
        with (
            patch.dict(os.environ, {"SGLANG_SHM_WRAP_OFF_LOOP": "0"}),
            patch.object(tm_module, "node_fanout_enabled", return_value=True),
            patch.object(io_struct, "_USE_PICKLE_IPC", pickle_ipc),
        ):
            with self.assertRaises(RuntimeError):
                asyncio.run(tm._send_one_request(tokenized))
        (pointer,) = item.feature
        self.assertIsInstance(pointer, ShmPointerMMData)
        return pointer

    def _segment_exists(self, pointer):
        return os.path.exists(f"/dev/shm/{pointer.shm_name.lstrip('/')}")

    def test_failed_serialization_unlinks_the_segments(self):
        for pickle_ipc in (True, False):
            with self.subTest(pickle_ipc=pickle_ipc):
                pointer = self._send(
                    pickle_ipc=pickle_ipc,
                    dispatch_error=RuntimeError("serialization failed"),
                )
                self.assertFalse(self._segment_exists(pointer))

    def test_failure_after_the_send_leaves_them_to_the_scheduler(self):
        for pickle_ipc in (True, False):
            with self.subTest(pickle_ipc=pickle_ipc):
                pointer = self._send(
                    pickle_ipc=pickle_ipc,
                    bookkeeping_error=RuntimeError("bookkeeping failed"),
                )
                try:
                    self.assertTrue(self._segment_exists(pointer))
                finally:
                    pointer.close_and_unlink()


if __name__ == "__main__":
    unittest.main()
