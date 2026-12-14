"""Host-to-TPU uploads on hot paths must not wait for queued TPU work.

On torch_tpu a blocking H2D copy returns only after every program already
queued on the TPU has finished. In GLM-5.3-Flash MTP the track-id upload in
``_pad_mamba_tracking`` and the row-count uploads waited for the draft or the
whole target verify every round, and the TPU then idled while the host caught
up. Multimodal row placement had the same wait right after the vision encoder
launch. Each case below queues ~100 ms of TPU work and times the host call: a call
that waited for the queue takes ~100 ms instead of well under 5 ms.

The last case pins the torch_tpu behavior the helpers rely on: the host tensor
may be dropped right after a non-blocking upload (the runtime keeps what it needs
until the copy is done). Writing to or reusing the same host tensor before the copy
lands is NOT safe: with TPU work queued, torch_tpu builds have uploaded the
overwritten bytes (in both eager modes).
"""

import math
import time
import unittest
from types import SimpleNamespace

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

    def test_tp_deterministic_draw(self):
        """Bug regression: the TP-deterministic draw (TP2 / TP8 DSV4.1) uploaded
        step and stream with a blocking ``.to``, so each extend's host waited for
        the whole forward before launching what follows it. Runs the
        compiled race under both tracers and checks the queued draws against the
        CPU reference."""
        import itertools
        from unittest.mock import patch

        from sglang.srt.compilation import compiled_op as compiled_op_module
        from sglang.srt.compilation.compiled_op import compiled_op
        from sglang.srt.environ import envs
        from sglang_tpu import sampler as tpu_sampler

        probs_cpu = torch.softmax(
            torch.randn(4, 64, generator=torch.Generator().manual_seed(5)), dim=-1
        )
        probs = probs_cpu.to(DEV)
        for tracer in ("direct", "dynamo"):
            with (
                self.subTest(tracer=tracer),
                envs.SGLANG_ENABLE_TORCH_COMPILE.override(True),
                patch.object(
                    compiled_op_module,
                    "get_exec",
                    return_value=SimpleNamespace(
                        graph=SimpleNamespace(tpu_compile_tracer=tracer)
                    ),
                ),
                patch.object(
                    tpu_sampler,
                    "_compiled_hashed_race",
                    compiled_op()(tpu_sampler._hashed_race),
                ),
            ):
                steps = itertools.count(100)
                self._assert_no_wait(
                    f"_sample_exponential_race_hashed[{tracer}]",
                    lambda: tpu_sampler._sample_exponential_race_hashed(
                        probs, next(steps), 3
                    ),
                )
                # Queue several draws with changing (step, stream), then compare.
                keys = [(7, 3), (8, 3), (8, 4), (123456, 1)]
                outs = [
                    tpu_sampler._sample_exponential_race_hashed(probs, st, sr)
                    for st, sr in keys
                ]
                for (st, sr), out in zip(keys, outs):
                    want = tpu_sampler._hashed_race(
                        probs_cpu,
                        torch.tensor([st], dtype=torch.int64),
                        torch.tensor([sr], dtype=torch.int64),
                    )
                    self.assertTrue(torch.equal(out.cpu(), want), (tracer, st, sr))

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

    def test_upload_source_may_be_dropped_and_reallocated(self):
        """Hot-path uploads copy from host temporaries dropped right after the call.
        Issue every upload while queued TPU work is still pending, drop each source,
        then allocate same-size junk that would take its memory if the runtime had
        released it early. Every device copy must hold its uploaded values. Small
        and large (> 256 KB) sources, since allocators and copy paths can branch on
        size."""
        from sglang_tpu.host_upload import upload

        for shape, n in (((8, 13), 200), ((256, 512), 40)):
            _sync()
            self._queue_work()
            outs = []
            for i in range(n):
                src = torch.full(shape, i, dtype=torch.int32)
                outs.append((i, upload(src, DEV)))
                del src
                junk = [torch.full(shape, -9, dtype=torch.int32) for _ in range(4)]
                del junk
            # The uploads must have been issued while the queue was still busy.
            remaining_t0 = time.perf_counter()
            _sync()
            remaining_ms = (time.perf_counter() - remaining_t0) * 1e3
            self.assertGreater(
                remaining_ms,
                QUEUED_MS / 4,
                f"{shape}: the queue drained ({remaining_ms:.1f} ms left) before the "
                "uploads finished issuing; the test would be vacuous",
            )
            bad = [i for i, out in outs if not bool((out.cpu() == i).all())]
            self.assertEqual(
                bad, [], f"{shape}: {len(bad)}/{n} uploads read reused memory"
            )


if __name__ == "__main__":
    unittest.main()
