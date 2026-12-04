"""The shared-memory DP MLP-sync exchange (SGLANG_TPU_DP_SYNC_SHM) gathers the
same rows, in the same rank order, as the stock gloo exchange."""

import os
import tempfile

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

register_tpu_ci(est_time=40, suite="stage-a-test-tpu-unit", chips=1)

WORLD = 4
STEPS = 200
WIDTH = 13


def _row(rank: int, step: int, dtype: torch.dtype) -> torch.Tensor:
    return torch.arange(WIDTH, dtype=dtype) * (rank + 1) + step * 1000 + rank


def _keep_off_tpu() -> None:
    """These gloo workers only use the CPU. On a TPU runner torch loads torch_tpu
    on import, and torch.distributed.barrier() calls torch._C._get_accelerator(),
    which opens the TPU. Every worker inherits the same single pinned chip, so the
    first one takes it and the others fail. Report no accelerator instead, so
    barrier() picks the CPU as it does on a CPU-only host."""
    torch._C._get_accelerator = lambda: torch.device("cpu")


def _worker(rank: int, init_file: str, dtype: torch.dtype, out_dir: str) -> None:
    _keep_off_tpu()
    # The reference must be the stock gloo exchange whatever the caller's env.
    os.environ.pop("SGLANG_TPU_DP_SYNC_SHM", None)
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD
    )
    try:
        import logging

        from sglang.srt.managers.scheduler_components.dp_attn import (
            exchange_sync_rows,
        )
        from sglang_tpu.dp_sync_shm import ShmExchangeRegistry

        engaged = []

        class _Capture(logging.Handler):
            def emit(self, record):
                msg = record.getMessage()
                if "site=dp_sync_shm used=True" in msg:
                    assert f"world={WORLD} rank={rank} width={WIDTH}" in msg, msg
                    engaged.append(msg)

        shm_logger = logging.getLogger("sglang_tpu.dp_sync_shm")
        shm_logger.setLevel(logging.INFO)
        shm_logger.addHandler(_Capture())

        group = dist.new_group(list(range(WORLD)), backend="gloo")
        registry = ShmExchangeRegistry()
        mismatches = 0
        for step in range(STEPS):
            local = _row(rank, step, dtype)
            if rank == step % WORLD:
                # Skew one rank per step so peers spin on an unpublished row.
                torch.empty(20000).normal_()
            expected = torch.empty(WORLD * WIDTH, dtype=dtype)
            exchange_sync_rows(expected, local, group=group)
            got = torch.full((WORLD * WIDTH,), -1, dtype=dtype)
            registry.get(group=group, local_row=local).exchange(got, local)
            mismatches += int(not torch.equal(got, expected))
        with open(os.path.join(out_dir, f"{rank}.txt"), "w") as f:
            # One engagement line per exchange, not per step.
            f.write(f"{mismatches} {len(engaged)}")
    finally:
        dist.destroy_process_group()


def _hook_worker(rank: int, init_file: str, out_dir: str) -> None:
    # Served path: the AROUND hook on exchange_sync_rows with the env on must take
    # the shared-memory exchange (original never called) and log engagement once.
    _keep_off_tpu()
    os.environ["SGLANG_TPU_DP_SYNC_SHM"] = "1"
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=WORLD
    )
    try:
        import logging

        from sglang_tpu.hooks import dp_sync_shm as hook_mod

        engaged = []

        class _Capture(logging.Handler):
            def emit(self, record):
                if "site=dp_sync_shm used=True" in record.getMessage():
                    engaged.append(record.getMessage())

        shm_logger = logging.getLogger("sglang_tpu.dp_sync_shm")
        shm_logger.setLevel(logging.INFO)
        shm_logger.addHandler(_Capture())
        group = dist.new_group(list(range(WORLD)), backend="gloo")
        original_calls = []

        def original(global_flat, local_row, group):
            original_calls.append(1)

        mismatches = 0
        for step in range(20):
            local = _row(rank, step, torch.int64)
            got = torch.full((WORLD * WIDTH,), -1, dtype=torch.int64)
            hook_mod.exchange_sync_rows(original, got, local, group)
            want = torch.cat([_row(r, step, torch.int64) for r in range(WORLD)])
            mismatches += int(not torch.equal(got, want))
        with open(os.path.join(out_dir, f"{rank}.txt"), "w") as f:
            f.write(f"{mismatches} {len(engaged)} {len(original_calls)}")
    finally:
        dist.destroy_process_group()


class TestDpSyncShm(CustomTestCase):
    def _run(self, dtype: torch.dtype) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            init_file = os.path.join(tmp, "init")
            mp.start_processes(
                _worker,
                args=(init_file, dtype, tmp),
                nprocs=WORLD,
                join=True,
                start_method="spawn",
            )
            for rank in range(WORLD):
                with open(os.path.join(tmp, f"{rank}.txt")) as f:
                    self.assertEqual(f.read(), "0 1", f"rank {rank}")

    def test_matches_gloo(self):
        # MLPSyncBatchInfo rows are int64.
        self._run(torch.int64)

    def test_hook_takes_shm_exchange_and_logs_once(self):
        with tempfile.TemporaryDirectory() as tmp:
            mp.start_processes(
                _hook_worker,
                args=(os.path.join(tmp, "init"), tmp),
                nprocs=WORLD,
                join=True,
                start_method="spawn",
            )
            for rank in range(WORLD):
                with open(os.path.join(tmp, f"{rank}.txt")) as f:
                    self.assertEqual(f.read(), "0 1 0", f"rank {rank}")

    def test_device_rows_keep_stock_exchange(self):
        from sglang_tpu.dp_sync_shm import ShmExchangeRegistry

        row = torch.zeros(WIDTH, dtype=torch.int64, device="meta")
        self.assertIsNone(ShmExchangeRegistry().get(group=None, local_row=row))


if __name__ == "__main__":
    import unittest

    unittest.main()
