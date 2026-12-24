"""CPU contracts of the ICI weight-update receiver (sglang_tpu.shared_slice)."""

import json
import os
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.platforms.interface import SRTPlatform, WeightUpdateReceiver
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import shared_slice
from sglang_tpu.tpu_platform import TpuSRTPlatform

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _pack(tensors):
    """The trainer's packing: int16 words, zero-padded regions."""
    regions = shared_slice.packed_regions(
        [t.numel() for t in tensors], [t.dtype for t in tensors]
    )
    pieces = []
    for tensor, (_, size) in zip(tensors, regions):
        words = tensor.reshape(-1).view(torch.int16)
        pieces += [words, words.new_zeros(size // 2 - words.numel())]
    return torch.cat(pieces)


class _FakeStore:
    def __init__(self):
        self.values = {}

    def set(self, key, value):
        self.values[key] = value.encode() if isinstance(value, str) else value

    def get(self, key):
        return self.values[key]

    def check(self, keys):
        return all(key in self.values for key in keys)

    def delete_key(self, key):
        del self.values[key]


class _FakeBackend:
    """Delivers queued packed buffers into the receiver's buffer, recording (src, tag)."""

    def __init__(self):
        self.pending, self.calls = [], []

    def recv(self, buffers, src, tag):
        self.calls.append((src, tag))
        [buffer] = buffers
        buffer.copy_(self.pending.pop(0))
        return self

    def wait(self):
        pass


class TestPackedRegions(CustomTestCase):
    def test_regions_are_whole_aligned_blocks(self):
        regions = shared_slice.packed_regions(
            [1, 2048, 2049, 0],
            [torch.float32, torch.bfloat16, torch.bfloat16, torch.float32],
        )
        # 4 B -> one block, 4096 B -> one block, 4098 B -> two blocks, empty -> still one block
        self.assertEqual(
            regions, [(0, 4096), (4096, 4096), (8192, 8192), (16384, 4096)]
        )


class TestSharedSliceReceiver(CustomTestCase):
    def test_receive_round_trips_tensors_and_names(self):
        backend, store = _FakeBackend(), _FakeStore()
        receiver = shared_slice.SharedSliceReceiver(
            backend, store, src_slice_rank=1, slice_rank=5
        )
        buckets = [
            [
                (
                    "model.layers.0.mlp.experts.4.down_proj.weight",
                    torch.randn(3, 5, dtype=torch.bfloat16),
                ),
                (
                    "model.layers.0.input_layernorm.weight",
                    torch.randn(7, dtype=torch.float32),
                ),
            ],
            [("lm_head.weight", torch.randn(2, 4096, dtype=torch.bfloat16))],
        ]
        for tag, bucket in enumerate(buckets, start=1):
            names, tensors = zip(*bucket)
            backend.pending.append(_pack(list(tensors)))
            store.set(shared_slice.bucket_names_key(1, 5, tag), json.dumps(list(names)))
            received = receiver.receive(
                ["names of trainer rank 0, ignored"] * len(bucket),
                [str(t.dtype).removeprefix("torch.") for t in tensors],
                [list(t.shape) for t in tensors],
                device="cpu",
            )
            self.assertEqual([name for name, _ in received], list(names))
            for (_, got), want in zip(received, tensors):
                self.assertEqual(got.dtype, want.dtype)
                self.assertTrue(
                    torch.equal(got.view(torch.int16), want.view(torch.int16))
                )
        # one tag per bucket, never reused, and each bucket's names are consumed
        self.assertEqual(backend.calls, [(1, 1), (1, 2)])
        self.assertEqual(store.values, {})

    def test_name_count_must_match_the_bucket(self):
        backend, store = _FakeBackend(), _FakeStore()
        receiver = shared_slice.SharedSliceReceiver(
            backend, store, src_slice_rank=0, slice_rank=4
        )
        tensor = torch.zeros(4, dtype=torch.float32)
        backend.pending.append(_pack([tensor]))
        store.set(shared_slice.bucket_names_key(0, 4, 1), json.dumps(["a", "b"]))
        with self.assertRaises(AssertionError):
            receiver.receive(["a"], ["float32"], [[4]], device="cpu")


class TestSliceEnvironment(CustomTestCase):
    def test_spec_parses_the_env_var(self):
        with patch.dict(os.environ, {shared_slice.ENV_VAR: "4,8,10.0.0.1:29600"}):
            self.assertEqual(
                shared_slice.spec(), shared_slice.SharedSlice(4, 8, "10.0.0.1", 29600)
            )
        with patch.dict(os.environ, {shared_slice.ENV_VAR: ""}):
            self.assertIsNone(shared_slice.spec())

    def test_enter_slice_env_swaps_in_the_slice_ranks(self):
        env = {
            "RANK": "2",
            "WORLD_SIZE": "4",
            "LOCAL_RANK": "2",
            "LOCAL_WORLD_SIZE": "4",
        }
        with patch.dict(os.environ, env):
            job = shared_slice.enter_slice_env(shared_slice.SharedSlice(4, 8, "h", 1))
            self.assertEqual(job, shared_slice.JobRank(rank=2, size=4))
            self.assertEqual(
                (
                    os.environ["RANK"],
                    os.environ["LOCAL_RANK"],
                    os.environ["WORLD_SIZE"],
                    os.environ["LOCAL_WORLD_SIZE"],
                ),
                ("6", "6", "8", "8"),
            )

    def test_enter_slice_env_on_a_further_host_keeps_the_host_device_index(self):
        """Slice ranks come in blocks of TORCH_TPU_DEVICES_PER_HOST per host, so the device
        torch_tpu pins to LOCAL_RANK is the slice rank modulo that; the slice rank itself
        carries the host's offset."""
        cases = [
            # (offset, size, job rank, job size, devices per host)
            #   -> (slice rank, local rank, local world size)
            ((8, 16, 3, 8, "8"), ("11", "3", "8")),  # a TP8 engine on host 1
            ((24, 32, 5, 8, "8"), ("29", "5", "8")),  # engine 1 of two, on host 3
            ((120, 128, 7, 8, "8"), ("127", "7", "8")),  # engine 7's last rank
            ((8, 16, 5, 8, "4"), ("13", "1", "4")),  # 4 devices per host: host 3
            ((52, 64, 3, 4, "8"), ("55", "7", "8")),  # engine 5 of eight TP4s
            ((17, 32, 0, 1, "8"), ("17", "1", "8")),  # a TP1 engine on host 2
        ]
        for (offset, size, job_rank, job_size, per_host), want in cases:
            env = {
                "RANK": str(job_rank),
                "WORLD_SIZE": str(job_size),
                "LOCAL_RANK": str(job_rank),
                "LOCAL_WORLD_SIZE": str(job_size),
                shared_slice.DEVICES_PER_HOST_ENV_VAR: per_host,
            }
            with (
                self.subTest(offset=offset, job_rank=job_rank),
                patch.dict(os.environ, env),
            ):
                job = shared_slice.enter_slice_env(
                    shared_slice.SharedSlice(offset, size, "h", 1)
                )
                self.assertEqual(job, shared_slice.JobRank(job_rank, job_size))
                self.assertEqual(
                    (
                        os.environ["RANK"],
                        os.environ["LOCAL_RANK"],
                        os.environ["WORLD_SIZE"],
                        os.environ["LOCAL_WORLD_SIZE"],
                    ),
                    (want[0], want[1], str(size), want[2]),
                )

    def test_enter_slice_env_refuses_an_engine_past_the_slice(self):
        """Checked before the env changes, so the worker fails at startup instead of waiting in
        the slice builder for a peer that never comes."""
        for offset, size, job_size in ((28, 32, 8), (-1, 8, 4), (0, 0, 1)):
            env = {
                "RANK": "0",
                "WORLD_SIZE": str(job_size),
                "LOCAL_RANK": "0",
                "LOCAL_WORLD_SIZE": str(job_size),
            }
            with (
                self.subTest(offset=offset, size=size, job_size=job_size),
                patch.dict(os.environ, env),
            ):
                with self.assertRaisesRegex(ValueError, shared_slice.ENV_VAR):
                    shared_slice.enter_slice_env(
                        shared_slice.SharedSlice(offset, size, "h", 1)
                    )
                self.assertEqual(
                    (os.environ["RANK"], os.environ["WORLD_SIZE"]), ("0", str(job_size))
                )


def _fake_torch_tpu(global_device_id):
    distributed = ModuleType("torch_tpu._internal.distributed")
    distributed.tpu_distributed = SimpleNamespace(
        global_device_id=global_device_id,
        create_process_group=lambda *args, **kwargs: object(),
    )
    return {
        "torch_tpu": ModuleType("torch_tpu"),
        "torch_tpu._internal": ModuleType("torch_tpu._internal"),
        "torch_tpu._internal.distributed": distributed,
    }


class TestJoinAcrossHosts(CustomTestCase):
    def _join_slice(self, shared, env, store):
        seen = {}

        def global_device_id():
            seen.update(
                {k: os.environ[k] for k in ("RANK", "LOCAL_RANK", "WORLD_SIZE")}
            )
            return 77

        with (
            patch.dict(os.environ, env),
            patch.dict(sys.modules, _fake_torch_tpu(global_device_id)),
            patch.object(shared_slice.dist, "TCPStore", return_value=store),
            patch.object(shared_slice, "PrefixStore", lambda prefix, s: s),
            patch.object(shared_slice, "_state", shared_slice._State()),
        ):
            os.environ.pop(shared_slice.DEVICES_PER_HOST_ENV_VAR, None)
            shared_slice.join(shared, shared_slice.enter_slice_env(shared))
            after = {
                k: os.environ[k]
                for k in (
                    "RANK",
                    "LOCAL_RANK",
                    "WORLD_SIZE",
                    "LOCAL_WORLD_SIZE",
                    "TORCH_TPU_JOB_DEVICE_IDS",
                )
            }
            return seen, after, shared_slice.receiver(int(env["RANK"]))

    def test_an_engine_on_a_further_host_joins_and_hears_from_its_posted_sender(self):
        """Engine 1 of two TP8 engines (offset 24 of 32), TP rank 5 on host 3: the runtime starts
        on device 5 of its host, the job's env comes back after the join, and the receiver
        takes the sender the trainer posted for slice rank 29."""
        store = _FakeStore()
        for rank in range(32):
            store.set(f"device:{rank}", str(1000 + rank))
        store.set(shared_slice.source_rank_key(29), "13")
        env = {
            "RANK": "5",
            "WORLD_SIZE": "8",
            "LOCAL_RANK": "5",
            "LOCAL_WORLD_SIZE": "8",
        }
        seen, after, receiver = self._join_slice(
            shared_slice.SharedSlice(24, 32, "h", 1), env, store
        )
        self.assertEqual(seen, {"RANK": "29", "LOCAL_RANK": "5", "WORLD_SIZE": "32"})
        self.assertEqual(store.get("device:29"), b"77")
        self.assertEqual(
            after,
            {
                "RANK": "5",
                "LOCAL_RANK": "5",
                "WORLD_SIZE": "8",
                "LOCAL_WORLD_SIZE": "8",
                # the job's devices in job order, this worker's own among them
                "TORCH_TPU_JOB_DEVICE_IDS": ",".join(
                    "77" if r == 5 else str(1024 + r) for r in range(8)
                ),
            },
        )
        self.assertEqual((receiver._src_slice_rank, receiver._slice_rank), (13, 29))

    def test_an_engine_over_two_hosts_gets_its_rank_within_the_host_back(self):
        """A TP16 engine at offset 32 of 64, TP rank 10: device 2 of the engine's second host;
        after the join LOCAL_RANK is the job's rank within its host and LOCAL_WORLD_SIZE one
        host's devices, as monkey_patch_torch_tpu_env sets them."""
        store = _FakeStore()
        for rank in range(64):
            store.set(f"device:{rank}", str(rank))
        env = {
            "RANK": "10",
            "WORLD_SIZE": "16",
            "LOCAL_RANK": "2",
            "LOCAL_WORLD_SIZE": "8",
        }
        seen, after, _ = self._join_slice(
            shared_slice.SharedSlice(32, 64, "h", 1), env, store
        )
        self.assertEqual(seen, {"RANK": "42", "LOCAL_RANK": "2", "WORLD_SIZE": "64"})
        self.assertEqual(
            after,
            {
                "RANK": "10",
                "LOCAL_RANK": "2",
                "WORLD_SIZE": "16",
                "LOCAL_WORLD_SIZE": "8",
                "TORCH_TPU_JOB_DEVICE_IDS": ",".join(
                    "77" if r == 42 else str(r) for r in range(32, 48)
                ),
            },
        )


class TestReceiverFactory(CustomTestCase):
    def test_other_backends_keep_torch_distributed_groups(self):
        self.assertIsNone(
            SRTPlatform.create_weight_update_receiver(None, "nccl", tp_rank=0)
        )
        self.assertIsNone(
            TpuSRTPlatform.create_weight_update_receiver(None, "gloo", tp_rank=0)
        )

    def test_shared_slice_backend_returns_the_receiver(self):
        with patch.object(
            shared_slice,
            "_state",
            shared_slice._State(backend=object(), store=_FakeStore(), slice_rank=6),
        ):
            receiver = TpuSRTPlatform.create_weight_update_receiver(
                None, shared_slice.BACKEND_NAME, tp_rank=2
            )
        self.assertIsInstance(receiver, WeightUpdateReceiver)
        self.assertEqual((receiver._src_slice_rank, receiver._slice_rank), (2, 6))

    def test_receiver_takes_the_source_the_trainer_posted(self):
        # a 2-rank trainer feeding a TP4 engine at slice ranks 2-5: TP rank 2 hears from slice rank 0
        store = _FakeStore()
        store.set(shared_slice.source_rank_key(4), "0")
        with patch.object(
            shared_slice,
            "_state",
            shared_slice._State(backend=object(), store=store, slice_rank=4),
        ):
            receiver = TpuSRTPlatform.create_weight_update_receiver(
                None, shared_slice.BACKEND_NAME, tp_rank=2
            )
        self.assertEqual((receiver._src_slice_rank, receiver._slice_rank), (0, 4))


if __name__ == "__main__":
    unittest.main()
