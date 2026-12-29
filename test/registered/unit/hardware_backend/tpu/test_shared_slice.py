"""CPU contracts of the ICI weight-update receiver (sglang_tpu.shared_slice)."""

import json
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from parameterized import parameterized

from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.hybrid_cache.hybrid_cache_controller import (
    HybridCacheController,
)
from sglang.srt.platforms.interface import SRTPlatform, WeightUpdateReceiver
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import shared_slice, worker_env
from sglang_tpu.patches import _prepare_tpu_env
from sglang_tpu.replica_group import ReplicaGroupCoordinator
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


def _validate_launch(
    pp,
    tp,
    *,
    nnodes=1,
    node_rank=0,
    storage=None,
    ray=False,
    encoder=False,
    mm_cache=False,
):
    shared_slice.validate_multi_engine_launch(
        SimpleNamespace(
            pp_size=pp,
            tp_size=tp,
            nnodes=nnodes,
            node_rank=node_rank,
            hicache_storage_backend=storage,
            use_ray=ray,
            encoder_only=encoder,
            enable_mm_global_cache=mm_cache,
        )
    )


class TestSliceEnvironment(CustomTestCase):
    @parameterized.expand(
        [
            ("SGLANG_ENABLE_NODE_LEADER_REQUEST_BROADCAST",),
            ("VERIFY_SPMD_SAFE",),
            ("SGLANG_ENABLE_RANK_CONSENSUS_CHECKER",),
        ]
    )
    def test_reject_world_groups_before_shared_startup(self, flag):
        with patch.dict(
            os.environ,
            {
                shared_slice.ENV_VAR: "2,4,h:1234",
                "SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE": "1",
                flag: "1",
                "TPU_WORKER_HOSTNAMES": "host0,host1,host2,host3",
                "TORCH_TPU_DEVICES_PER_HOST": "1",
                "TORCH_TPU_TOPOLOGY": "2,2,1",
                "RANK": "0",
                "WORLD_SIZE": "2",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, flag):
                _validate_launch(1, 2)
            with self.assertRaisesRegex(ValueError, flag):
                shared_slice.enter_slice_env(shared_slice.spec())
            self.assertEqual(os.environ["RANK"], "0")
            os.environ["SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE"] = "0"
            _validate_launch(1, 2)
            shared_slice.enter_slice_env(shared_slice.spec())

    def test_rejects_engine_local_ray_endpoints_and_world_wide_encoder_cache(self):
        with patch.dict(
            os.environ,
            {
                shared_slice.ENV_VAR: "0,8,h:1234",
                "SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE": "1",
                "TORCH_TPU_SLICEBUILDER_ADDRESSES": ",".join(
                    f"h:{8000 + i}" for i in range(8)
                ),
            },
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "use-ray"):
                _validate_launch(1, 4, ray=True)
            with self.assertRaisesRegex(ValueError, "enable-mm-global-cache"):
                _validate_launch(1, 4, encoder=True, mm_cache=True)
            _validate_launch(1, 1, encoder=True, mm_cache=True)
            _validate_launch(1, 4, encoder=True)

    def test_hicache_storage_rejected_at_startup_and_runtime(self):
        platform = TpuSRTPlatform()
        controllers = [
            (
                platform.get_hicache_controller_cls(backend, default=HiCacheController),
                HiCacheController,
            )
            for backend in ("torch_tpu", "tpu-sync")
        ] + [
            (
                platform.get_hybrid_cache_controller_cls("tpu-sync"),
                HybridCacheController,
            )
        ]
        with patch.dict(
            os.environ,
            {
                shared_slice.ENV_VAR: "0,8,h:1234",
                "SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE": "1",
                "TORCH_TPU_SLICEBUILDER_ADDRESSES": ",".join(
                    f"h:{8000 + i}" for i in range(8)
                ),
            },
            clear=True,
        ):
            _validate_launch(1, 4)
            with self.assertRaisesRegex(ValueError, "hicache-storage-backend"):
                _validate_launch(1, 4, storage="file")
            for cls, base in controllers:
                with (
                    self.subTest(controller=cls),
                    patch.object(base, "attach_storage_backend") as attach,
                ):
                    controller = object.__new__(cls)
                    with self.assertRaisesRegex(ValueError, "HiCache storage"):
                        controller.attach_storage_backend(storage_backend="file")
                    attach.assert_not_called()
                    with patch.dict(
                        os.environ, {"SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE": "0"}
                    ):
                        controller.attach_storage_backend(storage_backend="file")
                    attach.assert_called_once_with(storage_backend="file")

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
            "TPU_VISIBLE_DEVICES": "2",
        }
        with patch.dict(os.environ, env):
            job = shared_slice.enter_slice_env(shared_slice.SharedSlice(4, 8, "h", 1))
            self.assertEqual(job, shared_slice.JobRank(rank=2, size=4))
            self.assertEqual(os.environ["TPU_VISIBLE_DEVICES"], "2")
            self.assertEqual(
                (
                    os.environ["RANK"],
                    os.environ["LOCAL_RANK"],
                    os.environ["WORLD_SIZE"],
                    os.environ["LOCAL_WORLD_SIZE"],
                ),
                ("6", "6", "8", "8"),
            )


class TestMultiEngineSlice(CustomTestCase):
    def test_disable_local_store_before_worker_topology_discovery(self):
        with (
            patch.dict(
                os.environ,
                {
                    shared_slice.ENV_VAR: "4,8,h:1234",
                    "SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE": "1",
                    "TORCH_TPU_DEVICES_PER_HOST": "8",
                    "TORCH_TPU_SLICEBUILDER_ADDRESSES": ",".join(
                        f"localhost:{8000 + r}" for r in range(8)
                    ),
                    "RANK": "0",
                    "WORLD_SIZE": "2",
                },
                clear=True,
            ),
            patch(
                "sglang_tpu.patches._resolve_single_host_tpu_topology",
                side_effect=StopIteration,
            ) as discover,
        ):
            _prepare_tpu_env(2)
            self.assertEqual(os.environ["TORCH_TPU_DEVICES_PER_HOST"], "8")
            # Stop at the first possible TorchTPU import in the worker.
            with self.assertRaises(StopIteration):
                TpuSRTPlatform().init_backend()
            discover.assert_called_once_with(8)
            self.assertIsNone(os.getenv("TORCH_TPU_DEVICES_PER_HOST"))

    def test_worker_uses_physical_host_width_before_disabling_local_store(self):
        with patch.dict(
            os.environ,
            {
                shared_slice.ENV_VAR: "4,8,h:1234",
                "SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE": "1",
                "TPU_WORKER_HOSTNAMES": "host0,host1",
                "TORCH_TPU_DEVICES_PER_HOST": "4",
                "TPU_TOPOLOGY": "2x2x2",
                "TORCH_TPU_BASE_PORT": "8070",
                "RANK": "1",
                "WORLD_SIZE": "2",
            },
            clear=True,
        ):
            _prepare_tpu_env(2)
            shared_slice.enter_slice_env(shared_slice.spec())
            _prepare_tpu_env(8, resolve_single_host_topology=True)
            self.assertEqual(os.environ["LOCAL_RANK"], "1")
            self.assertEqual(os.environ["LOCAL_WORLD_SIZE"], "4")
            self.assertEqual(
                os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"].split(",")[5],
                "host1:8071",
            )
            self.assertIsNone(os.getenv("TORCH_TPU_DEVICES_PER_HOST"))

    def test_rejects_invalid_placements(self):
        for layout, reason in [
            ([(0, 0)], "Invalid"),
            ([(0, 3)], "Invalid"),
            ([(2, 4)], "Invalid"),
            ([(8, 2)], "Invalid"),
            ([(0, 4), (2, 2)], "Overlapping"),
            ([(0, 4), (6, 2)], "cover 6 of 8"),
        ]:
            with (
                self.subTest(layout=layout),
                self.assertRaisesRegex(ValueError, reason),
            ):
                shared_slice._validate_engine_placements(8, layout)

    def test_tp1_replaces_launcher_pin_with_physical_local_device(self):
        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE": "1",
                "TORCH_TPU_DEVICES_PER_HOST": "8",
                "TPU_WORKER_HOSTNAMES": "host0,host1",
                "TPU_VISIBLE_DEVICES": "0",
                "TPU_VISIBLE_CHIPS": "0",
                "RANK": "0",
                "WORLD_SIZE": "1",
            },
        ):
            # The second TP1 engine on host 1 owns device 1, not device 0 or 9.
            shared_slice.enter_slice_env(shared_slice.SharedSlice(9, 16, "h", 1))
            self.assertEqual(os.environ["LOCAL_RANK"], "1")
            self.assertEqual(os.environ["TPU_VISIBLE_DEVICES"], "1")
            self.assertEqual(os.environ["TPU_VISIBLE_CHIPS"], "1")

    def test_single_host_rejects_wrapping_device_ranks(self):
        with patch.dict(
            os.environ,
            {
                shared_slice.ENV_VAR: "4,8,h:1234",
                "SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE": "1",
                "TORCH_TPU_DEVICES_PER_HOST": "4",
                "TORCH_TPU_SLICEBUILDER_ADDRESSES": ",".join(
                    f"localhost:{8000 + r}" for r in range(8)
                ),
                "RANK": "0",
                "WORLD_SIZE": "2",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "TORCH_TPU_DEVICES_PER_HOST"):
                _validate_launch(1, 2)
            with self.assertRaisesRegex(ValueError, "TORCH_TPU_DEVICES_PER_HOST"):
                shared_slice.enter_slice_env(shared_slice.spec())

    def test_one_host_uses_slice_devices_and_one_rendezvous(self):
        addresses = ",".join(f"localhost:{8000 + r}" for r in range(8))
        bindings = []
        for offset, size in [(0, 4), (4, 2), (6, 2)]:
            env = {
                shared_slice.ENV_VAR: f"{offset},8,h:1234",
                "SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE": "1",
                "TORCH_TPU_DEVICES_PER_HOST": "8",
                "TPU_WORKER_HOSTNAMES": "",
                "TORCH_TPU_SLICEBUILDER_ADDRESSES": addresses,
            }
            cfg = SimpleNamespace(
                device="tpu",
                tp_size=size,
                pp_size=1,
                nnodes=1,
                dp_size=1,
                attn_dp_size=1,
                use_ray=False,
            )
            with (
                patch.dict(os.environ, env),
                patch(
                    "sglang.srt.arg_groups.model_override_base.resolving_view",
                    return_value=cfg,
                ),
            ):
                _validate_launch(cfg.pp_size, cfg.tp_size)
                _prepare_tpu_env(size)
                for rank in range(size):
                    worker_env.monkey_patch_torch_tpu_env(cfg, rank)
                    shared_slice.enter_slice_env(shared_slice.spec())
                    bindings.append(int(os.environ["LOCAL_RANK"]))
                    self.assertEqual(os.environ["LOCAL_WORLD_SIZE"], "8")
                    self.assertEqual(
                        os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"], addresses
                    )
        self.assertEqual(bindings, list(range(8)))

    def test_engine_rank_ranges_must_match_physical_hosts(self):
        with patch.dict(
            os.environ,
            {
                "SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE": "1",
                "TPU_WORKER_HOSTNAMES": "host0,host1",
                "TORCH_TPU_DEVICES_PER_HOST": "8",
                "TORCH_TPU_TOPOLOGY": "2,2,2,2",
            },
            clear=True,
        ):
            for host in (0, 1):
                os.environ["TPU_WORKER_ID"] = str(host)
                os.environ[shared_slice.ENV_VAR] = f"{8 * host},16,h:1234"
                _validate_launch(1, 8)
                # Splitting each TP8 over both hosts would bind both engines
                # to the same four devices on each host.
                with self.assertRaisesRegex(ValueError, "nnodes"):
                    _validate_launch(1, 8, nnodes=2, node_rank=host)
                os.environ[shared_slice.ENV_VAR] = "0,16,h:1234"
                _validate_launch(1, 16, nnodes=2, node_rank=host)
                with self.assertRaisesRegex(ValueError, "TPU_WORKER_ID"):
                    _validate_launch(1, 16, nnodes=2, node_rank=1 - host)
            os.environ[shared_slice.ENV_VAR] = "6,16,h:1234"
            with self.assertRaisesRegex(ValueError, "nnodes"):
                _validate_launch(1, 4)

    @parameterized.expand(
        [
            ("device_grid", {"TORCH_TPU_TOPOLOGY": "2,2,2,2"}),
            ("chip_grid", {"TPU_TOPOLOGY": "2x2x2"}),
        ]
    )
    def test_multihost_topology_survives_parent_and_worker(self, _, topology):
        with patch.dict(
            os.environ,
            {
                shared_slice.ENV_VAR: "8,16,h:1234",
                "SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE": "1",
                "TPU_WORKER_HOSTNAMES": "host0,host1",
                "TORCH_TPU_DEVICES_PER_HOST": "8",
                "TORCH_TPU_SLICEBUILDER_ADDRESSES": "localhost:1",
                "RANK": "0",
                "WORLD_SIZE": "4",
                **topology,
            },
            clear=True,
        ):
            os.environ["TPU_WORKER_ID"] = "1"
            _validate_launch(1, 4)
            _prepare_tpu_env(4)
            self.assertEqual(os.environ["TORCH_TPU_TOPOLOGY"], "2,2,2,2")
            shared_slice.enter_slice_env(shared_slice.spec())
            _prepare_tpu_env(16, resolve_single_host_topology=True)
            self.assertEqual(os.environ["TORCH_TPU_TOPOLOGY"], "2,2,2,2")
            endpoints = os.environ["TORCH_TPU_SLICEBUILDER_ADDRESSES"].split(",")
            self.assertEqual(len(endpoints), 16)
            self.assertEqual(endpoints[8], "host1:8070")

    @parameterized.expand(
        [
            ("missing", "", ""),
            ("partial", "2,2,1,2", ""),
            ("bad_shape", "4,4", ""),
            ("negative", "-2,-2,2,2", ""),
            ("bad_grid", "", "2x0x2"),
            ("indivisible", "", "2x2x3"),
            ("conflict", "2,2,2,2", "4x2x1"),
        ]
    )
    def test_rejects_invalid_multihost_topology(self, _, topology, chips):
        with patch.dict(
            os.environ,
            {
                shared_slice.ENV_VAR: "8,16,h:1234",
                "SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE": "1",
                "TPU_WORKER_HOSTNAMES": "host0,host1",
                "TORCH_TPU_DEVICES_PER_HOST": "8",
                "TORCH_TPU_TOPOLOGY": topology,
                "TPU_TOPOLOGY": chips,
            },
        ):
            with self.assertRaisesRegex(ValueError, "TOPOLOGY"):
                _validate_launch(1, 4)

    def test_missing_rendezvous_and_unbuffered_pipeline_are_rejected(self):
        with patch.dict(
            os.environ,
            {
                shared_slice.ENV_VAR: "2,4,h:1234",
                "SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE": "1",
                "SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF": "0",
                "TORCH_TPU_SLICEBUILDER_ADDRESSES": "localhost:1,localhost:2",
                "TPU_WORKER_HOSTNAMES": "",
            },
            clear=True,
        ):
            with self.assertRaisesRegex(ValueError, "SLICEBUILDER_ADDRESSES"):
                _validate_launch(1, 2)
            with self.assertRaisesRegex(ValueError, "BUFFERED_HANDOFF"):
                _validate_launch(2, 1)
            os.environ["SGLANG_TPU_ENABLE_PP_BUFFERED_HANDOFF"] = "1"
            with self.assertRaisesRegex(ValueError, "TP1"):
                _validate_launch(2, 2)
            os.environ["TPU_WORKER_HOSTNAMES"] = "host0,host1"
            os.environ["TORCH_TPU_DEVICES_PER_HOST"] = "2"
            os.environ["TORCH_TPU_TOPOLOGY"] = "2,1,1,2"
            os.environ["TPU_WORKER_ID"] = "1"
            _validate_launch(2, 1)

    def test_in_place_logits_gather_uses_engine_mesh(self):
        group = object.__new__(ReplicaGroupCoordinator)
        group.world_size = 2
        logits = torch.arange(6).reshape(2, 3)
        expected = torch.stack([logits, logits + 6])
        ops = {"all_gather": lambda x: torch.cat([x, x + 6], dim=-1)}
        with patch.object(group, "_forward_collective", lambda kind, _: ops[kind]):
            output = torch.empty_like(expected)
            self.assertIsNone(group.all_gather_into_tensor(output, logits))
            torch.testing.assert_close(output, expected)
            flat = torch.empty(4, 3, dtype=logits.dtype)
            group.all_gather_into_tensor(flat, logits)
            torch.testing.assert_close(flat, expected.flatten(0, 1))

    def test_all_workers_create_the_same_groups_but_borrow_only_local_groups(self):
        # One four-rank engine and two two-rank engines. The last round needs
        # a filler group (4, 5, 6, 7) that no engine may borrow.
        layout = [(0, 4)] * 4 + [(4, 2)] * 2 + [(6, 2)] * 2
        expected = [
            *((r,) for r in range(8)),
            (0, 1),
            (2, 3),
            (4, 5),
            (6, 7),
            (0, 2),
            (1, 3),
            (4, 5),
            (6, 7),
            (0, 1, 2, 3),
            (4, 5, 6, 7),
        ]
        store = _FakeStore()
        for rank, placement in enumerate(layout):
            store.set(f"engine_spec:{rank}", json.dumps(placement))
            store.set(f"device:{rank}", str(100 + rank))
        for rank, (offset, size) in enumerate(layout):
            env = {
                "SGLANG_TPU_SHARED_SLICE_MULTI_ENGINE": "1",
                "SGLANG_TPU_ICI_SLICE_ID": "example" if rank == 0 else "",
                "TORCH_TPU_DEVICES_PER_HOST": "2",
                "TPU_WORKER_HOSTNAMES": "host0,host1,host2,host3",
                "RANK": str(rank - offset),
                "WORLD_SIZE": str(size),
                "LOCAL_RANK": str(rank % 2),
                "LOCAL_WORLD_SIZE": "2",
            }
            with (
                self.subTest(rank=rank),
                patch.dict(os.environ, env),
                patch.object(shared_slice, "_distributed_backend") as backend,
                patch.object(shared_slice, "_state", shared_slice._State()),
                patch.object(shared_slice, "dist") as dist,
                patch.object(shared_slice, "PrefixStore"),
                patch.object(shared_slice, "default_pallas_mesh_to_engine") as mesh,
            ):
                backend.return_value.global_device_id.return_value = 100 + rank
                dist.TCPStore.return_value = store
                dist.is_initialized.return_value = False
                dist.new_group.side_effect = lambda ranks, **kw: tuple(ranks)
                shared = shared_slice.SharedSlice(offset, 8, "h", 1)
                job = shared_slice.enter_slice_env(shared)
                self.assertEqual(os.environ["RANK"], str(rank))
                self.assertEqual(os.environ["WORLD_SIZE"], "8")
                self.assertEqual(os.environ["LOCAL_RANK"], str(rank % 2))
                self.assertEqual(
                    os.environ["TORCH_TPU_TIER2_COMPILATION_CACHE"], "disabled"
                )
                shared_slice.join(shared, job)
                self.assertEqual(os.environ["RANK"], str(rank - offset))
                self.assertEqual(os.environ["WORLD_SIZE"], str(size))
                self.assertEqual(os.environ["LOCAL_RANK"], str(rank % 2))
                self.assertEqual(os.environ["SGLANG_TPU_ICI_SLICE_ID"], "example")
                world = tuple(range(offset, offset + size))
                self.assertEqual(
                    os.environ["TORCH_TPU_JOB_DEVICE_IDS"],
                    ",".join(str(100 + r) for r in world),
                )
                mesh.assert_called_once_with(world, size)
                self.assertEqual(
                    [tuple(c.args[0]) for c in dist.new_group.call_args_list], expected
                )
                session = shared_slice.get_engine_session()
                self.assertFalse(session.stage_local_mesh)
                self.assertEqual(
                    (session.rank_base, session.engine_size), (offset, size)
                )
                self.assertEqual(
                    set(session.device_groups),
                    {g for g in expected if rank in g and set(g) <= set(world)},
                )
                self.assertIs(
                    TpuSRTPlatform.get_group_coordinator_cls(None),
                    ReplicaGroupCoordinator,
                )
                self.assertEqual(
                    ReplicaGroupCoordinator.get_distributed_world_size(), size
                )
                shared_slice.clear_engine_session(session)
                self.assertIsNone(shared_slice.get_engine_session())
                self.assertTrue(shared_slice.joined())
                self.assertIs(shared_slice._state.store, store)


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
