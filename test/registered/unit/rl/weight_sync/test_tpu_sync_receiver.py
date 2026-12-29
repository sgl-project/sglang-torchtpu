# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for sglang_tpu.rl.weight_sync tpu-sync receiver and handlers."""

from __future__ import annotations

import gc
import hashlib
import sys
import tempfile
import threading
import time
import unittest
import weakref
from datetime import timedelta
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
import torch.distributed as dist
from parameterized import parameterized

from sglang.srt.managers.io_struct import PluginWeightUpdateReqInput
from sglang.srt.managers.scheduler_components.weight_updater import (
    PluginWeightUpdateContext,
    SchedulerWeightUpdaterManager,
    _WeightUpdateSession,
)
from sglang.srt.models.gpt_oss import GptOssForCausalLM
from sglang.srt.models.inkling import InklingForConditionalGeneration
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.rl.weight_sync import handlers, tpu_sync_receiver
from sglang_tpu.tpu_platform import TpuSRTPlatform

register_cpu_ci(est_time=80, suite="base-a-test-cpu")

# A standalone CPU test can share imports across fresh Gloo ranks without
# forking the threaded test process. Leave other test runners' settings alone.
_GLOO_START_METHOD = "spawn"
if __name__ == "__main__" and sys.platform == "linux":
    torch.multiprocessing.set_forkserver_preload(
        [
            "sglang.test.test_utils",
            "sglang.srt.models.inkling",
            "sglang_tpu.tpu_platform",
        ]
    )
    _GLOO_START_METHOD = "forkserver"


class _FakeSynchronizer:
    def __init__(self, tensors, *, parallelism: int, bind_ip: str) -> None:
        self.bound = tensors
        self.parallelism = parallelism
        self.bind_ip = bind_ip
        self.local_port = 41000
        self.listener_port = 42000
        self.events: list[str] = []

    def get_local_endpoints(self):
        return [{"endpoint": f"{self.bind_ip}:{self.local_port}"}]

    def bind_weights(self, tensors) -> None:
        self.bound = tensors
        self.events.append("bind")

    def wait_for_transfer_completion(self, sync_uuid: int) -> None:
        self.events.append(f"wait:{sync_uuid}")

    def h2d(self) -> None:
        self.events.append("h2d")

    def unbind_weights(self) -> None:
        self.bound = None
        self.events.append("unbind")

    def shutdown(self) -> None:
        self.events.append("shutdown")


class _FakeControllerClient:
    def __init__(self) -> None:
        self.registrations: list[dict] = []

    def register_work_unit(
        self, unit_id, data_addrs, ctrl_addr, *, mesh_shape, variables, mesh_axes
    ) -> None:
        self.registrations.append(
            {
                "unit_id": unit_id,
                "data_addrs": data_addrs,
                "ctrl_addr": ctrl_addr,
                "mesh_shape": mesh_shape,
                "variables": variables,
                "mesh_axes": mesh_axes,
            }
        )


def _gloo_install_worker(
    rank: int,
    world: int,
    rendezvous: str,
    release_staging_hbm: bool,
    mode: str,
) -> None:
    shapes = {
        "model.language_model.embed_tokens.weight": [1024, 1024],
        "model.language_model.layers.0.linear_attn.in_proj_qkv.weight": [512, 1024],
        "model.language_model.layers.0.self_attn.k_proj.weight": [32, 1024],
        "model.language_model.layers.0.input_layernorm.weight": [1024],
        "model.language_model.layers.0.mlp.experts.gate_up_proj": [8, 16, 32],
    }
    if mode == "unroll_error":
        # Place a gathered weight after the expert, including in sorted manifests.
        shapes["model.language_model.layers.1.self_attn.q_proj.weight"] = shapes.pop(
            "model.language_model.embed_tokens.weight"
        )
    dtypes = {name: "bfloat16" for name in shapes}

    def _make_full(name: str, step: int) -> torch.Tensor:
        seed = int.from_bytes(
            hashlib.sha256(f"{name}:{step}".encode()).digest()[:4], "big"
        )
        gen = torch.Generator().manual_seed(seed)
        return torch.randn(shapes[name], generator=gen, dtype=torch.bfloat16)

    dist.init_process_group(
        "gloo",
        init_method=rendezvous,
        rank=rank,
        world_size=world,
        timeout=timedelta(seconds=30),
    )
    try:
        tp_cpu_group = dist.group.WORLD
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        ctx = PluginWeightUpdateContext(
            runners=[("target", SimpleNamespace(model=model))],
            tp_rank=rank,
            tp_size=world,
            state={},
        )
        parallel = _parallel(
            ep_size=world,
            ep_rank=rank,
            tp_group=SimpleNamespace(device_group=tp_cpu_group, cpu_group=tp_cpu_group),
        )
        gather_calls = 0
        orig_gather = tpu_sync_receiver.dist.all_gather_into_tensor

        def _tracked_gather(*args, **kwargs):
            nonlocal gather_calls
            gather_calls += 1
            return orig_gather(*args, **kwargs)

        with (
            patch.object(handlers, "get_parallel", return_value=parallel),
            patch.object(handlers, "get_exec", return_value=_exec_config()),
            patch.object(
                tpu_sync_receiver,
                "_new_weight_synchronizer",
                side_effect=lambda tensors, *, parallelism, bind_ip: _FakeSynchronizer(
                    [[t] for t in tensors], parallelism=parallelism, bind_ip=bind_ip
                ),
            ),
            patch.object(
                tpu_sync_receiver,
                "_controller_client",
                return_value=_FakeControllerClient(),
            ),
            patch.object(
                tpu_sync_receiver, "_unit_id", side_effect=lambda j, r: f"{j}/{r}"
            ),
            patch.object(
                tpu_sync_receiver, "_variable_metadata", side_effect=lambda **kw: kw
            ),
            patch.object(
                tpu_sync_receiver.dist,
                "all_gather_into_tensor",
                side_effect=_tracked_gather,
            ),
        ):
            if not (mode == "missing_receiver" and rank == 1):
                handlers.init_receiver(
                    context=ctx,
                    payload={
                        "controller_address": "127.0.0.1:50000",
                        "job_name": "engine-0",
                        "weight_shapes": shapes,
                        "weight_dtypes": dtypes,
                        "bind_ip": "127.0.0.1",
                        "release_staging_hbm": release_staging_hbm,
                    },
                )
                receiver = ctx.state[handlers._RECEIVER_KEY]["engine-0"]
                assert receiver.tp_gathered_count == 2, receiver.tp_gathered_count
            else:
                receiver = None

            if mode == "ok":
                for step in (1, 2):
                    if release_staging_hbm or step == 1:
                        handlers.prepare_receive(
                            context=ctx, payload={"sync_uuid": step}
                        )
                    for idx, spec in enumerate(receiver._specs):
                        full = _make_full(spec.name, step)
                        if spec.gather_on_tp:
                            shard = full.shape[0] // world
                            receiver._staging[idx].copy_(
                                full[rank * shard : (rank + 1) * shard]
                            )
                        elif spec.first_expert is not None:
                            local_e = full.shape[0] // world
                            receiver._staging[idx].copy_(
                                full[rank * local_e : (rank + 1) * local_e]
                            )
                        else:
                            receiver._staging[idx].copy_(full)
                    got = dict(
                        handlers.install(context=ctx, payload={"sync_uuid": step})
                    )
                    for name in shapes:
                        full = _make_full(name, step)
                        if "experts" in name:
                            local_e = full.shape[0] // world
                            expected = dict(
                                tpu_sync_receiver.unroll_grouped_expert(
                                    name,
                                    full[rank * local_e : (rank + 1) * local_e],
                                    first_expert=rank * local_e,
                                )
                            )
                            for key, exp_t in expected.items():
                                assert torch.equal(got[key], exp_t), key
                        else:
                            assert torch.equal(got[name], full), name
                assert gather_calls == 4, gather_calls
            else:
                caught: Exception | None = None
                if mode == "missing_receiver":
                    try:
                        handlers.install(context=ctx, payload={"sync_uuid": 1})
                    except Exception as exc:
                        caught = exc
                    assert gather_calls == 0, gather_calls
                    if rank == 1:
                        assert isinstance(caught, RuntimeError), caught
                        assert "init_receiver" in str(caught), caught
                    else:
                        assert isinstance(caught, RuntimeError), caught
                        assert "peer TP rank" in str(caught), caught
                        assert "tp_rank=1" in str(caught), caught
                elif mode == "timeout":
                    if rank == 1:
                        with patch.object(
                            receiver._synchronizer,
                            "wait_for_transfer_completion",
                            side_effect=TimeoutError("sim wait timeout"),
                        ):
                            try:
                                handlers.install(context=ctx, payload={"sync_uuid": 1})
                            except Exception as exc:
                                caught = exc
                        assert isinstance(caught, TimeoutError), caught
                    else:
                        try:
                            handlers.install(context=ctx, payload={"sync_uuid": 1})
                        except Exception as exc:
                            caught = exc
                        assert isinstance(caught, RuntimeError), caught
                        assert "peer TP rank" in str(caught), caught
                    assert gather_calls == 0, gather_calls
                elif mode == "unroll_error":
                    with patch.object(
                        tpu_sync_receiver,
                        "unroll_grouped_expert",
                        wraps=tpu_sync_receiver.unroll_grouped_expert,
                    ) as unroll:
                        if rank == 1:
                            unroll.side_effect = RuntimeError("sim expert failure")
                        try:
                            handlers.install(context=ctx, payload={"sync_uuid": 1})
                        except Exception as exc:
                            caught = exc
                    assert isinstance(caught, RuntimeError), caught
                    expected = (
                        "sim expert failure" if rank == 1 else "Skipping TP all_gather"
                    )
                    assert expected in str(caught), caught
                    assert gather_calls == 0, gather_calls
                elif mode == "alloc_oom":
                    if rank == 1:
                        orig_empty = torch.empty

                        def _oom(size, *args, **kwargs):
                            if isinstance(size, (list, tuple)) and list(size) == [
                                1024,
                                1024,
                            ]:
                                raise RuntimeError("sim output OOM")
                            return orig_empty(size, *args, **kwargs)

                        with patch.object(
                            tpu_sync_receiver.torch, "empty", side_effect=_oom
                        ):
                            try:
                                handlers.install(context=ctx, payload={"sync_uuid": 1})
                            except Exception as exc:
                                caught = exc
                        assert isinstance(caught, RuntimeError), caught
                        assert "sim output OOM" in str(caught), caught
                    else:
                        try:
                            handlers.install(context=ctx, payload={"sync_uuid": 1})
                        except Exception as exc:
                            caught = exc
                        assert isinstance(caught, RuntimeError), caught
                        assert "Skipping TP all_gather" in str(caught), caught
                    assert gather_calls == 0, gather_calls

            # Mirrors SchedulerWeightUpdaterManager._agree_across_tp_ranks() on the
            # same tp_cpu_group to prove no stray/mismatched collective remains.
            outcomes: list[tuple[int, str | None]] = [(0, None)] * world
            dist.all_gather_object(
                outcomes,
                (rank, None if mode == "ok" else f"err-{rank}"),
                group=tp_cpu_group,
            )
            assert [r for r, _ in outcomes] == list(range(world)), outcomes
    finally:
        dist.destroy_process_group()


def _parallel(
    *,
    pp_size: int = 1,
    ep_size: int = 1,
    ep_rank: int = 0,
    tp_group: object = None,
):
    if tp_group is None:
        tp_group = SimpleNamespace(device_group=None, cpu_group=None)
    return SimpleNamespace(
        pp_size=pp_size,
        moe_ep_size=ep_size,
        moe_ep_rank=ep_rank,
        tp_group=tp_group,
    )


def _exec_config(*, ep_join_mode: str | None = None):
    return SimpleNamespace(moe=SimpleNamespace(ep_join_mode=ep_join_mode))


class TestTpuSyncReceiverAndHandlers(CustomTestCase):
    def test_parse_dtype(self) -> None:
        self.assertIs(tpu_sync_receiver.parse_dtype("bfloat16"), torch.bfloat16)
        self.assertIs(tpu_sync_receiver.parse_dtype("torch.float32"), torch.float32)
        with self.assertRaises(ValueError):
            tpu_sync_receiver.parse_dtype("not_a_dtype")

    def test_qwen35_gdn_receive_specs(self) -> None:
        spec_alog = tpu_sync_receiver.build_receive_spec(
            "model.language_model.layers.0.linear_attn.A_log",
            [16],
            "float32",
            ep_size=1,
            ep_rank=0,
        )
        self.assertIs(spec_alog.dtype, torch.float32)
        self.assertEqual(spec_alog.local_shape, [16])
        self.assertEqual(spec_alog.mesh_shape, [1])
        self.assertEqual(spec_alog.sharding_spec, [""])
        self.assertIsNone(spec_alog.first_expert)

        spec_conv = tpu_sync_receiver.build_receive_spec(
            "model.language_model.layers.0.linear_attn.conv1d.weight",
            [6144, 1, 4],
            "bfloat16",
            ep_size=1,
            ep_rank=0,
        )
        self.assertEqual(spec_conv.local_shape, [6144, 1, 4])
        self.assertEqual(spec_conv.mesh_shape, [1, 1, 1])
        self.assertIsNone(spec_conv.first_expert)

    def test_qwen35_moe_ep_receive_and_unroll(self) -> None:
        spec_gu = tpu_sync_receiver.build_receive_spec(
            "model.language_model.layers.0.mlp.experts.gate_up_proj",
            [256, 1024, 2048],
            "bfloat16",
            ep_size=4,
            ep_rank=2,
        )
        self.assertEqual(spec_gu.local_shape, [64, 1024, 2048])
        self.assertEqual(spec_gu.mesh_shape, [4, 1, 1])
        self.assertEqual(spec_gu.sharding_spec, ["tp", "", ""])
        self.assertEqual(spec_gu.global_shard_indices, [2])
        self.assertEqual(spec_gu.first_expert, 128)

        fake_gu = torch.arange(2 * 4 * 3, dtype=torch.bfloat16).reshape(2, 4, 3)
        unrolled = tpu_sync_receiver.unroll_grouped_expert(
            "model.language_model.layers.0.mlp.experts.gate_up_proj",
            fake_gu,
            first_expert=128,
        )
        self.assertEqual(
            [n for n, _ in unrolled],
            [
                "model.language_model.layers.0.mlp.experts.128.gate_proj.weight",
                "model.language_model.layers.0.mlp.experts.128.up_proj.weight",
                "model.language_model.layers.0.mlp.experts.129.gate_proj.weight",
                "model.language_model.layers.0.mlp.experts.129.up_proj.weight",
            ],
        )
        self.assertTrue(torch.equal(unrolled[0][1], fake_gu[0, :2, :]))
        self.assertTrue(torch.equal(unrolled[1][1], fake_gu[0, 2:, :]))

        fake_down = torch.arange(2 * 3 * 2, dtype=torch.bfloat16).reshape(2, 3, 2)
        unrolled_d = tpu_sync_receiver.unroll_grouped_expert(
            "model.language_model.layers.0.mlp.experts.down_proj",
            fake_down,
            first_expert=128,
        )
        self.assertEqual(
            [n for n, _ in unrolled_d],
            [
                "model.language_model.layers.0.mlp.experts.128.down_proj.weight",
                "model.language_model.layers.0.mlp.experts.129.down_proj.weight",
            ],
        )
        self.assertTrue(torch.equal(unrolled_d[1][1], fake_down[1]))

        with self.assertRaisesRegex(ValueError, "not divisible by ep_size = 3"):
            tpu_sync_receiver.build_receive_spec(
                "model.language_model.layers.0.mlp.experts.down_proj",
                [256, 2048, 512],
                "bfloat16",
                ep_size=3,
                ep_rank=0,
            )

    def test_non_expert_tp_shard_receive_specs(self) -> None:
        spec_2d = tpu_sync_receiver.build_receive_spec(
            "model.language_model.layers.0.linear_attn.in_proj_qkv.weight",
            [1024, 512],
            "bfloat16",
            ep_size=1,
            ep_rank=0,
            tp_size=4,
            tp_rank=2,
        )
        self.assertEqual(spec_2d.local_shape, [256, 512])
        self.assertEqual(spec_2d.mesh_shape, [4, 1])
        self.assertEqual(spec_2d.sharding_spec, ["tp", ""])
        self.assertEqual(spec_2d.global_shard_indices, [2])
        self.assertTrue(spec_2d.gather_on_tp)
        self.assertIsNone(spec_2d.first_expert)

        spec_1d = tpu_sync_receiver.build_receive_spec(
            "model.language_model.big_vector",
            [262144],
            "float32",
            ep_size=1,
            ep_rank=0,
            tp_size=4,
            tp_rank=1,
        )
        self.assertEqual(spec_1d.local_shape, [65536])
        self.assertEqual(spec_1d.mesh_shape, [4])
        self.assertEqual(spec_1d.sharding_spec, ["tp"])
        self.assertEqual(spec_1d.global_shard_indices, [1])
        self.assertTrue(spec_1d.gather_on_tp)

        # Invalid tp_rank is rejected for TP-sharded non-expert tensors.
        with self.assertRaisesRegex(ValueError, "tp_rank must be in"):
            tpu_sync_receiver.build_receive_spec(
                "model.language_model.layers.0.self_attn.q_proj.weight",
                [1024, 512],
                "bfloat16",
                ep_size=1,
                ep_rank=0,
                tp_size=4,
                tp_rank=4,
            )

    @parameterized.expand(
        [
            ("below_threshold", "small", [1024, 511], "bfloat16", 1, 4, True),
            ("indivisible_dim0", "indivisible", [1025, 1024], "bfloat16", 1, 4, True),
            ("tp1", "tp1", [1024, 512], "bfloat16", 1, 1, True),
            (
                "grouped_expert_ep1",
                "model.layers.0.mlp.experts.gate_up_proj",
                [64, 1024, 1024],
                "bfloat16",
                1,
                4,
                True,
            ),
            (
                "grouped_expert_ep4_unrolled_false",
                "model.layers.0.mlp.experts.gate_up_proj",
                [64, 1024, 1024],
                "bfloat16",
                4,
                4,
                False,
            ),
        ]
    )
    def test_non_expert_tp_shard_fallbacks(
        self,
        _case: str,
        name: str,
        shape: list[int],
        dtype: str,
        ep_size: int,
        tp_size: int,
        unroll: bool,
    ) -> None:
        spec = tpu_sync_receiver.build_receive_spec(
            name,
            shape,
            dtype,
            ep_size=ep_size,
            ep_rank=0,
            tp_size=tp_size,
            tp_rank=0,
            unroll_grouped_experts=unroll,
        )
        self.assertFalse(spec.gather_on_tp)

    @parameterized.expand(
        [
            ("missing_device_group", False, True),
            ("missing_cpu_group", True, False),
        ]
    )
    def test_tp_sharded_receiver_requires_tp_groups(
        self, _case: str, has_device_group: bool, has_cpu_group: bool
    ) -> None:
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        payload = {
            "controller_address": "127.0.0.1:50000",
            "job_name": "engine-0",
            "weight_shapes": {"proj.weight": [1024, 512]},
            "weight_dtypes": {"proj.weight": "bfloat16"},
            "bind_ip": "127.0.0.1",
        }
        bad_group = SimpleNamespace(
            device_group=object() if has_device_group else None,
            cpu_group=object() if has_cpu_group else None,
        )
        ctx = PluginWeightUpdateContext(
            runners=[("target", SimpleNamespace(model=model))],
            tp_rank=0,
            tp_size=2,
            state={},
        )
        with (
            patch.object(
                handlers, "get_parallel", return_value=_parallel(tp_group=bad_group)
            ),
            patch.object(handlers, "get_exec", return_value=_exec_config()),
        ):
            with self.assertRaisesRegex(
                ValueError, "requires both tp_device_group and tp_cpu_group"
            ):
                handlers.init_receiver(context=ctx, payload=payload)

    def test_tp_sharded_receive_reconstructs_weights_and_checks_peer_errors(
        self,
    ) -> None:
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        full_weight = (
            torch.arange(1024 * 512, dtype=torch.float32)
            .to(torch.bfloat16)
            .reshape(1024, 512)
        )
        tiny_bias = torch.arange(8, dtype=torch.float32)
        dev_group = object()
        cpu_group = object()
        fake_ctrl = _FakeControllerClient()
        ctx = PluginWeightUpdateContext(
            runners=[("target", SimpleNamespace(model=model))],
            tp_rank=1,
            tp_size=2,
            state={},
        )
        gathered_groups: list[object] = []

        def _fake_all_gather(output, input_tensor, group):
            gathered_groups.append(group)
            output.copy_(full_weight)
            torch.testing.assert_close(input_tensor, full_weight[512:])

        def _fake_agree(outputs, obj, group):
            self.assertIs(group, cpu_group)
            outputs[:] = [(obj[0], None), obj]

        with (
            patch.object(
                handlers,
                "get_parallel",
                return_value=_parallel(
                    tp_group=SimpleNamespace(
                        device_group=dev_group, cpu_group=cpu_group
                    )
                ),
            ),
            patch.object(handlers, "get_exec", return_value=_exec_config()),
            patch.object(
                tpu_sync_receiver,
                "_new_weight_synchronizer",
                side_effect=lambda tensors, *, parallelism, bind_ip: _FakeSynchronizer(
                    [[t] for t in tensors], parallelism=parallelism, bind_ip=bind_ip
                ),
            ),
            patch.object(
                tpu_sync_receiver, "_controller_client", return_value=fake_ctrl
            ),
            patch.object(
                tpu_sync_receiver, "_unit_id", side_effect=lambda j, r: f"{j}/{r}"
            ),
            patch.object(
                tpu_sync_receiver, "_variable_metadata", side_effect=lambda **kw: kw
            ),
            patch.object(
                tpu_sync_receiver.dist,
                "all_gather_into_tensor",
                side_effect=_fake_all_gather,
            ),
            patch.object(
                tpu_sync_receiver.dist,
                "all_gather_object",
                side_effect=_fake_agree,
            ),
        ):
            handlers.init_receiver(
                context=ctx,
                payload={
                    "controller_address": "127.0.0.1:50000",
                    "job_name": "engine-0",
                    "weight_shapes": {"a.weight": [1024, 512], "b.bias": [8]},
                    "weight_dtypes": {"a.weight": "bfloat16", "b.bias": "float32"},
                    "bind_ip": "127.0.0.1",
                    "release_staging_hbm": True,
                },
            )
            reg_vars = fake_ctrl.registrations[0]["variables"]
            self.assertEqual(reg_vars[0]["mesh_shape"], [2, 1])
            self.assertEqual(reg_vars[0]["sharding_spec"], ["tp", ""])
            self.assertEqual(reg_vars[0]["global_shard_indices"], [1])
            self.assertEqual(reg_vars[1]["mesh_shape"], [1])
            self.assertEqual(reg_vars[1]["sharding_spec"], [""])

            receiver = ctx.state[handlers._RECEIVER_KEY]["engine-0"]
            receiver._staging[0].copy_(full_weight[512:])
            receiver._staging[1].copy_(tiny_bias)
            weights = dict(handlers.install(context=ctx, payload={"sync_uuid": 1}))
            self.assertEqual(gathered_groups, [dev_group])
            torch.testing.assert_close(weights["a.weight"], full_weight)
            torch.testing.assert_close(weights["b.bias"], tiny_bias)
            self.assertIsNone(receiver._staging)

            # Peer failure before gather skips ICI all_gather_into_tensor instead of hanging.
            gathered_groups.clear()
            handlers.prepare_receive(context=ctx, payload={"sync_uuid": 2})

            def _peer_failed(outputs, obj, group):
                self.assertIs(group, cpu_group)
                peer_err = "tp_rank=0: timed out" if obj[0] is None else None
                outputs[:] = [(obj[0], peer_err), obj]

            with patch.object(
                tpu_sync_receiver.dist,
                "all_gather_object",
                side_effect=_peer_failed,
            ):
                with self.assertRaisesRegex(
                    RuntimeError, "peer TP rank.*tp_rank=0: timed out"
                ):
                    handlers.install(context=ctx, payload={"sync_uuid": 2})
            self.assertEqual(gathered_groups, [])

            # Local failure still notifies peers and re-raises its original exception type.
            handlers.prepare_receive(context=ctx, payload={"sync_uuid": 3})
            seen_local: list[str | None] = []

            def _capture_local(outputs, obj, group):
                self.assertIs(group, cpu_group)
                if obj[1] is not None:
                    seen_local.append(obj[1])
                outputs[:] = [(obj[0], None), obj]

            with (
                patch.object(
                    receiver._synchronizer,
                    "wait_for_transfer_completion",
                    side_effect=TimeoutError("local wait timeout"),
                ),
                patch.object(
                    tpu_sync_receiver.dist,
                    "all_gather_object",
                    side_effect=_capture_local,
                ),
            ):
                with self.assertRaisesRegex(TimeoutError, "local wait timeout"):
                    handlers.install(context=ctx, payload={"sync_uuid": 3})
            self.assertEqual(gathered_groups, [])
            self.assertEqual(seen_local, ["tp_rank=1: local wait timeout"])

    def test_tp_sharded_receive_syncs_output_alloc_failure(self) -> None:
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        dev_group = object()
        cpu_group = object()
        ctx = PluginWeightUpdateContext(
            runners=[("target", SimpleNamespace(model=model))],
            tp_rank=0,
            tp_size=2,
            state={},
        )
        seen_local: list[str | None] = []
        gathered_groups: list[object] = []
        orig_empty = torch.empty

        def _oom_on_full(size, *args, **kwargs):
            if list(size) == [1024, 512]:
                raise RuntimeError("simulated HBM OOM on gathered output")
            return orig_empty(size, *args, **kwargs)

        def _capture_local(outputs, obj, group):
            self.assertIs(group, cpu_group)
            if obj[1] is not None:
                seen_local.append(obj[1])
            outputs[:] = [obj, (obj[0], None)]

        with (
            patch.object(
                handlers,
                "get_parallel",
                return_value=_parallel(
                    tp_group=SimpleNamespace(
                        device_group=dev_group, cpu_group=cpu_group
                    )
                ),
            ),
            patch.object(handlers, "get_exec", return_value=_exec_config()),
            patch.object(
                tpu_sync_receiver,
                "_new_weight_synchronizer",
                side_effect=lambda tensors, *, parallelism, bind_ip: _FakeSynchronizer(
                    [[t] for t in tensors], parallelism=parallelism, bind_ip=bind_ip
                ),
            ),
            patch.object(
                tpu_sync_receiver,
                "_controller_client",
                return_value=_FakeControllerClient(),
            ),
            patch.object(
                tpu_sync_receiver, "_unit_id", side_effect=lambda j, r: f"{j}/{r}"
            ),
            patch.object(
                tpu_sync_receiver, "_variable_metadata", side_effect=lambda **kw: kw
            ),
            patch.object(
                tpu_sync_receiver.dist,
                "all_gather_into_tensor",
                side_effect=lambda *a, **kw: gathered_groups.append(kw.get("group")),
            ),
            patch.object(
                tpu_sync_receiver.dist,
                "all_gather_object",
                side_effect=_capture_local,
            ),
        ):
            handlers.init_receiver(
                context=ctx,
                payload={
                    "controller_address": "127.0.0.1:50000",
                    "job_name": "engine-0",
                    "weight_shapes": {"a.weight": [1024, 512]},
                    "weight_dtypes": {"a.weight": "bfloat16"},
                    "bind_ip": "127.0.0.1",
                    "release_staging_hbm": True,
                },
            )
            with patch.object(
                tpu_sync_receiver.torch, "empty", side_effect=_oom_on_full
            ):
                with self.assertRaisesRegex(RuntimeError, "simulated HBM OOM"):
                    handlers.install(context=ctx, payload={"sync_uuid": 1})
            self.assertEqual(gathered_groups, [])
            self.assertEqual(
                seen_local, ["tp_rank=0: simulated HBM OOM on gathered output"]
            )

    @parameterized.expand(
        [
            ("world2_ok_release", 2, True, "ok"),
            ("world4_ok_persistent", 4, False, "ok"),
            ("world4_missing_receiver", 4, True, "missing_receiver"),
            ("world4_timeout", 4, True, "timeout"),
            ("world4_alloc_oom", 4, True, "alloc_oom"),
            ("world2_unroll_error", 2, True, "unroll_error"),
        ]
    )
    @unittest.skipUnless(dist.is_gloo_available(), "requires Gloo")
    def test_tp_sharded_install_gloo_coordination(
        self, _case: str, world: int, release_staging_hbm: bool, mode: str
    ) -> None:
        with tempfile.TemporaryDirectory(prefix="tpu-sync-tp-gloo-") as directory:
            spawn_ctx = torch.multiprocessing.start_processes(
                _gloo_install_worker,
                args=(
                    world,
                    (Path(directory) / "store").as_uri(),
                    release_staging_hbm,
                    mode,
                ),
                nprocs=world,
                start_method=_GLOO_START_METHOD,
                join=False,
            )
            deadline = time.monotonic() + 90
            try:
                while not spawn_ctx.join(timeout=1):
                    if time.monotonic() >= deadline:
                        self.fail(
                            f"Gloo TP sync coordination ({_case}) exceeded 90 seconds"
                        )
            finally:
                for process in spawn_ctx.processes:
                    if process.is_alive():
                        process.terminate()
                    process.join(timeout=5)
                    if process.is_alive():
                        process.kill()
                        process.join(timeout=5)

    @parameterized.expand(
        [
            ("ep1", 1, 0, 32),
            ("ep4", 4, 2, 8),
        ]
    )
    def test_gpt_oss_fused_moe_ep_receive_specs(
        self, _name: str, ep_size: int, ep_rank: int, expected_local: int
    ) -> None:
        spec_gu = tpu_sync_receiver.build_receive_spec(
            "model.layers.0.mlp.experts.gate_up_proj",
            [32, 2880, 5760],
            "bfloat16",
            ep_size=ep_size,
            ep_rank=ep_rank,
            unroll_grouped_experts=False,
        )
        self.assertEqual(spec_gu.local_shape, [expected_local, 2880, 5760])
        self.assertIsNone(spec_gu.first_expert)
        self.assertEqual(
            spec_gu.mesh_shape, [ep_size, 1, 1] if ep_size > 1 else [1, 1, 1]
        )
        self.assertEqual(
            spec_gu.sharding_spec, ["tp", "", ""] if ep_size > 1 else ["", "", ""]
        )

        spec_bias = tpu_sync_receiver.build_receive_spec(
            "model.layers.0.mlp.experts.gate_up_proj_bias",
            [32, 5760],
            "bfloat16",
            ep_size=ep_size,
            ep_rank=ep_rank,
            unroll_grouped_experts=False,
        )
        self.assertEqual(spec_bias.local_shape, [expected_local, 5760])
        self.assertIsNone(spec_bias.first_expert)
        self.assertEqual(spec_bias.mesh_shape, [ep_size, 1] if ep_size > 1 else [1, 1])
        self.assertEqual(
            spec_bias.sharding_spec, ["tp", ""] if ep_size > 1 else ["", ""]
        )

    def test_gpt_oss_accepts_grouped_expert_keys(self) -> None:
        model = MagicMock(spec=GptOssForCausalLM)
        self.assertTrue(tpu_sync_receiver._accepts_grouped_expert_keys(model))

    def test_inkling_fused_parameters_receive_per_expert_updates(self) -> None:
        model = InklingForConditionalGeneration.__new__(InklingForConditionalGeneration)
        torch.nn.Module.__init__(model)
        model.text_config = SimpleNamespace(
            n_routed_experts=4, inference_moe_w13_interleaved=False
        )
        model.llm = torch.nn.Module()
        model.llm.mlp = torch.nn.Module()
        experts = model.llm.mlp.experts = torch.nn.Module()
        experts.moe_ep_size = 2
        experts.moe_ep_rank = 1
        experts.moe_tp_rank = 0
        experts.w13_weight = torch.nn.Parameter(torch.zeros(2, 4, 3))
        experts.w2_weight = torch.nn.Parameter(torch.zeros(2, 3, 2))

        def weight_loader_fused(*args, **kwargs):
            self.fail("Inkling loads online updates by expert id")

        experts.w13_weight.weight_loader = weight_loader_fused
        prefix = "model.llm.mlp.experts"
        shapes = {f"{prefix}.down_proj": [4, 3, 2], f"{prefix}.gate_up_proj": [4, 4, 3]}
        with (
            patch.object(
                tpu_sync_receiver, "_new_weight_synchronizer", _FakeSynchronizer
            ),
            patch.object(tpu_sync_receiver, "_controller_client"),
            patch.object(tpu_sync_receiver, "_unit_id"),
            patch.object(tpu_sync_receiver, "_variable_metadata"),
        ):
            receiver = tpu_sync_receiver.TpuSyncReceiver(
                model=model,
                controller_address="localhost:50000",
                job_name="engine",
                weight_shapes=shapes,
                weight_dtypes={name: "float32" for name in shapes},
                parallelism=1,
                tp_size=2,
                tp_rank=1,
                ep_size=2,
                ep_rank=1,
                bind_ip="127.0.0.1",
            )
        self.addCleanup(receiver.shutdown)
        down = torch.arange(12.0).reshape(2, 3, 2)
        gate_up = torch.arange(24.0).reshape(2, 4, 3)
        receiver._staging[0].copy_(down)
        receiver._staging[1].copy_(gate_up)
        weights = receiver.receive_weights(sync_uuid=1)
        with patch(
            "sglang.srt.models.inkling.lora_compatible_layout_enabled",
            return_value=False,
        ):
            loaded = model.load_weights(weights)
        self.assertEqual(
            loaded, {"llm.mlp.experts.w13_weight", "llm.mlp.experts.w2_weight"}
        )
        torch.testing.assert_close(experts.w13_weight, gate_up)
        torch.testing.assert_close(experts.w2_weight, down)

    def test_missing_weight_dtype_fails_loudly(self) -> None:
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        ctx = PluginWeightUpdateContext(
            runners=[("target", SimpleNamespace(model=model))],
            tp_rank=0,
            tp_size=1,
            state={},
        )
        with (
            patch.object(handlers, "get_parallel", return_value=_parallel()),
            patch.object(handlers, "get_exec", return_value=_exec_config()),
        ):
            with self.assertRaises(KeyError):
                handlers.init_receiver(
                    context=ctx,
                    payload={
                        "controller_address": "127.0.0.1:50000",
                        "job_name": "engine-0",
                        "weight_shapes": {"A_log": [16]},
                        "weight_dtypes": {},
                        "bind_ip": "127.0.0.1",
                    },
                )

    def test_init_receiver_rejects_unsupported_parallelism(self) -> None:
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        payload = {
            "controller_address": "127.0.0.1:50000",
            "job_name": "engine-0",
            "weight_shapes": {"weight": [4, 4]},
            "weight_dtypes": {"weight": "bfloat16"},
            "bind_ip": "127.0.0.1",
        }
        ctx = PluginWeightUpdateContext(
            runners=[("target", SimpleNamespace(model=model))],
            tp_rank=0,
            tp_size=4,
            state={},
        )
        with (
            patch.object(handlers, "get_parallel", return_value=_parallel(pp_size=2)),
            patch.object(handlers, "get_exec", return_value=_exec_config()),
        ):
            with self.assertRaisesRegex(ValueError, "pipeline parallelism"):
                handlers.init_receiver(context=ctx, payload=payload)

        with (
            patch.object(
                handlers, "get_parallel", return_value=_parallel(ep_size=2, ep_rank=0)
            ),
            patch.object(handlers, "get_exec", return_value=_exec_config()),
        ):
            with self.assertRaisesRegex(ValueError, "ep_size in"):
                handlers.init_receiver(context=ctx, payload=payload)

        with (
            patch.object(
                handlers, "get_parallel", return_value=_parallel(ep_size=4, ep_rank=0)
            ),
            patch.object(
                handlers, "get_exec", return_value=_exec_config(ep_join_mode="scale")
            ),
        ):
            with self.assertRaisesRegex(ValueError, "elastic EP scale-up join"):
                handlers.init_receiver(context=ctx, payload=payload)

        with (
            patch.object(
                handlers, "get_parallel", return_value=_parallel(ep_size=4, ep_rank=0)
            ),
            patch.object(handlers, "get_exec", return_value=_exec_config()),
            patch.object(
                handlers,
                "get_global_expert_location_metadata",
                return_value=SimpleNamespace(),
            ),
        ):
            with self.assertRaisesRegex(ValueError, "expert location metadata"):
                handlers.init_receiver(context=ctx, payload=payload)
        self.assertEqual(ctx.state, {})

    def test_init_receiver_allows_ep_recover_and_ep1_expert_location(self) -> None:
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        payload = {
            "controller_address": "127.0.0.1:50000",
            "job_name": "engine-0",
            "weight_shapes": {"weight": [4, 4]},
            "weight_dtypes": {"weight": "bfloat16"},
            "bind_ip": "127.0.0.1",
        }
        fake_ctrl = _FakeControllerClient()
        with (
            patch.object(
                tpu_sync_receiver,
                "_new_weight_synchronizer",
                side_effect=lambda tensors, *, parallelism, bind_ip: _FakeSynchronizer(
                    [[t] for t in tensors], parallelism=parallelism, bind_ip=bind_ip
                ),
            ),
            patch.object(
                tpu_sync_receiver, "_controller_client", return_value=fake_ctrl
            ),
            patch.object(
                tpu_sync_receiver, "_unit_id", side_effect=lambda j, r: f"{j}/{r}"
            ),
            patch.object(
                tpu_sync_receiver, "_variable_metadata", side_effect=lambda **kw: kw
            ),
        ):
            # Recover mode reuses the rank's original contiguous expert slice (offset == 0).
            ctx_recover = PluginWeightUpdateContext(
                runners=[("target", SimpleNamespace(model=model))],
                tp_rank=0,
                tp_size=4,
                state={},
            )
            with (
                patch.object(
                    handlers,
                    "get_parallel",
                    return_value=_parallel(ep_size=4, ep_rank=0),
                ),
                patch.object(
                    handlers,
                    "get_exec",
                    return_value=_exec_config(ep_join_mode="recover"),
                ),
            ):
                handlers.init_receiver(context=ctx_recover, payload=payload)
            self.assertIn(handlers._RECEIVER_KEY, ctx_recover.state)

            # With ep_size == 1, every logical expert is transferred so metadata is safe.
            ctx_ep1 = PluginWeightUpdateContext(
                runners=[("target", SimpleNamespace(model=model))],
                tp_rank=0,
                tp_size=4,
                state={},
            )
            with (
                patch.object(
                    handlers,
                    "get_parallel",
                    return_value=_parallel(ep_size=1, ep_rank=0),
                ),
                patch.object(handlers, "get_exec", return_value=_exec_config()),
                patch.object(
                    handlers,
                    "get_global_expert_location_metadata",
                    return_value=SimpleNamespace(),
                ),
            ):
                handlers.init_receiver(context=ctx_ep1, payload=payload)
            self.assertIn(handlers._RECEIVER_KEY, ctx_ep1.state)
            self.assertEqual(len(fake_ctrl.registrations), 2)

    def test_handler_lifecycle_and_release_hbm(self) -> None:
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        ctx = PluginWeightUpdateContext(
            runners=[("target", SimpleNamespace(model=model))],
            tp_rank=0,
            tp_size=2,
            state={},
        )
        fake_ctrl = _FakeControllerClient()
        created: list[_FakeSynchronizer] = []

        def _make_ws(tensors, *, parallelism, bind_ip):
            ws = _FakeSynchronizer(
                [[t] for t in tensors], parallelism=parallelism, bind_ip=bind_ip
            )
            created.append(ws)
            return ws

        cpu_group = object()

        def _fake_entry_agree(outputs, obj, group):
            self.assertIs(group, cpu_group)
            outputs[:] = [obj, (obj[0], None)]

        with (
            patch.object(
                handlers,
                "get_parallel",
                return_value=_parallel(
                    tp_group=SimpleNamespace(device_group=None, cpu_group=cpu_group)
                ),
            ),
            patch.object(handlers, "get_exec", return_value=_exec_config()),
            patch.object(
                tpu_sync_receiver.dist,
                "all_gather_object",
                side_effect=_fake_entry_agree,
            ),
            patch.object(
                tpu_sync_receiver, "_new_weight_synchronizer", side_effect=_make_ws
            ),
            patch.object(
                tpu_sync_receiver, "_controller_client", return_value=fake_ctrl
            ),
            patch.object(
                tpu_sync_receiver, "_unit_id", side_effect=lambda j, r: f"{j}/{r}"
            ),
            patch.object(
                tpu_sync_receiver, "_variable_metadata", side_effect=lambda **kw: kw
            ),
        ):
            handlers.init_receiver(
                context=ctx,
                payload={
                    "controller_address": "127.0.0.1:50000",
                    "job_name": "engine-0",
                    "weight_shapes": {"weight": [4, 4]},
                    "weight_dtypes": {"weight": "bfloat16"},
                    "bind_ip": "127.0.0.1",
                    "release_staging_hbm": True,
                },
            )
            self.assertEqual(len(fake_ctrl.registrations), 1)
            ws = created[0]

            # Sync #1: staging already bound by init_receiver -> h2d -> unbind.
            weights = handlers.install(
                context=ctx,
                payload={
                    "job_name": "engine-0",
                    "sync_uuid": 1,
                },
            )
            self.assertEqual(len(weights), 1)
            self.assertEqual(ws.events, ["wait:1", "h2d", "unbind"])

            # Calling install after release without prepare_receive must fail loudly.
            with self.assertRaisesRegex(RuntimeError, "prepare_receive"):
                handlers.install(
                    context=ctx, payload={"job_name": "engine-0", "sync_uuid": 2}
                )

            # Sync #2: prepare_receive rebinds staging before transfer; install unbinds again.
            handlers.prepare_receive(
                context=ctx, payload={"job_name": "engine-0", "sync_uuid": 2}
            )
            self.assertEqual(ws.events[-1], "bind")
            handlers.install(
                context=ctx, payload={"job_name": "engine-0", "sync_uuid": 2}
            )
            self.assertEqual(ws.events[-3:], ["wait:2", "h2d", "unbind"])

            # A legacy single-job trainer can omit the job name.
            handlers.prepare_receive(context=ctx, payload={})
            self.assertEqual(ws.events[-1], "bind")

            # Re-initializing replaces the previous receiver.
            handlers.init_receiver(
                context=ctx,
                payload={
                    "controller_address": "127.0.0.1:50001",
                    "job_name": "engine-0",
                    "weight_shapes": {"weight": [4, 4]},
                    "weight_dtypes": {"weight": "bfloat16"},
                    "bind_ip": "127.0.0.1",
                    "release_staging_hbm": True,
                },
            )
            self.assertIn("shutdown", ws.events)
            self.assertEqual(len(created), 2)
            self.assertIsNot(ctx.state[handlers._RECEIVER_KEY]["engine-0"], ws)

    def test_transfer_groups_keep_separate_receivers(self) -> None:
        """Each transfer group of one sync stages only its own weights; installing one leaves the other bound."""
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        ctx = PluginWeightUpdateContext(
            runners=[("target", SimpleNamespace(model=model))],
            tp_rank=0,
            tp_size=1,
            state={},
        )
        created: dict[str, _FakeSynchronizer] = {}

        def _make_ws(tensors, *, parallelism, bind_ip):
            ws = _FakeSynchronizer(
                [[t] for t in tensors], parallelism=parallelism, bind_ip=bind_ip
            )
            created[f"g{len(created)}"] = ws
            return ws

        with (
            patch.object(handlers, "get_parallel", return_value=_parallel()),
            patch.object(handlers, "get_exec", return_value=_exec_config()),
            patch.object(
                tpu_sync_receiver, "_new_weight_synchronizer", side_effect=_make_ws
            ),
            patch.object(
                tpu_sync_receiver,
                "_controller_client",
                return_value=_FakeControllerClient(),
            ),
            patch.object(
                tpu_sync_receiver, "_unit_id", side_effect=lambda j, r: f"{j}/{r}"
            ),
            patch.object(
                tpu_sync_receiver, "_variable_metadata", side_effect=lambda **kw: kw
            ),
        ):
            for group, name in (("g0", "layers.0.weight"), ("g1", "layers.1.weight")):
                handlers.init_receiver(
                    context=ctx,
                    payload={
                        "controller_address": "127.0.0.1:50000",
                        "job_name": f"engine-0-{group}",
                        "weight_shapes": {name: [4, 4]},
                        "weight_dtypes": {name: "bfloat16"},
                        "bind_ip": "127.0.0.1",
                    },
                )
            weights = handlers.install(
                context=ctx, payload={"job_name": "engine-0-g1", "sync_uuid": 1}
            )
            self.assertEqual([name for name, _ in weights], ["layers.1.weight"])
            self.assertEqual(created["g0"].events, [])
            self.assertEqual(created["g1"].events, ["wait:1", "h2d", "unbind"])
            handlers.prepare_receive(context=ctx, payload={"job_name": "engine-0-g1"})
            self.assertEqual(created["g1"].events[-1], "bind")
            self.assertEqual(created["g0"].events, [])
            with self.assertRaisesRegex(RuntimeError, "job_name"):
                handlers.prepare_receive(context=ctx, payload={})
            with self.assertRaisesRegex(RuntimeError, "string job_name"):
                handlers.install(context=ctx, payload={"job_name": [], "sync_uuid": 1})
            with self.assertRaisesRegex(RuntimeError, "job_name"):
                handlers.install(context=ctx, payload={"sync_uuid": 1})
            with self.assertRaisesRegex(RuntimeError, "engine-0-g2"):
                handlers.install(
                    context=ctx, payload={"job_name": "engine-0-g2", "sync_uuid": 1}
                )

    def test_install_requires_positive_int_sync_uuid(self) -> None:
        """Missing or <=0 sync_uuid would skip the wait or match an older transfer
        and run h2d() on stale staging buffers."""
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        ctx = PluginWeightUpdateContext(
            runners=[("target", SimpleNamespace(model=model))],
            tp_rank=0,
            tp_size=1,
            state={},
        )
        created: list[_FakeSynchronizer] = []

        def _make_ws(tensors, *, parallelism, bind_ip):
            ws = _FakeSynchronizer(
                [[t] for t in tensors], parallelism=parallelism, bind_ip=bind_ip
            )
            created.append(ws)
            return ws

        with (
            patch.object(handlers, "get_parallel", return_value=_parallel()),
            patch.object(handlers, "get_exec", return_value=_exec_config()),
            patch.object(
                tpu_sync_receiver, "_new_weight_synchronizer", side_effect=_make_ws
            ),
            patch.object(
                tpu_sync_receiver,
                "_controller_client",
                return_value=_FakeControllerClient(),
            ),
            patch.object(
                tpu_sync_receiver, "_unit_id", side_effect=lambda j, r: f"{j}/{r}"
            ),
            patch.object(
                tpu_sync_receiver, "_variable_metadata", side_effect=lambda **kw: kw
            ),
        ):
            handlers.init_receiver(
                context=ctx,
                payload={
                    "controller_address": "127.0.0.1:50000",
                    "job_name": "engine-0",
                    "weight_shapes": {"weight": [4, 4]},
                    "weight_dtypes": {"weight": "bfloat16"},
                    "bind_ip": "127.0.0.1",
                },
            )
            ws = created[0]
            for bad_payload in (
                {},
                {"sync_uuid": None},
                {"sync_uuid": 0},
                {"sync_uuid": -1},
                {"sync_uuid": True},
                {"sync_uuid": False},
                {"sync_uuid": "1"},
                {"sync_uuid": 1.5},
            ):
                with self.subTest(payload=bad_payload):
                    with self.assertRaisesRegex(
                        ValueError, "sync_uuid must be an integer >= 1"
                    ):
                        handlers.install(context=ctx, payload=bad_payload)

            self.assertEqual(ws.events, [])
            handlers.install(context=ctx, payload={"sync_uuid": 1})
            self.assertEqual(ws.events, ["wait:1", "h2d", "unbind"])

    def test_receive_weights_times_out_on_hung_wait(self) -> None:
        release_wait = threading.Event()
        entered_wait = threading.Event()

        class _HangingSynchronizer(_FakeSynchronizer):
            def wait_for_transfer_completion(self, sync_uuid: int) -> None:
                self.events.append(f"wait:{sync_uuid}")
                entered_wait.set()
                release_wait.wait(timeout=5.0)

        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        ctx = PluginWeightUpdateContext(
            runners=[("target", SimpleNamespace(model=model))],
            tp_rank=0,
            tp_size=1,
            state={},
        )
        fake_ctrl = _FakeControllerClient()
        created_refs: list[weakref.ref[_FakeSynchronizer]] = []

        def _make_ws(tensors, *, parallelism, bind_ip):
            cls = _HangingSynchronizer if not created_refs else _FakeSynchronizer
            ws = cls([[t] for t in tensors], parallelism=parallelism, bind_ip=bind_ip)
            created_refs.append(weakref.ref(ws))
            return ws

        base_payload = {
            "controller_address": "127.0.0.1:50000",
            "job_name": "engine-0",
            "weight_shapes": {"weight": [4, 4]},
            "weight_dtypes": {"weight": "bfloat16"},
            "bind_ip": "127.0.0.1",
            "release_staging_hbm": True,
        }
        try:
            with (
                patch.object(handlers, "get_parallel", return_value=_parallel()),
                patch.object(handlers, "get_exec", return_value=_exec_config()),
                patch.object(
                    tpu_sync_receiver, "_new_weight_synchronizer", side_effect=_make_ws
                ),
                patch.object(
                    tpu_sync_receiver, "_controller_client", return_value=fake_ctrl
                ),
                patch.object(
                    tpu_sync_receiver, "_unit_id", side_effect=lambda j, r: f"{j}/{r}"
                ),
                patch.object(
                    tpu_sync_receiver, "_variable_metadata", side_effect=lambda **kw: kw
                ),
            ):
                handlers.init_receiver(context=ctx, payload=base_payload)
                t0 = time.monotonic()
                with self.assertRaisesRegex(TimeoutError, "timed out.*sync_uuid=7"):
                    handlers.install(
                        context=ctx,
                        payload={
                            "job_name": "engine-0",
                            "sync_uuid": 7,
                            "timeout_s": 0.05,
                        },
                    )
                elapsed = time.monotonic() - t0
                self.assertLess(elapsed, 2.0)
                self.assertTrue(entered_wait.is_set())
                ws = created_refs[0]()
                self.assertIsNotNone(ws)
                self.assertEqual(ws.events, ["wait:7"])
                del ws

                # Calling install or init_receiver while the old waiter is stuck fails fast
                # without allocating a second staging copy.
                with self.assertRaisesRegex(RuntimeError, "retire the engine"):
                    handlers.install(
                        context=ctx,
                        payload={
                            "job_name": "engine-0",
                            "sync_uuid": 8,
                            "timeout_s": 0.05,
                        },
                    )
                with self.assertRaisesRegex(RuntimeError, "retire the engine"):
                    handlers.init_receiver(context=ctx, payload=base_payload)
                self.assertEqual(len(created_refs), 1)
                self.assertIsNotNone(created_refs[0]())

                # Even if the receiver is shut down directly, the running waiter thread
                # keeps the synchronizer alive until WaitForTransferCompletion returns.
                ctx.state.pop(handlers._RECEIVER_KEY)["engine-0"].shutdown()
                gc.collect()
                self.assertIsNotNone(created_refs[0]())
        finally:
            release_wait.set()

        # Once the blocked thread unwinds, the synchronizer is collectable.
        deadline = time.monotonic() + 2.0
        while created_refs[0]() is not None and time.monotonic() < deadline:
            gc.collect()
            time.sleep(0.01)
        self.assertIsNone(created_refs[0]())

    def test_receive_weights_propagates_wait_exception(self) -> None:
        class _FailingSynchronizer(_FakeSynchronizer):
            def wait_for_transfer_completion(self, sync_uuid: int) -> None:
                raise RuntimeError(f"c++ wait failed for {sync_uuid}")

        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        ctx = PluginWeightUpdateContext(
            runners=[("target", SimpleNamespace(model=model))],
            tp_rank=0,
            tp_size=1,
            state={},
        )

        def _make_ws(tensors, *, parallelism, bind_ip):
            return _FailingSynchronizer(
                [[t] for t in tensors], parallelism=parallelism, bind_ip=bind_ip
            )

        with (
            patch.object(handlers, "get_parallel", return_value=_parallel()),
            patch.object(handlers, "get_exec", return_value=_exec_config()),
            patch.object(
                tpu_sync_receiver, "_new_weight_synchronizer", side_effect=_make_ws
            ),
            patch.object(
                tpu_sync_receiver,
                "_controller_client",
                return_value=_FakeControllerClient(),
            ),
            patch.object(
                tpu_sync_receiver, "_unit_id", side_effect=lambda j, r: f"{j}/{r}"
            ),
            patch.object(
                tpu_sync_receiver, "_variable_metadata", side_effect=lambda **kw: kw
            ),
        ):
            handlers.init_receiver(
                context=ctx,
                payload={
                    "controller_address": "127.0.0.1:50000",
                    "job_name": "engine-0",
                    "weight_shapes": {"weight": [4, 4]},
                    "weight_dtypes": {"weight": "bfloat16"},
                    "bind_ip": "127.0.0.1",
                },
            )
            with self.assertRaisesRegex(RuntimeError, r"c\+\+ wait failed for 3"):
                handlers.install(
                    context=ctx,
                    payload={"job_name": "engine-0", "sync_uuid": 3, "timeout_s": 1.0},
                )

    def test_invalid_transfer_timeout_rejected(self) -> None:
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        ctx = PluginWeightUpdateContext(
            runners=[("target", SimpleNamespace(model=model))],
            tp_rank=0,
            tp_size=1,
            state={},
        )
        base_payload = {
            "controller_address": "127.0.0.1:50000",
            "job_name": "engine-0",
            "weight_shapes": {"weight": [4, 4]},
            "weight_dtypes": {"weight": "bfloat16"},
            "bind_ip": "127.0.0.1",
        }
        with (
            patch.object(handlers, "get_parallel", return_value=_parallel()),
            patch.object(handlers, "get_exec", return_value=_exec_config()),
            patch.object(
                tpu_sync_receiver,
                "_new_weight_synchronizer",
                side_effect=lambda tensors, *, parallelism, bind_ip: _FakeSynchronizer(
                    [[t] for t in tensors], parallelism=parallelism, bind_ip=bind_ip
                ),
            ),
            patch.object(
                tpu_sync_receiver,
                "_controller_client",
                return_value=_FakeControllerClient(),
            ),
            patch.object(
                tpu_sync_receiver, "_unit_id", side_effect=lambda j, r: f"{j}/{r}"
            ),
            patch.object(
                tpu_sync_receiver, "_variable_metadata", side_effect=lambda **kw: kw
            ),
        ):
            with self.assertRaisesRegex(ValueError, "transfer_timeout_s"):
                handlers.init_receiver(
                    context=ctx, payload={**base_payload, "transfer_timeout_s": 0}
                )
            handlers.init_receiver(context=ctx, payload=base_payload)
            with self.assertRaisesRegex(ValueError, "timeout_s"):
                handlers.install(
                    context=ctx,
                    payload={"job_name": "engine-0", "sync_uuid": 1, "timeout_s": -1.0},
                )
            with self.assertRaisesRegex(ValueError, "timeout_s"):
                handlers.install(
                    context=ctx, payload={"sync_uuid": 1, "timeout_s": float("nan")}
                )

    def test_plugin_weight_update_returns_success_false_on_timeout(self) -> None:
        release_wait = threading.Event()

        class _HangingSynchronizer(_FakeSynchronizer):
            def wait_for_transfer_completion(self, sync_uuid: int) -> None:
                release_wait.wait(timeout=5.0)

        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        weight_updater = SimpleNamespace(
            load_rejection=lambda _op: None,
            load_weights_from_distributed=MagicMock(return_value=(True, "Success")),
        )
        target = SimpleNamespace(model=model, weight_updater=weight_updater)
        platform_handlers = TpuSRTPlatform.get_weight_update_handlers(SimpleNamespace())
        self.assertEqual(
            {k for k in platform_handlers if k.startswith("tpu_sync.")},
            {
                "tpu_sync.init_receiver",
                "tpu_sync.prepare_receive",
                "tpu_sync.install",
            },
        )
        self.assertNotIn("tpu_sync.verify_parity", platform_handlers)

        def _make_ws(tensors, *, parallelism, bind_ip):
            return _HangingSynchronizer(
                [[t] for t in tensors], parallelism=parallelism, bind_ip=bind_ip
            )

        try:
            with (
                get_parallel().override(
                    tp_rank=0, tp_size=1, tp_group=SimpleNamespace(cpu_group=None)
                ),
                patch(
                    "torch.distributed.all_gather_object",
                    side_effect=lambda outputs, obj, group: outputs.__setitem__(0, obj),
                ),
                patch(
                    "sglang.srt.managers.scheduler_components.weight_updater.current_platform",
                    SimpleNamespace(
                        get_weight_update_handlers=lambda: platform_handlers
                    ),
                ),
                patch.object(handlers, "get_parallel", return_value=_parallel()),
                patch.object(handlers, "get_exec", return_value=_exec_config()),
                patch.object(
                    tpu_sync_receiver,
                    "_new_weight_synchronizer",
                    side_effect=_make_ws,
                ),
                patch.object(
                    tpu_sync_receiver,
                    "_controller_client",
                    return_value=_FakeControllerClient(),
                ),
                patch.object(
                    tpu_sync_receiver, "_unit_id", side_effect=lambda j, r: f"{j}/{r}"
                ),
                patch.object(
                    tpu_sync_receiver,
                    "_variable_metadata",
                    side_effect=lambda **kw: kw,
                ),
            ):
                manager = SchedulerWeightUpdaterManager(
                    tp_worker=SimpleNamespace(
                        model_runner=target,
                        weight_update_runners=lambda: [("target", target)],
                        deserialize_own_rank=lambda payloads: [],
                    ),
                    draft_worker=None,
                    memory_saver_adapter=None,
                    flush_cache=lambda **kwargs: True,
                    is_fully_idle=lambda **kwargs: True,
                    scheduler=SimpleNamespace(
                        record_weight_version_change=lambda new_version: None,
                        wait_for_launched_forward=lambda: None,
                    ),
                )
                manager._session = _WeightUpdateSession(selector="all")

                init_out = manager.plugin_weight_update(
                    PluginWeightUpdateReqInput(
                        handler="tpu_sync.init_receiver",
                        payload={
                            "controller_address": "127.0.0.1:50000",
                            "job_name": "engine-0",
                            "weight_shapes": {"weight": [4, 4]},
                            "weight_dtypes": {"weight": "bfloat16"},
                            "bind_ip": "127.0.0.1",
                            "transfer_timeout_s": 0.05,
                        },
                    )
                )
                self.assertTrue(init_out.success, init_out.message)

                install_out = manager.plugin_weight_update(
                    PluginWeightUpdateReqInput(
                        handler="tpu_sync.install",
                        payload={"job_name": "engine-0", "sync_uuid": 1},
                    )
                )
                self.assertFalse(install_out.success)
                self.assertIn("timed out", install_out.message)
                weight_updater.load_weights_from_distributed.assert_not_called()
        finally:
            release_wait.set()


if __name__ == "__main__":
    unittest.main()
