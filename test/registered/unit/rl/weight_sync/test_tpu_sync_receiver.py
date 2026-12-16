# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for sglang_tpu.rl.weight_sync tpu-sync receiver and handlers."""

from __future__ import annotations

import gc
import threading
import time
import unittest
import weakref
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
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

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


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


def _parallel(*, pp_size: int = 1, ep_size: int = 1, ep_rank: int = 0):
    return SimpleNamespace(pp_size=pp_size, moe_ep_size=ep_size, moe_ep_rank=ep_rank)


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

    @parameterized.expand(
        [
            ("ep1", 1, 0, 32),
            ("ep4", 4, 2, 8),
        ]
    )
    def test_gpt_oss_fused_moe_ep_receive_specs(
        self, _name: str, ep_size: int, ep_rank: int, expected_local: int
    ) -> None:
        # 3D weights and 2D biases are EP-sharded on dim 0 without per-expert unrolling.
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
        # Exercise the real loader with only the two local experts on EP rank 1.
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
            weights = handlers.install(context=ctx, payload={"sync_uuid": 1})
            self.assertEqual(len(weights), 1)
            self.assertEqual(ws.events, ["wait:1", "h2d", "unbind"])

            # Calling install after release without prepare_receive must fail loudly.
            with self.assertRaisesRegex(RuntimeError, "prepare_receive"):
                handlers.install(context=ctx, payload={"sync_uuid": 2})

            # Sync #2: prepare_receive rebinds staging before transfer; install unbinds again.
            handlers.prepare_receive(context=ctx, payload={"sync_uuid": 2})
            self.assertEqual(ws.events[-1], "bind")
            handlers.install(context=ctx, payload={"sync_uuid": 2})
            self.assertEqual(ws.events[-3:], ["wait:2", "h2d", "unbind"])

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
            self.assertIsNot(ctx.state[handlers._RECEIVER_KEY], ws)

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
                        context=ctx, payload={"sync_uuid": 7, "timeout_s": 0.05}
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
                        context=ctx, payload={"sync_uuid": 8, "timeout_s": 0.05}
                    )
                with self.assertRaisesRegex(RuntimeError, "retire the engine"):
                    handlers.init_receiver(context=ctx, payload=base_payload)
                self.assertEqual(len(created_refs), 1)
                self.assertIsNotNone(created_refs[0]())

                # Even if the receiver is shut down directly, the running waiter thread
                # keeps the synchronizer alive until WaitForTransferCompletion returns.
                ctx.state.pop(handlers._RECEIVER_KEY).shutdown()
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
                    context=ctx, payload={"sync_uuid": 3, "timeout_s": 1.0}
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
                    context=ctx, payload={"sync_uuid": 1, "timeout_s": -1.0}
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
                        payload={"sync_uuid": 1},
                    )
                )
                self.assertFalse(install_out.success)
                self.assertIn("timed out", install_out.message)
                weight_updater.load_weights_from_distributed.assert_not_called()
        finally:
            release_wait.set()


if __name__ == "__main__":
    unittest.main()
