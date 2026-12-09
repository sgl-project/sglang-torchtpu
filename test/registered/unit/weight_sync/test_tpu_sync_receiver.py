"""CPU unit tests for sglang_tpu.weight_sync tpu-sync receiver and handlers."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.managers.scheduler_components.weight_updater import (
    PluginWeightUpdateContext,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.weight_sync import handlers, tpu_sync_receiver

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

    def test_handler_lifecycle_and_release_hbm(self) -> None:
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        runner = SimpleNamespace(model=model)
        ctx = PluginWeightUpdateContext(
            runners=[("target", runner)], tp_rank=0, tp_size=2, state={}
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
            patch.object(
                handlers,
                "get_parallel",
                return_value=SimpleNamespace(moe_ep_size=1, moe_ep_rank=0),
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
                context=ctx, payload={"sync_uuid": 1, "snapshot_parity": True}
            )
            self.assertEqual(len(weights), 1)
            self.assertEqual(ws.events, ["wait:1", "h2d", "unbind"])
            handlers.verify_parity(
                context=ctx,
                payload={"sync_uuid": 1, "expect_equal": True, "expect_changed": False},
            )

            # Sync #2: prepare_receive rebinds staging before transfer; install unbinds again.
            handlers.prepare_receive(context=ctx, payload={"sync_uuid": 2})
            self.assertEqual(ws.events[-1], "bind")
            handlers.install(context=ctx, payload={"sync_uuid": 2})
            self.assertEqual(ws.events[-3:], ["wait:2", "h2d", "unbind"])

            # Re-initializing replaces the previous receiver and clears stale parity snapshots.
            ctx.state[handlers._PARITY_SNAPSHOT_KEY] = {"stale": ()}
            ctx.state[handlers._LAST_AFTER_SNAPSHOT_KEY] = {"stale": ()}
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
            self.assertNotIn(handlers._PARITY_SNAPSHOT_KEY, ctx.state)
            self.assertNotIn(handlers._LAST_AFTER_SNAPSHOT_KEY, ctx.state)

    def test_parity_detects_fp8_nan_sentinel_and_overwrite(self) -> None:
        model = torch.nn.Module()
        model.register_parameter(
            "kept", torch.nn.Parameter(torch.ones(4, dtype=torch.bfloat16))
        )
        model.register_parameter(
            "restored",
            torch.nn.Parameter(torch.full((4,), float("nan"), dtype=torch.bfloat16)),
        )
        ctx = PluginWeightUpdateContext(
            runners=[("target", SimpleNamespace(model=model))],
            tp_rank=0,
            tp_size=1,
            state={},
        )
        ctx.state[handlers._PARITY_SNAPSHOT_KEY] = handlers._snapshot_param_hashes(
            model, skip_hash_if_all_sentinel=True
        )
        # If restored param still contains NaN sentinel, verify_parity must fail.
        with self.assertRaises(RuntimeError):
            handlers.verify_parity(
                context=ctx, payload={"sync_uuid": 1, "expect_equal": True}
            )

        # Once overwritten with finite BF16 weights, verify_parity succeeds.
        ctx.state[handlers._PARITY_SNAPSHOT_KEY] = handlers._snapshot_param_hashes(
            model, skip_hash_if_all_sentinel=True
        )
        with torch.no_grad():
            model.restored.fill_(2.0)
        handlers.verify_parity(
            context=ctx, payload={"sync_uuid": 1, "expect_equal": True}
        )


if __name__ == "__main__":
    unittest.main()
