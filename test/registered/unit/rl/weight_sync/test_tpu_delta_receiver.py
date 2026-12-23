# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for sglang_tpu.rl.weight_sync tpu-delta receiver, codec, and handlers."""

from __future__ import annotations

import socket
import uuid
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.managers.scheduler_components.weight_updater import PluginWeightUpdateContext
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.rl.weight_sync import gap_byteplane, handlers, tpu_delta_handlers, tpu_delta_receiver
from sglang_tpu.tpu_platform import TpuSRTPlatform

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _parallel(*, pp_size: int = 1, ep_size: int = 1, ep_rank: int = 0):
    return SimpleNamespace(pp_size=pp_size, moe_ep_size=ep_size, moe_ep_rank=ep_rank)


def _exec_config(*, ep_join_mode: str | None = None):
    return SimpleNamespace(moe=SimpleNamespace(ep_join_mode=ep_join_mode))


def _u8(t: torch.Tensor) -> np.ndarray:
    return t.contiguous().reshape(-1).view(torch.uint8).numpy().copy()


def _send_shard(
    sock: socket.socket,
    *,
    stream_id: str,
    base_version: int,
    target_version: int,
    name: str,
    dtype_name: str,
    global_shape: list[int],
    dst_slice: list[int] | None,
    encoding: int,
    body: bytes,
    adler32: int,
) -> None:
    payload = gap_byteplane.encode_shard_payload(
        {
            "name": name,
            "dtype": dtype_name,
            "global_shape": global_shape,
            "slice": dst_slice,
            "encoding": encoding,
            "adler32": adler32,
        },
        body,
    )
    gap_byteplane.write_frame(
        sock,
        msg_type=gap_byteplane.MSG_SHARD,
        stream_id_bytes=gap_byteplane.stream_id_to_bytes(stream_id),
        base_version=base_version,
        target_version=target_version,
        payload=payload,
    )


def _send_done(
    sock: socket.socket,
    *,
    stream_id: str,
    base_version: int,
    target_version: int,
    sender_rank: int,
    shard_count: int,
) -> None:
    gap_byteplane.write_frame(
        sock,
        msg_type=gap_byteplane.MSG_SYNC_DONE,
        stream_id_bytes=gap_byteplane.stream_id_to_bytes(stream_id),
        base_version=base_version,
        target_version=target_version,
        payload=gap_byteplane.SYNC_DONE_STRUCT.pack(sender_rank, shard_count),
    )


class TestGapByteplaneCodec(CustomTestCase):
    def test_roundtrip_unchanged_and_gap_widths_and_idempotency(self) -> None:
        rng = np.random.default_rng(7)
        # Unchanged BF16 tensor
        base = torch.randn(64, 64, dtype=torch.bfloat16)
        enc, body = gap_byteplane.encode_gap_byteplane_zstd(_u8(base), _u8(base), dtype_name="bfloat16")
        self.assertEqual(enc, gap_byteplane.ENCODING_UNCHANGED)
        self.assertEqual(body, b"")

        # 1-byte, 2-byte, and 3-byte gaps (sparse edits in a large BF16 buffer)
        for length, positions in (
            (1024, [0, 3, 10, 250]),
            (100_000, [5, 40_000, 80_000]),
            (500_000, [10, 250_000, 499_999]),
        ):
            with self.subTest(length=length):
                old_t = torch.zeros(length, dtype=torch.bfloat16)
                new_t = old_t.clone()
                for idx in positions:
                    new_t[idx] = torch.tensor(float(rng.normal()), dtype=torch.bfloat16)
                old_b = _u8(old_t)
                new_b = _u8(new_t)
                enc, body = gap_byteplane.encode_gap_byteplane_zstd(old_b, new_b, dtype_name="bfloat16")
                self.assertEqual(enc, gap_byteplane.ENCODING_GAP_BP_ZSTD1)
                self.assertLess(len(body), new_b.size)

                dst = old_b.copy()
                cnt = gap_byteplane.apply_gap_byteplane_zstd(dst, body, dtype_name="bfloat16")
                self.assertEqual(cnt, len(positions))
                np.testing.assert_array_equal(dst, new_b)

                # Idempotent double apply must leave identical bytes.
                gap_byteplane.apply_gap_byteplane_zstd(dst, body, dtype_name="bfloat16")
                np.testing.assert_array_equal(dst, new_b)

        # Non-BF16 (FP32 GDN A_log) falls back cleanly to FULL_RAW.
        a_old = _u8(torch.zeros(16, dtype=torch.float32))
        a_new = _u8(torch.arange(16, dtype=torch.float32))
        enc, body = gap_byteplane.encode_gap_byteplane_zstd(a_old, a_new, dtype_name="float32")
        self.assertEqual(enc, gap_byteplane.ENCODING_FULL_RAW)
        self.assertEqual(body, a_new.tobytes())

    def test_corrupt_gap_payload_rejected(self) -> None:
        import zstandard

        # Non-monotonic zero gap must fail loudly.
        packed = gap_byteplane.GAP_HEADER_STRUCT.pack(2, 1) + bytes([5, 0]) + bytes([1, 0, 2, 0])
        comp = zstandard.ZstdCompressor(level=1).compress(packed)
        dst = np.zeros(32, dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "zero gap"):
            gap_byteplane.apply_gap_byteplane_zstd(dst, comp, dtype_name="bfloat16")

        # Out-of-bounds index must fail loudly.
        packed_oob = gap_byteplane.GAP_HEADER_STRUCT.pack(1, 1) + bytes([20]) + bytes([1, 0])
        comp_oob = zstandard.ZstdCompressor(level=1).compress(packed_oob)
        with self.assertRaisesRegex(ValueError, "out of bounds"):
            gap_byteplane.apply_gap_byteplane_zstd(dst, comp_oob, dtype_name="bfloat16")


class TestTpuDeltaReceiver(CustomTestCase):
    def test_handlers_registered(self) -> None:
        platform_handlers = TpuSRTPlatform.get_weight_update_handlers(SimpleNamespace())
        self.assertTrue(
            {"tpu_delta.init_receiver", "tpu_delta.begin_receive", "tpu_delta.install"}.issubset(platform_handlers)
        )

    def test_full_then_delta_dim1_and_ep_unroll_and_dirty_filter(self) -> None:
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        stream_id = uuid.uuid4().hex
        shapes = {
            "model.layers.0.linear_attn.A_log": [4],
            "model.layers.0.linear_attn.in_proj_qkv.weight": [8, 16],
            "model.layers.0.mlp.experts.down_proj": [4, 2, 4],
        }
        dtypes = {
            "model.layers.0.linear_attn.A_log": "float32",
            "model.layers.0.linear_attn.in_proj_qkv.weight": "bfloat16",
            "model.layers.0.mlp.experts.down_proj": "bfloat16",
        }
        receiver = tpu_delta_receiver.TpuDeltaReceiver(
            model=model,
            controller_address="127.0.0.1:1",
            job_name="eng0",
            stream_id=stream_id,
            weight_shapes=shapes,
            weight_dtypes=dtypes,
            tp_size=2,
            tp_rank=1,
            ep_size=2,
            ep_rank=1,
            bind_ip="127.0.0.1",
            register_with_controller=False,
        )
        self.addCleanup(receiver.shutdown)
        host, port_s = receiver.data_addr.rsplit(":", 1)

        a0 = torch.arange(4, dtype=torch.float32)
        qkv0 = torch.zeros(8, 16, dtype=torch.bfloat16)
        exp0 = torch.zeros(2, 2, 4, dtype=torch.bfloat16)  # ep_rank=1 owns experts [2, 4)

        # Sync 1: full sync from two sender ranks (rank 0 owns A_log + dim1 left half; rank 1 owns dim1 right half + ep1 experts)
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            is_full=True,
            expected_senders=[0, 1],
        )
        with socket.create_connection((host, int(port_s))) as s0, socket.create_connection((host, int(port_s))) as s1:
            _send_shard(
                s0, stream_id=stream_id, base_version=gap_byteplane.FULL_BASE_VERSION, target_version=1,
                name="model.layers.0.linear_attn.A_log", dtype_name="float32", global_shape=[4],
                dst_slice=None, encoding=gap_byteplane.ENCODING_FULL_RAW, body=_u8(a0).tobytes(),
                adler32=gap_byteplane.adler32_u32(_u8(a0)),
            )
            _send_shard(
                s0, stream_id=stream_id, base_version=gap_byteplane.FULL_BASE_VERSION, target_version=1,
                name="model.layers.0.linear_attn.in_proj_qkv.weight", dtype_name="bfloat16", global_shape=[8, 16],
                dst_slice=[1, 0, 8], encoding=gap_byteplane.ENCODING_FULL_RAW, body=_u8(qkv0[:, :8]).tobytes(),
                adler32=gap_byteplane.adler32_u32(_u8(qkv0[:, :8])),
            )
            _send_done(s0, stream_id=stream_id, base_version=gap_byteplane.FULL_BASE_VERSION, target_version=1, sender_rank=0, shard_count=2)

            _send_shard(
                s1, stream_id=stream_id, base_version=gap_byteplane.FULL_BASE_VERSION, target_version=1,
                name="model.layers.0.linear_attn.in_proj_qkv.weight", dtype_name="bfloat16", global_shape=[8, 16],
                dst_slice=[1, 8, 8], encoding=gap_byteplane.ENCODING_FULL_RAW, body=_u8(qkv0[:, 8:]).tobytes(),
                adler32=gap_byteplane.adler32_u32(_u8(qkv0[:, 8:])),
            )
            _send_shard(
                s1, stream_id=stream_id, base_version=gap_byteplane.FULL_BASE_VERSION, target_version=1,
                name="model.layers.0.mlp.experts.down_proj", dtype_name="bfloat16", global_shape=[4, 2, 4],
                dst_slice=None, encoding=gap_byteplane.ENCODING_FULL_RAW, body=_u8(exp0).tobytes(),
                adler32=gap_byteplane.adler32_u32(_u8(exp0)),
            )
            _send_done(s1, stream_id=stream_id, base_version=gap_byteplane.FULL_BASE_VERSION, target_version=1, sender_rank=1, shard_count=2)

        w1 = dict(receiver.install(target_version=1, timeout_s=5.0))
        self.assertEqual(receiver.committed_version, 1)
        self.assertTrue(torch.equal(w1["model.layers.0.linear_attn.A_log"], a0))
        self.assertIn("model.layers.0.mlp.experts.2.down_proj.weight", w1)
        self.assertIn("model.layers.0.mlp.experts.3.down_proj.weight", w1)

        # Sync 2: delta touches only one element in dim-1 right half of in_proj_qkv; A_log and experts omitted.
        qkv1 = qkv0.clone()
        qkv1[3, 12] = 2.5
        enc, body = gap_byteplane.encode_gap_byteplane_zstd(_u8(qkv0[:, 8:]), _u8(qkv1[:, 8:]), dtype_name="bfloat16")
        receiver.begin_receive(stream_id=stream_id, base_version=1, target_version=2, is_full=False, expected_senders=[0, 1])
        with socket.create_connection((host, int(port_s))) as s0, socket.create_connection((host, int(port_s))) as s1:
            _send_done(s0, stream_id=stream_id, base_version=1, target_version=2, sender_rank=0, shard_count=0)
            _send_shard(
                s1, stream_id=stream_id, base_version=1, target_version=2,
                name="model.layers.0.linear_attn.in_proj_qkv.weight", dtype_name="bfloat16", global_shape=[8, 16],
                dst_slice=[1, 8, 8], encoding=enc, body=body,
                adler32=gap_byteplane.adler32_u32(body),
            )
            _send_done(s1, stream_id=stream_id, base_version=1, target_version=2, sender_rank=1, shard_count=1)

        w2 = receiver.install(target_version=2, timeout_s=5.0)
        self.assertEqual([n for n, _ in w2], ["model.layers.0.linear_attn.in_proj_qkv.weight"])
        self.assertTrue(torch.equal(w2[0][1], qkv1))
        self.assertEqual(receiver.committed_version, 2)

        # Version mismatch must fail loudly.
        with self.assertRaisesRegex(ValueError, "base_version mismatch"):
            receiver.begin_receive(stream_id=stream_id, base_version=99, target_version=100, is_full=False, expected_senders=[0])

        # Checksum mismatch rejects the frame before mutating the mirror, keeping committed_version at 2.
        receiver.begin_receive(stream_id=stream_id, base_version=2, target_version=3, is_full=False, expected_senders=[0])
        with socket.create_connection((host, int(port_s))) as s0:
            _send_shard(
                s0, stream_id=stream_id, base_version=2, target_version=3,
                name="model.layers.0.linear_attn.A_log", dtype_name="float32", global_shape=[4],
                dst_slice=None, encoding=gap_byteplane.ENCODING_FULL_RAW, body=_u8(a0).tobytes(),
                adler32=0xDEADBEEF,
            )
            _send_done(s0, stream_id=stream_id, base_version=2, target_version=3, sender_rank=0, shard_count=1)
        with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
            receiver.install(target_version=3, timeout_s=5.0)
        self.assertEqual(receiver.committed_version, 2)

    def test_incomplete_full_sync_rejected(self) -> None:
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        stream_id = uuid.uuid4().hex
        receiver = tpu_delta_receiver.TpuDeltaReceiver(
            model=model, controller_address="127.0.0.1:1", job_name="eng0", stream_id=stream_id,
            weight_shapes={"w": [4, 4]}, weight_dtypes={"w": "bfloat16"},
            tp_size=1, tp_rank=0, ep_size=1, ep_rank=0, bind_ip="127.0.0.1",
            register_with_controller=False,
        )
        self.addCleanup(receiver.shutdown)
        host, port_s = receiver.data_addr.rsplit(":", 1)
        w = torch.zeros(2, 4, dtype=torch.bfloat16)
        receiver.begin_receive(
            stream_id=stream_id, base_version=gap_byteplane.FULL_BASE_VERSION, target_version=1,
            is_full=True, expected_senders=[0],
        )
        with socket.create_connection((host, int(port_s))) as s0:
            _send_shard(
                s0, stream_id=stream_id, base_version=gap_byteplane.FULL_BASE_VERSION, target_version=1,
                name="w", dtype_name="bfloat16", global_shape=[4, 4], dst_slice=[0, 0, 2],
                encoding=gap_byteplane.ENCODING_FULL_RAW, body=_u8(w).tobytes(),
                adler32=gap_byteplane.adler32_u32(_u8(w)),
            )
            _send_done(s0, stream_id=stream_id, base_version=gap_byteplane.FULL_BASE_VERSION, target_version=1, sender_rank=0, shard_count=1)
        with self.assertRaisesRegex(ValueError, "Full sync incomplete"):
            receiver.install(target_version=1, timeout_s=5.0)
        self.assertIsNone(receiver.committed_version)

    def test_handler_parallelism_validation(self) -> None:
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        ctx = PluginWeightUpdateContext(
            runners=[("target", SimpleNamespace(model=model))], tp_rank=0, tp_size=4, state={}
        )
        payload = {
            "controller_address": "127.0.0.1:1",
            "job_name": "eng0",
            "stream_id": uuid.uuid4().hex,
            "weight_shapes": {"w": [4, 4]},
            "weight_dtypes": {"w": "bfloat16"},
        }
        with (
            patch.object(tpu_delta_handlers, "get_parallel", return_value=_parallel(pp_size=2)),
            patch.object(tpu_delta_handlers, "get_exec", return_value=_exec_config()),
        ):
            with self.assertRaisesRegex(ValueError, "pipeline parallelism"):
                tpu_delta_handlers.init_receiver(context=ctx, payload=payload)
        self.assertEqual(ctx.state, {})
