# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for sglang_tpu.rl.weight_sync tpu-delta receiver, codec, and handlers."""

from __future__ import annotations

import multiprocessing as mp
import os
import socket
import struct
import tempfile
import threading
import time
import unittest
import uuid
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import numpy as np
import torch
from parameterized import parameterized

from sglang.srt.managers.io_struct import PluginWeightUpdateReqInput
from sglang.srt.managers.scheduler_components.weight_updater import (
    PluginWeightUpdateContext,
    SchedulerWeightUpdaterManager,
    _WeightUpdateSession,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.rl.weight_sync import (
    gap_byteplane,
    tpu_delta_handlers,
    tpu_delta_receiver,
)
from sglang_tpu.tpu_platform import TpuSRTPlatform

register_cpu_ci(est_time=75, suite="base-a-test-cpu")


def _parallel(
    *,
    pp_size: int = 1,
    ep_size: int = 1,
    ep_rank: int = 0,
    attn_dp_size: int = 1,
    attn_cp_size: int = 1,
):
    return SimpleNamespace(
        pp_size=pp_size,
        moe_ep_size=ep_size,
        moe_ep_rank=ep_rank,
        attn_dp_size=attn_dp_size,
        attn_cp_size=attn_cp_size,
    )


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


def _make_receiver(
    shapes: dict[str, list[int]],
    dtypes: dict[str, str],
    *,
    stream_id: str,
    tp_size: int = 1,
    tp_rank: int = 0,
    ep_size: int = 1,
    ep_rank: int = 0,
) -> tpu_delta_receiver.TpuDeltaReceiver:
    model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
    return tpu_delta_receiver.TpuDeltaReceiver(
        model=model,
        controller_address="127.0.0.1:1",
        job_name="eng0",
        stream_id=stream_id,
        weight_shapes=shapes,
        weight_dtypes=dtypes,
        tp_size=tp_size,
        tp_rank=tp_rank,
        ep_size=ep_size,
        ep_rank=ep_rank,
        bind_ip="127.0.0.1",
        register_with_controller=False,
    )


def _anchor_single_tensor(
    receiver: tpu_delta_receiver.TpuDeltaReceiver,
    *,
    stream_id: str,
    name: str,
    tensor: torch.Tensor,
    target_version: int = 1,
) -> None:
    host, port_s = receiver.data_addr.rsplit(":", 1)
    raw = _u8(tensor).tobytes()
    dtype_name = str(tensor.dtype).removeprefix("torch.")
    receiver.begin_receive(
        stream_id=stream_id,
        base_version=gap_byteplane.FULL_BASE_VERSION,
        target_version=target_version,
        is_full=True,
        expected_senders=[0],
    )
    with socket.create_connection((host, int(port_s))) as sock:
        _send_shard(
            sock,
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=target_version,
            name=name,
            dtype_name=dtype_name,
            global_shape=list(tensor.shape),
            dst_slice=None,
            encoding=gap_byteplane.ENCODING_FULL_RAW,
            body=raw,
            adler32=gap_byteplane.adler32_u32(raw),
        )
        _send_done(
            sock,
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=target_version,
            sender_rank=0,
            shard_count=1,
        )
    receiver.install(target_version=target_version, timeout_s=5.0)


class TestGapByteplaneCodec(CustomTestCase):
    def test_unchanged_and_non_bf16_fallback(self) -> None:
        base = torch.randn(64, 64, dtype=torch.bfloat16)
        enc, body = gap_byteplane.encode_gap_byteplane_zstd(
            _u8(base), _u8(base), dtype_name="bfloat16"
        )
        self.assertEqual(enc, gap_byteplane.ENCODING_UNCHANGED)
        self.assertEqual(body, b"")

        # Non-BF16 (FP32 GDN A_log) falls back cleanly to FULL_RAW.
        a_old = _u8(torch.zeros(16, dtype=torch.float32))
        a_new = _u8(torch.arange(16, dtype=torch.float32))
        enc, body = gap_byteplane.encode_gap_byteplane_zstd(
            a_old, a_new, dtype_name="float32"
        )
        self.assertEqual(enc, gap_byteplane.ENCODING_FULL_RAW)
        self.assertEqual(body, a_new.tobytes())

    @parameterized.expand(
        [
            ("gap_1byte_c", 1024, [0, 3, 10, 250], "0"),
            ("gap_1byte_py", 1024, [0, 3, 10, 250], "1"),
            ("gap_2byte_c", 100_000, [5, 40_000, 80_000], "0"),
            ("gap_2byte_py", 100_000, [5, 40_000, 80_000], "1"),
            ("gap_3byte_c", 500_000, [10, 250_000, 499_999], "0"),
            ("gap_3byte_py", 500_000, [10, 250_000, 499_999], "1"),
            ("gap_4byte_c", 17_000_000, [1, 16_900_000], "0"),
            ("gap_4byte_py", 17_000_000, [1, 16_900_000], "1"),
        ]
    )
    def test_gap_width_roundtrip_and_idempotency(
        self, _label: str, length: int, positions: list[int], disable_c: str
    ) -> None:
        rng = np.random.default_rng(7)
        old_t = torch.zeros(length, dtype=torch.bfloat16)
        new_t = old_t.clone()
        for idx in positions:
            new_t[idx] = torch.tensor(float(rng.normal()), dtype=torch.bfloat16)
        old_b = _u8(old_t)
        new_b = _u8(new_t)
        with patch.dict(os.environ, {"TPU_DELTA_DISABLE_C_CODEC": disable_c}):
            enc, body = gap_byteplane.encode_gap_byteplane_zstd(
                old_b, new_b, dtype_name="bfloat16"
            )
            self.assertEqual(enc, gap_byteplane.ENCODING_GAP_BP_ZSTD1)
            self.assertLess(len(body), new_b.size)

            dst = old_b.copy()
            cnt = gap_byteplane.apply_gap_byteplane_zstd(
                dst, body, dtype_name="bfloat16"
            )
            self.assertEqual(cnt, len(positions))
            np.testing.assert_array_equal(dst, new_b)

            # Idempotent double apply must leave identical bytes.
            gap_byteplane.apply_gap_byteplane_zstd(dst, body, dtype_name="bfloat16")
            np.testing.assert_array_equal(dst, new_b)

    def test_corrupt_gap_payload_and_invalid_inputs_rejected(self) -> None:
        import zstandard

        # Non-monotonic zero gap must fail loudly.
        packed = (
            gap_byteplane.GAP_HEADER_STRUCT.pack(2, 1)
            + bytes([5, 0])
            + bytes([1, 0, 2, 0])
        )
        comp = zstandard.ZstdCompressor(level=1).compress(packed)
        dst = np.zeros(32, dtype=np.uint8)
        with self.assertRaisesRegex(ValueError, "zero gap"):
            gap_byteplane.apply_gap_byteplane_zstd(dst, comp, dtype_name="bfloat16")

        # Out-of-bounds index must fail loudly.
        packed_oob = (
            gap_byteplane.GAP_HEADER_STRUCT.pack(1, 1) + bytes([20]) + bytes([1, 0])
        )
        comp_oob = zstandard.ZstdCompressor(level=1).compress(packed_oob)
        with self.assertRaisesRegex(ValueError, "out of bounds"):
            gap_byteplane.apply_gap_byteplane_zstd(dst, comp_oob, dtype_name="bfloat16")

        # Non-contiguous 2D uint8 input rejected loudly.
        with self.assertRaisesRegex(ValueError, "1D C-contiguous uint8"):
            gap_byteplane.encode_gap_byteplane_zstd(
                np.zeros((2, 4), dtype=np.uint8),
                np.zeros((2, 4), dtype=np.uint8),
                dtype_name="bfloat16",
            )

    @parameterized.expand(
        [
            ("with_content_size", True, "exceeds limit"),
            ("unknown_content_size", False, "content size"),
        ]
    )
    def test_oversized_or_unsized_gap_payload_rejected(
        self, _label: str, write_size: bool, pattern: str
    ) -> None:
        import zstandard

        dst = np.zeros(32, dtype=np.uint8)
        packed_big = gap_byteplane.GAP_HEADER_STRUCT.pack(200, 4) + b"\x01" * (200 * 6)
        comp_big = zstandard.ZstdCompressor(
            level=1, write_content_size=write_size
        ).compress(packed_big)
        with self.assertRaisesRegex(ValueError, pattern):
            gap_byteplane.apply_gap_byteplane_zstd(dst, comp_big, dtype_name="bfloat16")

    def test_trailing_bytes_after_gap_frame_rejected(self) -> None:
        import zstandard

        dst = np.zeros(32, dtype=np.uint8)
        packed = gap_byteplane.GAP_HEADER_STRUCT.pack(1, 1) + bytes([0, 1, 0])
        comp = zstandard.ZstdCompressor(level=1).compress(packed) + b"junk"
        with self.assertRaises(zstandard.ZstdError):
            gap_byteplane.apply_gap_byteplane_zstd(dst, comp, dtype_name="bfloat16")


class TestTpuDeltaReceiver(CustomTestCase):
    def test_handlers_registered(self) -> None:
        platform_handlers = TpuSRTPlatform.get_weight_update_handlers(SimpleNamespace())
        self.assertTrue(
            {
                "tpu_delta.init_receiver",
                "tpu_delta.begin_receive",
                "tpu_delta.install",
            }.issubset(platform_handlers)
        )

    def test_full_then_delta_dim1_and_ep_unroll_and_dirty_filter(self) -> None:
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
        receiver = _make_receiver(
            shapes,
            dtypes,
            stream_id=stream_id,
            tp_size=2,
            tp_rank=1,
            ep_size=2,
            ep_rank=1,
        )
        self.addCleanup(receiver.shutdown)
        host, port_s = receiver.data_addr.rsplit(":", 1)

        a0 = torch.arange(4, dtype=torch.float32)
        qkv0 = torch.zeros(8, 16, dtype=torch.bfloat16)
        exp0 = (
            torch.arange(16, dtype=torch.float32).reshape(2, 2, 4).to(torch.bfloat16)
        )  # ep_rank=1 owns experts [2, 4)

        # Sync 1: full sync from two sender ranks.
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            is_full=True,
            expected_senders=[0, 1],
        )
        with (
            socket.create_connection((host, int(port_s))) as s0,
            socket.create_connection((host, int(port_s))) as s1,
        ):
            _send_shard(
                s0,
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                name="model.layers.0.linear_attn.A_log",
                dtype_name="float32",
                global_shape=[4],
                dst_slice=None,
                encoding=gap_byteplane.ENCODING_FULL_RAW,
                body=_u8(a0).tobytes(),
                adler32=gap_byteplane.adler32_u32(_u8(a0)),
            )
            _send_shard(
                s0,
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                name="model.layers.0.linear_attn.in_proj_qkv.weight",
                dtype_name="bfloat16",
                global_shape=[8, 16],
                dst_slice=[1, 0, 8],
                encoding=gap_byteplane.ENCODING_FULL_RAW,
                body=_u8(qkv0[:, :8]).tobytes(),
                adler32=gap_byteplane.adler32_u32(_u8(qkv0[:, :8])),
            )
            _send_done(
                s0,
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                sender_rank=0,
                shard_count=2,
            )

            _send_shard(
                s1,
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                name="model.layers.0.linear_attn.in_proj_qkv.weight",
                dtype_name="bfloat16",
                global_shape=[8, 16],
                dst_slice=[1, 8, 8],
                encoding=gap_byteplane.ENCODING_FULL_RAW,
                body=_u8(qkv0[:, 8:]).tobytes(),
                adler32=gap_byteplane.adler32_u32(_u8(qkv0[:, 8:])),
            )
            _send_shard(
                s1,
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                name="model.layers.0.mlp.experts.down_proj",
                dtype_name="bfloat16",
                global_shape=[4, 2, 4],
                dst_slice=None,
                encoding=gap_byteplane.ENCODING_FULL_RAW,
                body=_u8(exp0).tobytes(),
                adler32=gap_byteplane.adler32_u32(_u8(exp0)),
            )
            _send_done(
                s1,
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                sender_rank=1,
                shard_count=2,
            )

        w1 = dict(receiver.install(target_version=1, timeout_s=5.0))
        self.assertEqual(receiver.committed_version, 1)
        self.assertTrue(torch.equal(w1["model.layers.0.linear_attn.A_log"], a0))
        self.assertIn("model.layers.0.mlp.experts.2.down_proj.weight", w1)
        self.assertIn("model.layers.0.mlp.experts.3.down_proj.weight", w1)
        self.assertTrue(
            torch.equal(w1["model.layers.0.mlp.experts.2.down_proj.weight"], exp0[0])
        )
        self.assertTrue(
            torch.equal(w1["model.layers.0.mlp.experts.3.down_proj.weight"], exp0[1])
        )

        # Sync 2: delta touches only one element in dim-1 right half of in_proj_qkv.
        qkv1 = qkv0.clone()
        qkv1[3, 12] = 2.5
        enc, body = gap_byteplane.encode_gap_byteplane_zstd(
            _u8(qkv0[:, 8:]), _u8(qkv1[:, 8:]), dtype_name="bfloat16"
        )
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=1,
            target_version=2,
            is_full=False,
            expected_senders=[0, 1],
        )
        with (
            socket.create_connection((host, int(port_s))) as s0,
            socket.create_connection((host, int(port_s))) as s1,
        ):
            _send_done(
                s0,
                stream_id=stream_id,
                base_version=1,
                target_version=2,
                sender_rank=0,
                shard_count=0,
            )
            _send_shard(
                s1,
                stream_id=stream_id,
                base_version=1,
                target_version=2,
                name="model.layers.0.linear_attn.in_proj_qkv.weight",
                dtype_name="bfloat16",
                global_shape=[8, 16],
                dst_slice=[1, 8, 8],
                encoding=enc,
                body=body,
                adler32=gap_byteplane.adler32_u32(body),
            )
            _send_done(
                s1,
                stream_id=stream_id,
                base_version=1,
                target_version=2,
                sender_rank=1,
                shard_count=1,
            )

        w2 = receiver.install(target_version=2, timeout_s=5.0)
        self.assertEqual(
            [n for n, _ in w2], ["model.layers.0.linear_attn.in_proj_qkv.weight"]
        )
        self.assertTrue(torch.equal(w2[0][1], qkv1))
        self.assertEqual(receiver.committed_version, 2)

        # Version and stream mismatches must fail loudly.
        with self.assertRaisesRegex(ValueError, "base_version mismatch"):
            receiver.begin_receive(
                stream_id=stream_id,
                base_version=99,
                target_version=100,
                is_full=False,
                expected_senders=[0],
            )
        with self.assertRaisesRegex(ValueError, "stream mismatch"):
            receiver.begin_receive(
                stream_id=uuid.uuid4().hex,
                base_version=2,
                target_version=3,
                is_full=False,
                expected_senders=[0],
            )

        # Checksum mismatch before any mutation leaves committed_version at 2.
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=2,
            target_version=3,
            is_full=False,
            expected_senders=[0],
        )
        with socket.create_connection((host, int(port_s))) as s0:
            _send_shard(
                s0,
                stream_id=stream_id,
                base_version=2,
                target_version=3,
                name="model.layers.0.linear_attn.A_log",
                dtype_name="float32",
                global_shape=[4],
                dst_slice=None,
                encoding=gap_byteplane.ENCODING_FULL_RAW,
                body=_u8(a0).tobytes(),
                adler32=0xDEADBEEF,
            )
            # A corrupt shard closes the connection immediately, before DONE.
        with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
            receiver.install(target_version=3, timeout_s=5.0)
        self.assertEqual(receiver.committed_version, 2)

        # Checksum mismatch AFTER another shard mutated the mirror clears committed_version.
        a1 = a0 + 1.0
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=2,
            target_version=3,
            is_full=False,
            expected_senders=[0, 1],
        )
        with (
            socket.create_connection((host, int(port_s))) as s0,
            socket.create_connection((host, int(port_s))) as s1,
        ):
            _send_shard(
                s0,
                stream_id=stream_id,
                base_version=2,
                target_version=3,
                name="model.layers.0.linear_attn.A_log",
                dtype_name="float32",
                global_shape=[4],
                dst_slice=None,
                encoding=gap_byteplane.ENCODING_FULL_RAW,
                body=_u8(a1).tobytes(),
                adler32=gap_byteplane.adler32_u32(_u8(a1)),
            )
            _send_done(
                s0,
                stream_id=stream_id,
                base_version=2,
                target_version=3,
                sender_rank=0,
                shard_count=1,
            )
            # Ensure s0 mutates the mirror before s1 triggers the checksum error.
            wait_deadline = time.monotonic() + 2.0
            while (
                receiver._active_sync is not None
                and receiver._active_sync.shards_received < 1
                and time.monotonic() < wait_deadline
            ):
                time.sleep(0.01)
            self.assertIsNotNone(receiver._active_sync)
            self.assertEqual(receiver._active_sync.shards_received, 1)
            _send_shard(
                s1,
                stream_id=stream_id,
                base_version=2,
                target_version=3,
                name="model.layers.0.linear_attn.in_proj_qkv.weight",
                dtype_name="bfloat16",
                global_shape=[8, 16],
                dst_slice=[1, 8, 8],
                encoding=enc,
                body=body,
                adler32=0xDEADBEEF,
            )
        with self.assertRaisesRegex(RuntimeError, "checksum mismatch"):
            receiver.install(target_version=3, timeout_s=5.0)
        self.assertIsNone(receiver.committed_version)

    def test_incomplete_full_sync_and_overlap_rejected(self) -> None:
        stream_id = uuid.uuid4().hex
        receiver = _make_receiver({"w": [4, 4]}, {"w": "bfloat16"}, stream_id=stream_id)
        self.addCleanup(receiver.shutdown)
        host, port_s = receiver.data_addr.rsplit(":", 1)
        w = torch.zeros(2, 4, dtype=torch.bfloat16)
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            is_full=True,
            expected_senders=[0],
        )
        with socket.create_connection((host, int(port_s))) as s0:
            _send_shard(
                s0,
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                name="w",
                dtype_name="bfloat16",
                global_shape=[4, 4],
                dst_slice=[0, 0, 2],
                encoding=gap_byteplane.ENCODING_FULL_RAW,
                body=_u8(w).tobytes(),
                adler32=gap_byteplane.adler32_u32(_u8(w)),
            )
            _send_done(
                s0,
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                sender_rank=0,
                shard_count=1,
            )
        with self.assertRaisesRegex(ValueError, "Full sync incomplete"):
            receiver.install(target_version=1, timeout_s=5.0)
        self.assertIsNone(receiver.committed_version)

        # Overlapping slices are rejected immediately and cannot satisfy coverage.
        cov = tpu_delta_receiver._SliceCoverage([4, 4])
        cov.mark((0, 0, 2))
        with self.assertRaisesRegex(ValueError, "Overlapping slice"):
            cov.mark((0, 0, 2))
        self.assertFalse(cov.is_complete())

    @parameterized.expand(
        [
            ("bad_magic", b"XXXX", "Bad frame magic"),
            ("oversized_payload", None, "exceeds max_payload_bytes"),
        ]
    )
    def test_first_frame_errors_fail_install_immediately(
        self, _label: str, magic: bytes | None, pattern: str
    ) -> None:
        stream_id = uuid.uuid4().hex
        receiver = _make_receiver({"w": [4, 4]}, {"w": "bfloat16"}, stream_id=stream_id)
        self.addCleanup(receiver.shutdown)
        host, port_s = receiver.data_addr.rsplit(":", 1)
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            is_full=True,
            expected_senders=[0],
        )
        with socket.create_connection((host, int(port_s))) as s0:
            if magic is not None:
                s0.sendall(
                    gap_byteplane.HEADER_STRUCT.pack(
                        magic,
                        gap_byteplane.MSG_SHARD,
                        gap_byteplane.stream_id_to_bytes(stream_id),
                        gap_byteplane.FULL_BASE_VERSION,
                        1,
                        0,
                    )
                )
            else:
                s0.sendall(
                    gap_byteplane.HEADER_STRUCT.pack(
                        gap_byteplane.MAGIC,
                        gap_byteplane.MSG_SHARD,
                        gap_byteplane.stream_id_to_bytes(stream_id),
                        gap_byteplane.FULL_BASE_VERSION,
                        1,
                        receiver._max_payload_bytes + 1,
                    )
                )
        with self.assertRaisesRegex(RuntimeError, pattern):
            receiver.install(target_version=1, timeout_s=2.0)

    @parameterized.expand(
        [
            (
                "unknown_tensor",
                "unknown",
                "bfloat16",
                gap_byteplane.ENCODING_FULL_RAW,
                False,
                None,
                "Unknown tensor",
            ),
            (
                "dtype_mismatch",
                "w",
                "float32",
                gap_byteplane.ENCODING_FULL_RAW,
                False,
                None,
                "Dtype mismatch",
            ),
            (
                "gap_on_full",
                "w",
                "bfloat16",
                gap_byteplane.ENCODING_GAP_BP_ZSTD1,
                False,
                None,
                "forbidden during full sync",
            ),
            (
                "full_raw_size",
                "w",
                "bfloat16",
                gap_byteplane.ENCODING_FULL_RAW,
                True,
                None,
                "FULL_RAW size mismatch",
            ),
            (
                "bool_slice",
                "w",
                "bfloat16",
                gap_byteplane.ENCODING_FULL_RAW,
                False,
                [True, 0, 1],
                "Invalid slice",
            ),
        ]
    )
    def test_shard_validation_error(
        self,
        _label: str,
        name: str,
        dtype_name: str,
        encoding: int,
        truncate_body: bool,
        dst_slice: list | None,
        pattern: str,
    ) -> None:
        stream_id = uuid.uuid4().hex
        receiver = _make_receiver({"w": [4, 4]}, {"w": "bfloat16"}, stream_id=stream_id)
        self.addCleanup(receiver.shutdown)
        host, port_s = receiver.data_addr.rsplit(":", 1)
        raw = _u8(torch.zeros(4, 4, dtype=torch.bfloat16)).tobytes()
        body = raw[:-2] if truncate_body else raw
        meta = {
            "name": name,
            "dtype": dtype_name,
            "global_shape": [4, 4],
            "slice": dst_slice,
            "encoding": encoding,
            "adler32": gap_byteplane.adler32_u32(body),
        }
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            is_full=True,
            expected_senders=[0],
        )
        with socket.create_connection((host, int(port_s))) as s0:
            gap_byteplane.write_frame(
                s0,
                msg_type=gap_byteplane.MSG_SHARD,
                stream_id_bytes=gap_byteplane.stream_id_to_bytes(stream_id),
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                payload=gap_byteplane.encode_shard_payload(meta, body),
            )
        with self.assertRaisesRegex(RuntimeError, pattern):
            receiver.install(target_version=1, timeout_s=2.0)

    @parameterized.expand(
        [
            ("unexpected_sender", [0], [1], "Unexpected sender_rank"),
            ("duplicate_sender", [0, 1], [0, 0], "Duplicate MSG_SYNC_DONE"),
        ]
    )
    def test_sync_done_validation_error(
        self, _label: str, senders: list[int], done_ranks: list[int], pattern: str
    ) -> None:
        stream_id = uuid.uuid4().hex
        receiver = _make_receiver({"w": [4, 4]}, {"w": "bfloat16"}, stream_id=stream_id)
        self.addCleanup(receiver.shutdown)
        host, port_s = receiver.data_addr.rsplit(":", 1)
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            is_full=True,
            expected_senders=senders,
        )
        with socket.create_connection((host, int(port_s))) as s0:
            for r in done_ranks:
                _send_done(
                    s0,
                    stream_id=stream_id,
                    base_version=gap_byteplane.FULL_BASE_VERSION,
                    target_version=1,
                    sender_rank=r,
                    shard_count=0,
                )
        with self.assertRaisesRegex(RuntimeError, pattern):
            receiver.install(target_version=1, timeout_s=2.0)

    def test_stale_shard_cannot_overwrite_recovery_sync(self) -> None:
        stream_id = uuid.uuid4().hex
        receiver = _make_receiver({"w": [4, 4]}, {"w": "bfloat16"}, stream_id=stream_id)
        self.addCleanup(receiver.shutdown)
        stale_w = torch.full((4, 4), 1.0, dtype=torch.bfloat16)
        recovered_w = torch.full((4, 4), 7.0, dtype=torch.bfloat16)
        stale_raw = _u8(stale_w).tobytes()
        stale_payload = gap_byteplane.encode_shard_payload(
            {
                "name": "w",
                "dtype": "bfloat16",
                "global_shape": [4, 4],
                "slice": None,
                "encoding": gap_byteplane.ENCODING_FULL_RAW,
                "adler32": gap_byteplane.adler32_u32(stale_raw),
            },
            stale_raw,
        )

        receiver.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            is_full=True,
            expected_senders=[0],
        )
        old_active = receiver._active_sync
        stale_err: list[BaseException] = []
        t = threading.Thread(
            target=lambda: _run_capture(
                lambda: receiver._apply_shard(old_active, bytearray(stale_payload)),
                stale_err,
            )
        )
        # Reserve the whole tensor so the writer must wait after checksum validation.
        gate = receiver._tensor_gates["w"]
        waiting = threading.Event()
        real_wait = receiver._cond.wait

        def signal_wait(timeout=None):
            if threading.current_thread() is t:
                waiting.set()
            return real_wait(timeout)

        with receiver._cond:
            gate.ranges.append(None)
        with patch.object(receiver._cond, "wait", signal_wait):
            try:
                t.start()
                self.assertTrue(waiting.wait(timeout=2.0))
                self.assertFalse(old_active.mirror_mutated)
                with self.assertRaises(TimeoutError):
                    receiver.install(target_version=1, timeout_s=0.05)
            finally:
                with receiver._cond:
                    gate.ranges.remove(None)
                    receiver._cond.notify_all()
                t.join(timeout=2.0)
        self.assertFalse(t.is_alive())
        self.assertFalse(old_active.mirror_mutated)

        self.assertEqual(len(stale_err), 1)
        self.assertIsInstance(stale_err[0], RuntimeError)
        self.assertIn("after active sync ended", str(stale_err[0]))
        _anchor_single_tensor(
            receiver,
            stream_id=stream_id,
            name="w",
            tensor=recovered_w,
            target_version=2,
        )
        self.assertTrue(torch.equal(receiver._mirror["w"], recovered_w))
        self.assertEqual(receiver.committed_version, 2)

    def test_h2d_failure_leaves_committed_version_none(self) -> None:
        stream_id = uuid.uuid4().hex
        receiver = _make_receiver({"w": [4, 4]}, {"w": "bfloat16"}, stream_id=stream_id)
        self.addCleanup(receiver.shutdown)
        host, port_s = receiver.data_addr.rsplit(":", 1)
        w = torch.ones(4, 4, dtype=torch.bfloat16)
        raw = _u8(w).tobytes()
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            is_full=True,
            expected_senders=[0],
        )
        with socket.create_connection((host, int(port_s))) as s0:
            _send_shard(
                s0,
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                name="w",
                dtype_name="bfloat16",
                global_shape=[4, 4],
                dst_slice=None,
                encoding=gap_byteplane.ENCODING_FULL_RAW,
                body=raw,
                adler32=gap_byteplane.adler32_u32(raw),
            )
            _send_done(
                s0,
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                sender_rank=0,
                shard_count=1,
            )
        with patch.object(
            receiver, "_sync_device", side_effect=RuntimeError("h2d boom")
        ):
            with self.assertRaisesRegex(RuntimeError, "h2d boom"):
                receiver.install(target_version=1, timeout_s=5.0)
        self.assertIsNone(receiver.committed_version)

    def test_shutdown_closes_open_client_and_unblocks_install(self) -> None:
        stream_id = uuid.uuid4().hex
        receiver = _make_receiver({"w": [4, 4]}, {"w": "bfloat16"}, stream_id=stream_id)
        self.addCleanup(receiver.shutdown)
        host, port_s = receiver.data_addr.rsplit(":", 1)
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            is_full=True,
            expected_senders=[0],
        )
        install_err: list[BaseException] = []
        entered_wait = threading.Event()
        orig_wait = receiver._cond.wait

        def _signal_wait(timeout=None):
            entered_wait.set()
            return orig_wait(timeout=timeout)

        with socket.create_connection((host, int(port_s))) as idle:
            idle.settimeout(2.0)
            wait_deadline = time.monotonic() + 2.0
            has_client = False
            while time.monotonic() < wait_deadline:
                with receiver._clients_lock:
                    has_client = bool(receiver._client_sockets)
                if has_client:
                    break
                time.sleep(0.01)
            self.assertTrue(has_client)
            with patch.object(receiver._cond, "wait", side_effect=_signal_wait):
                t = threading.Thread(
                    target=lambda: _run_capture(
                        lambda: receiver.install(target_version=1, timeout_s=30.0),
                        install_err,
                    )
                )
                t.start()
                self.assertTrue(entered_wait.wait(timeout=2.0))
                receiver.shutdown()
                t.join(timeout=2.0)
                self.assertFalse(t.is_alive())
            self.assertEqual(idle.recv(1), b"")
        self.assertEqual(len(install_err), 1)
        self.assertIn("shut down", str(install_err[0]))

    def test_zero_length_and_scalar_tensors(self) -> None:
        stream_id = uuid.uuid4().hex
        receiver = _make_receiver(
            {"empty": [0, 4], "scalar": []},
            {"empty": "bfloat16", "scalar": "float32"},
            stream_id=stream_id,
        )
        self.addCleanup(receiver.shutdown)
        host, port_s = receiver.data_addr.rsplit(":", 1)
        scalar = torch.tensor(3.5, dtype=torch.float32)
        scalar_raw = _u8(scalar).tobytes()
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            is_full=True,
            expected_senders=[0],
        )
        with socket.create_connection((host, int(port_s))) as sock:
            _send_shard(
                sock,
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                name="empty",
                dtype_name="bfloat16",
                global_shape=[0, 4],
                dst_slice=None,
                encoding=gap_byteplane.ENCODING_FULL_RAW,
                body=b"",
                adler32=gap_byteplane.adler32_u32(b""),
            )
            _send_shard(
                sock,
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                name="scalar",
                dtype_name="float32",
                global_shape=[],
                dst_slice=None,
                encoding=gap_byteplane.ENCODING_FULL_RAW,
                body=scalar_raw,
                adler32=gap_byteplane.adler32_u32(scalar_raw),
            )
            _send_done(
                sock,
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                sender_rank=0,
                shard_count=2,
            )
        receiver.install(target_version=1, timeout_s=5.0)
        self.assertEqual(receiver.committed_version, 1)
        self.assertEqual(float(receiver._mirror["scalar"].item()), 3.5)

    def test_handler_validates_model_dtype_before_replacing_receiver(self) -> None:
        previous = Mock()
        key = tpu_delta_handlers._DELTA_RECEIVER_KEY
        runner = SimpleNamespace(
            model=torch.nn.Linear(4, 4, bias=False, dtype=torch.float16),
            model_config=SimpleNamespace(quantization=None, dtype=torch.float16),
        )
        ctx = PluginWeightUpdateContext(
            runners=[("target", runner)], tp_rank=0, tp_size=1, state={key: previous}
        )
        payload = {
            "controller_address": "127.0.0.1:1",
            "job_name": "eng0",
            "stream_id": uuid.uuid4().hex,
            "bind_ip": "127.0.0.1",
            "weight_shapes": {"w": [4, 4], "A_log": [4]},
            "weight_dtypes": {"w": "bfloat16", "A_log": "float32"},
        }
        with (
            patch.object(tpu_delta_handlers, "get_parallel", return_value=_parallel()),
            patch.object(tpu_delta_handlers, "get_exec", return_value=_exec_config()),
            patch.object(tpu_delta_handlers, "TpuDeltaReceiver") as create_receiver,
        ):
            with self.assertRaisesRegex(ValueError, "BF16.*float16"):
                tpu_delta_handlers.init_receiver(context=ctx, payload=payload)
            previous.shutdown.assert_not_called()
            create_receiver.assert_not_called()
            self.assertIs(ctx.state[key], previous)

            runner.model_config.dtype = torch.bfloat16
            runner.model.bfloat16()
            tpu_delta_handlers.init_receiver(context=ctx, payload=payload)
            previous.shutdown.assert_called_once_with()
            self.assertIs(ctx.state[key], create_receiver.return_value)
            self.assertEqual(
                create_receiver.call_args.kwargs["weight_dtypes"]["A_log"], "float32"
            )

    def test_handler_rejects_quantized_and_bool_version(self) -> None:
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        runner = SimpleNamespace(
            model=model, model_config=SimpleNamespace(quantization="fp8")
        )
        ctx = PluginWeightUpdateContext(
            runners=[("target", runner)], tp_rank=0, tp_size=1, state={}
        )
        payload = {
            "controller_address": "127.0.0.1:1",
            "job_name": "eng0",
            "stream_id": uuid.uuid4().hex,
            "weight_shapes": {"w": [4, 4]},
            "weight_dtypes": {"w": "bfloat16"},
        }
        with (
            patch.object(tpu_delta_handlers, "get_parallel", return_value=_parallel()),
            patch.object(tpu_delta_handlers, "get_exec", return_value=_exec_config()),
        ):
            with self.assertRaisesRegex(ValueError, "unquantized BF16"):
                tpu_delta_handlers.init_receiver(context=ctx, payload=payload)

        receiver = _make_receiver(
            {"w": [4, 4]}, {"w": "bfloat16"}, stream_id=payload["stream_id"]
        )
        self.addCleanup(receiver.shutdown)
        ctx_ok = PluginWeightUpdateContext(
            runners=[("target", SimpleNamespace(model=model))],
            tp_rank=0,
            tp_size=1,
            state={tpu_delta_handlers._DELTA_RECEIVER_KEY: receiver},
        )
        with self.assertRaisesRegex(ValueError, "base_version"):
            tpu_delta_handlers.begin_receive(
                context=ctx_ok,
                payload={
                    "stream_id": payload["stream_id"],
                    "base_version": True,
                    "target_version": 1,
                    "is_full": True,
                    "expected_senders": [0],
                },
            )
        with self.assertRaisesRegex(ValueError, "is_full"):
            tpu_delta_handlers.begin_receive(
                context=ctx_ok,
                payload={
                    "stream_id": payload["stream_id"],
                    "base_version": gap_byteplane.FULL_BASE_VERSION,
                    "target_version": 1,
                    "is_full": "false",
                    "expected_senders": [0],
                },
            )
        with self.assertRaisesRegex(ValueError, "timeout_s"):
            tpu_delta_handlers.install(
                context=ctx_ok,
                payload={"target_version": 1, "timeout_s": True},
            )
        with (
            patch.object(tpu_delta_handlers, "get_parallel", return_value=_parallel()),
            patch.object(tpu_delta_handlers, "get_exec", return_value=_exec_config()),
        ):
            with self.assertRaisesRegex(ValueError, "transfer_timeout_s"):
                tpu_delta_handlers.init_receiver(
                    context=PluginWeightUpdateContext(
                        runners=[
                            (
                                "target",
                                SimpleNamespace(
                                    model=model,
                                    model_config=SimpleNamespace(
                                        quantization=None, dtype=torch.bfloat16
                                    ),
                                ),
                            )
                        ],
                        tp_rank=0,
                        tp_size=1,
                        state={},
                    ),
                    payload={**payload, "transfer_timeout_s": True},
                )

    def test_split_h2d_chunks_groups_by_layer_and_splits_oversized_layer(self) -> None:
        def _spec(name: str, shape: list[int]) -> tpu_delta_receiver.ReceiveSpec:
            return tpu_delta_receiver.ReceiveSpec(
                name=name,
                local_shape=shape,
                global_shape=shape,
                dtype=torch.bfloat16,
                mesh_shape=[1, 1],
                sharding_spec=["", ""],
                global_shard_indices=[0],
                first_expert=None,
            )

        specs = {
            "model.embed_tokens.weight": _spec(
                "model.embed_tokens.weight", [4, 4]
            ),  # 32B
            "model.layers.0.q_proj.weight": _spec(
                "model.layers.0.q_proj.weight", [4, 4]
            ),  # 32B
            "model.layers.0.k_proj.weight": _spec(
                "model.layers.0.k_proj.weight", [4, 4]
            ),  # 32B
            "model.layers.1.mlp.gate.weight": _spec(
                "model.layers.1.mlp.gate.weight", [4, 8]
            ),  # 64B
            "model.layers.1.mlp.up.weight": _spec(
                "model.layers.1.mlp.up.weight", [4, 8]
            ),  # 64B
            "model.layers.2.norm.weight": _spec(
                "model.layers.2.norm.weight", [4, 4]
            ),  # 32B
        }
        chunks = tpu_delta_receiver._split_h2d_chunks(
            sorted(specs), specs, max_chunk_bytes=96
        )
        # Non-layer (32B) and layer 0 (64B) fit together (96B); oversized layer 1 (128B)
        # splits along tensor boundaries (64B, 64B); layer 2 (32B) is final.
        self.assertEqual(
            chunks,
            [
                [
                    "model.embed_tokens.weight",
                    "model.layers.0.k_proj.weight",
                    "model.layers.0.q_proj.weight",
                ],
                ["model.layers.1.mlp.gate.weight"],
                ["model.layers.1.mlp.up.weight"],
                ["model.layers.2.norm.weight"],
            ],
        )

    def test_chunked_install_loads_intermediate_chunks_and_returns_final(self) -> None:
        stream_id = uuid.uuid4().hex
        shapes = {
            "model.layers.0.w": [4, 4],  # 32B
            "model.layers.1.w": [4, 4],  # 32B
            "model.layers.2.w": [4, 4],  # 32B
        }
        dtypes = {name: "bfloat16" for name in shapes}
        receiver = _make_receiver(shapes, dtypes, stream_id=stream_id)
        self.addCleanup(receiver.shutdown)
        host, port_s = receiver.data_addr.rsplit(":", 1)
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            is_full=True,
            expected_senders=[0],
        )
        with socket.create_connection((host, int(port_s))) as sock:
            for idx, name in enumerate(sorted(shapes), start=1):
                raw = _u8(
                    torch.full((4, 4), float(idx), dtype=torch.bfloat16)
                ).tobytes()
                _send_shard(
                    sock,
                    stream_id=stream_id,
                    base_version=gap_byteplane.FULL_BASE_VERSION,
                    target_version=1,
                    name=name,
                    dtype_name="bfloat16",
                    global_shape=[4, 4],
                    dst_slice=None,
                    encoding=gap_byteplane.ENCODING_FULL_RAW,
                    body=raw,
                    adler32=gap_byteplane.adler32_u32(raw),
                )
            _send_done(
                sock,
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                sender_rank=0,
                shard_count=3,
            )

        loaded_chunks: list[list[str]] = []
        sync_calls: list[str] = []
        orig_sync = receiver._sync_device

        def _record_sync() -> None:
            sync_calls.append("sync")
            orig_sync()

        def _load_chunk(chunk: list[tuple[str, torch.Tensor]]) -> None:
            loaded_chunks.append([n for n, _ in chunk])
            sync_calls.append("load")

        with patch.object(receiver, "_sync_device", side_effect=_record_sync):
            final = receiver.install(
                target_version=1,
                timeout_s=5.0,
                load_chunk=_load_chunk,
                h2d_chunk_bytes=32,
            )
        self.assertEqual(loaded_chunks, [["model.layers.0.w"], ["model.layers.1.w"]])
        self.assertEqual([n for n, _ in final], ["model.layers.2.w"])
        # Each intermediate chunk drains H2D before load and drains load before next chunk.
        self.assertEqual(
            sync_calls, ["sync", "load", "sync", "sync", "load", "sync", "sync"]
        )
        self.assertEqual(receiver.committed_version, 1)

    def test_handler_chunked_install_and_load_failure(self) -> None:
        stream_id = uuid.uuid4().hex
        shapes = {"model.layers.0.w": [4, 4], "model.layers.1.w": [4, 4]}
        dtypes = {name: "bfloat16" for name in shapes}
        receiver = _make_receiver(shapes, dtypes, stream_id=stream_id)
        self.addCleanup(receiver.shutdown)
        host, port_s = receiver.data_addr.rsplit(":", 1)
        raw = _u8(torch.ones(4, 4, dtype=torch.bfloat16)).tobytes()

        class _FakeUpdater:
            def __init__(self, result: tuple[bool, str]) -> None:
                self._result = result
                self.calls: list[list[str]] = []

            def load_weights_from_distributed(self, chunk):
                self.calls.append([n for n, _ in chunk])
                return self._result

        def _send_full(version: int) -> None:
            receiver.begin_receive(
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=version,
                is_full=True,
                expected_senders=[0],
            )
            with socket.create_connection((host, int(port_s))) as sock:
                for name in sorted(shapes):
                    _send_shard(
                        sock,
                        stream_id=stream_id,
                        base_version=gap_byteplane.FULL_BASE_VERSION,
                        target_version=version,
                        name=name,
                        dtype_name="bfloat16",
                        global_shape=[4, 4],
                        dst_slice=None,
                        encoding=gap_byteplane.ENCODING_FULL_RAW,
                        body=raw,
                        adler32=gap_byteplane.adler32_u32(raw),
                    )
                _send_done(
                    sock,
                    stream_id=stream_id,
                    base_version=gap_byteplane.FULL_BASE_VERSION,
                    target_version=version,
                    sender_rank=0,
                    shard_count=2,
                )

        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        ok_updater = _FakeUpdater((True, "ok"))
        ctx_ok = PluginWeightUpdateContext(
            runners=[
                ("target", SimpleNamespace(model=model, weight_updater=ok_updater))
            ],
            tp_rank=0,
            tp_size=1,
            state={tpu_delta_handlers._DELTA_RECEIVER_KEY: receiver},
        )
        _send_full(1)
        final = tpu_delta_handlers.install(
            context=ctx_ok,
            payload={"target_version": 1, "h2d_chunk_bytes": 32},
        )
        self.assertEqual(ok_updater.calls, [["model.layers.0.w"]])
        self.assertEqual([n for n, _ in final], ["model.layers.1.w"])
        self.assertEqual(receiver.committed_version, 1)

        bad_updater = _FakeUpdater((False, "chunk boom"))
        ctx_bad = PluginWeightUpdateContext(
            runners=[
                ("target", SimpleNamespace(model=model, weight_updater=bad_updater))
            ],
            tp_rank=0,
            tp_size=1,
            state={tpu_delta_handlers._DELTA_RECEIVER_KEY: receiver},
        )
        _send_full(2)
        with self.assertRaisesRegex(RuntimeError, "chunk boom"):
            tpu_delta_handlers.install(
                context=ctx_bad,
                payload={"target_version": 2, "h2d_chunk_bytes": 32},
            )
        self.assertIsNone(receiver.committed_version)
        self.assertFalse(receiver._in_h2d)

        with self.assertRaisesRegex(ValueError, "h2d_chunk_bytes"):
            receiver.install(target_version=1, h2d_chunk_bytes=True)

        _send_full(3)
        final_default = tpu_delta_handlers.install(
            context=ctx_ok,
            payload={"target_version": 3, "h2d_chunk_bytes": None},
        )
        self.assertEqual(
            [n for n, _ in final_default], ["model.layers.0.w", "model.layers.1.w"]
        )

    def test_registration_includes_stream_id(self) -> None:
        stream_id = uuid.uuid4().hex
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        with patch.object(tpu_delta_receiver, "_register_endpoint") as mock_reg:
            receiver = tpu_delta_receiver.TpuDeltaReceiver(
                model=model,
                controller_address="127.0.0.1:1234",
                job_name="eng0",
                stream_id=stream_id,
                weight_shapes={"w": [4, 4]},
                weight_dtypes={"w": "bfloat16"},
                tp_size=1,
                tp_rank=0,
                ep_size=1,
                ep_rank=0,
                bind_ip="127.0.0.1",
                register_with_controller=True,
            )
            self.addCleanup(receiver.shutdown)
        mock_reg.assert_called_once()
        self.assertEqual(mock_reg.call_args.args[1]["stream_id"], stream_id)
        self.assertFalse(mock_reg.call_args.args[1]["tp_shard_non_expert"])
        self.assertTrue(mock_reg.call_args.args[1]["supports_relay"])
        self.assertEqual(mock_reg.call_args.args[1]["protocol_version"], "TBD1")

        with patch.object(tpu_delta_receiver, "_register_endpoint") as mock_reg_tp:
            receiver_tp = tpu_delta_receiver.TpuDeltaReceiver(
                model=model,
                controller_address="127.0.0.1:1234",
                job_name="eng0",
                stream_id=stream_id,
                weight_shapes={"model.layers.0.w": [256, 2048]},
                weight_dtypes={"model.layers.0.w": "bfloat16"},
                tp_size=2,
                tp_rank=0,
                ep_size=1,
                ep_rank=0,
                bind_ip="127.0.0.1",
                tp_device_group=object(),
                tp_cpu_group=object(),
                tp_shard_non_expert=True,
                register_with_controller=True,
            )
            self.addCleanup(receiver_tp.shutdown)
        mock_reg_tp.assert_called_once()
        self.assertTrue(mock_reg_tp.call_args.args[1]["tp_shard_non_expert"])
        self.assertEqual(receiver_tp._mirror["model.layers.0.w"].shape, (128, 2048))
        # Chunking budgets post-gather global bytes (1 MiB), not local shard bytes (512 KiB).
        self.assertEqual(
            tpu_delta_receiver._tensor_nbytes(receiver_tp._specs["model.layers.0.w"]),
            256 * 2048 * 2,
        )

    def _run_tp_workers(self, worker, *args):
        ctx = mp.get_context("spawn")
        out_q = ctx.Queue()
        # Both ranks import Torch and SGLang before the collective timeout starts.
        ready = ctx.Barrier(3, timeout=60)
        procs = [
            ctx.Process(target=worker, args=(rank, ready, *args, out_q))
            for rank in (0, 1)
        ]
        try:
            for proc in procs:
                proc.start()
            ready.wait()
            deadline = time.monotonic() + 30.0
            for rank, proc in enumerate(procs):
                proc.join(timeout=max(0.0, deadline - time.monotonic()))
                self.assertFalse(
                    proc.is_alive(), f"rank {rank} timed out after startup"
                )
                self.assertEqual(proc.exitcode, 0, f"rank {rank} exited non-zero")
            return dict(out_q.get(timeout=5) for _ in procs)
        finally:
            for proc in procs:
                if proc.is_alive():
                    proc.terminate()
                    proc.join(timeout=5)
            out_q.close()

    def test_tp_sharded_non_expert_gloo_full_asymmetric_delta_and_error(self) -> None:
        stream_id = uuid.uuid4().hex
        full_shape = [256, 2048]  # 1 MiB bf16 -> meets _MIN_TP_SHARD_BYTES
        name = "model.layers.0.proj.weight"

        with tempfile.NamedTemporaryFile(delete=False) as init_file:
            init_path = init_file.name
        self.addCleanup(lambda: os.path.exists(init_path) and os.unlink(init_path))

        v1_full = torch.arange(256 * 2048, dtype=torch.float32).reshape(256, 2048) % 64
        v1_full = v1_full.to(torch.bfloat16)
        v2_full = v1_full.clone()
        v2_full[0, 3] = 7.5  # Only TP rank 0's shard changes in v=2.

        results = self._run_tp_workers(
            _tp_delta_gloo_worker,
            init_path,
            stream_id,
            name,
            full_shape,
            v1_full,
            v2_full,
        )
        for r in (0, 1):
            self.assertIsNone(results[r]["error"], f"rank {r}: {results[r]['error']}")
            self.assertEqual(results[r]["mirror_shape"], (128, 2048))
            self.assertTrue(results[r]["v1_match"])
            self.assertTrue(results[r]["v2_match"])
            self.assertTrue(results[r]["v3_failed_cleanly"])
            self.assertTrue(results[r]["missing_receiver_failed_cleanly"])
            self.assertEqual(results[r]["v2_chunks"], 1)

    @parameterized.expand(
        [
            (
                "bad_tp_shard_flag",
                {"tp_shard_non_expert": "false"},
                None,
                None,
                "tp_shard_non_expert",
            ),
            (
                "missing_both_groups",
                {"tp_shard_non_expert": True},
                None,
                None,
                "tp_device_group",
            ),
            (
                "missing_device_group",
                {"tp_shard_non_expert": True},
                "cpu",
                None,
                "tp_device_group",
            ),
            (
                "timeout_zero",
                {"tp_shard_non_expert": True, "transfer_timeout_s": 0.0},
                "cpu",
                "dev",
                "transfer_timeout_s",
            ),
            (
                "timeout_neg",
                {"tp_shard_non_expert": True, "transfer_timeout_s": -1.0},
                "cpu",
                "dev",
                "transfer_timeout_s",
            ),
            (
                "timeout_nan",
                {"tp_shard_non_expert": True, "transfer_timeout_s": float("nan")},
                "cpu",
                "dev",
                "transfer_timeout_s",
            ),
            (
                "timeout_inf",
                {"tp_shard_non_expert": True, "transfer_timeout_s": float("inf")},
                "cpu",
                "dev",
                "transfer_timeout_s",
            ),
            (
                "bogus_dtype",
                {
                    "tp_shard_non_expert": True,
                    "weight_dtypes": {"model.layers.0.w": "bogus_dtype"},
                },
                "cpu",
                "dev",
                "bogus_dtype",
            ),
        ]
    )
    def test_init_receiver_validates_tp_shard_non_expert_before_shutdown(
        self,
        _label: str,
        overrides: dict[str, Any],
        cpu_group: str | None,
        device_group: str | None,
        pattern: str,
    ) -> None:
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        runner = SimpleNamespace(
            model=model,
            model_config=SimpleNamespace(quantization=None, dtype=torch.bfloat16),
        )
        previous = Mock()
        key = tpu_delta_handlers._DELTA_RECEIVER_KEY
        ctx = PluginWeightUpdateContext(
            runners=[("target", runner)],
            tp_rank=0,
            tp_size=2,
            state={key: previous},
        )
        payload = {
            "controller_address": "127.0.0.1:1234",
            "job_name": "eng0",
            "stream_id": uuid.uuid4().hex,
            "weight_shapes": {"model.layers.0.w": [256, 2048]},
            "weight_dtypes": {"model.layers.0.w": "bfloat16"},
            **overrides,
        }
        fake_parallel = _parallel()
        fake_parallel.tp_group = SimpleNamespace(
            cpu_group=object() if cpu_group is not None else None,
            device_group=object() if device_group is not None else None,
        )
        with (
            patch.object(
                tpu_delta_handlers, "get_parallel", return_value=fake_parallel
            ),
            patch.object(tpu_delta_handlers, "get_exec", return_value=_exec_config()),
            patch.object(tpu_delta_handlers, "TpuDeltaReceiver") as create_receiver,
        ):
            with self.assertRaisesRegex(ValueError, pattern):
                tpu_delta_handlers.init_receiver(context=ctx, payload=payload)
            previous.shutdown.assert_not_called()
            create_receiver.assert_not_called()
            self.assertIs(ctx.state[key], previous)

    def _run_multichunk_workers(self, mismatched_flag: str | None = None):
        stream_id = uuid.uuid4().hex
        with tempfile.NamedTemporaryFile(delete=False) as init_file:
            init_path = init_file.name
        self.addCleanup(lambda: os.path.exists(init_path) and os.unlink(init_path))
        return self._run_tp_workers(
            _tp_delta_multichunk_fail_worker, init_path, stream_id, mismatched_flag
        )

    @parameterized.expand([("TPU_DELTA_BATCH_AG",), ("TPU_DELTA_PACKED_NONEXPERT",)])
    def test_tp_rejects_mismatched_gather_settings(self, flag: str) -> None:
        results = self._run_multichunk_workers(flag)
        for rank, info in results.items():
            self.assertIsNone(info["error"], f"rank {rank}: {info['error']}")
            self.assertTrue(info["failed_cleanly"])
            self.assertIsNone(info["committed_version"])

    def test_multi_chunk_gather_load_failure_exits_in_lockstep(self) -> None:
        results = self._run_multichunk_workers()
        for r in (0, 1):
            self.assertIsNone(results[r]["error"], f"rank {r}: {results[r]['error']}")
            self.assertTrue(results[r]["failed_cleanly"])
            self.assertIsNone(results[r]["v3_committed_version"])
            self.assertIsNone(results[r]["v4_committed_version"])

    def test_handler_parallelism_validation(self) -> None:
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        ctx = PluginWeightUpdateContext(
            runners=[("target", SimpleNamespace(model=model))],
            tp_rank=0,
            tp_size=4,
            state={},
        )
        payload = {
            "controller_address": "127.0.0.1:1",
            "job_name": "eng0",
            "stream_id": uuid.uuid4().hex,
            "weight_shapes": {"w": [4, 4]},
            "weight_dtypes": {"w": "bfloat16"},
        }
        with (
            patch.object(
                tpu_delta_handlers, "get_parallel", return_value=_parallel(pp_size=2)
            ),
            patch.object(tpu_delta_handlers, "get_exec", return_value=_exec_config()),
        ):
            with self.assertRaisesRegex(ValueError, "pipeline parallelism"):
                tpu_delta_handlers.init_receiver(context=ctx, payload=payload)
        self.assertEqual(ctx.state, {})

        for kwargs, pattern in (
            ({"attn_dp_size": 2}, "DP attention"),
            ({"attn_cp_size": 2}, "context parallelism"),
        ):
            with (
                patch.object(
                    tpu_delta_handlers,
                    "get_parallel",
                    return_value=_parallel(**kwargs),
                ),
                patch.object(
                    tpu_delta_handlers, "get_exec", return_value=_exec_config()
                ),
            ):
                with self.assertRaisesRegex(ValueError, pattern):
                    tpu_delta_handlers.init_receiver(context=ctx, payload=payload)

        pd_ctx = PluginWeightUpdateContext(
            runners=[
                (
                    "target",
                    SimpleNamespace(
                        model=model,
                        server_args=SimpleNamespace(disaggregation_mode="prefill"),
                    ),
                )
            ],
            tp_rank=0,
            tp_size=1,
            state={},
        )
        with (
            patch.object(tpu_delta_handlers, "get_parallel", return_value=_parallel()),
            patch.object(tpu_delta_handlers, "get_exec", return_value=_exec_config()),
        ):
            with self.assertRaisesRegex(ValueError, "PD disaggregation"):
                tpu_delta_handlers.init_receiver(context=pd_ctx, payload=payload)

    def test_parse_raw_h2d_mode_rejects_removed_modes(self) -> None:
        for ok in ("0", "3"):
            with patch.dict(os.environ, {"TPU_DELTA_RAW_H2D": ok}):
                self.assertEqual(tpu_delta_receiver._parse_raw_h2d_mode(), int(ok))
        for bad in ("1", "2", "4", "foo"):
            with patch.dict(os.environ, {"TPU_DELTA_RAW_H2D": bad}):
                with self.assertRaisesRegex(ValueError, "must be 0 or 3"):
                    tpu_delta_receiver._parse_raw_h2d_mode()

    @parameterized.expand(
        [
            ("default_no_cb", False, False, False, False),
            ("default_with_cb", True, False, False, False),
            ("packed_no_cb", False, True, False, False),
            ("packed_with_cb", True, True, False, False),
            ("decode_unlock_drop_sync", True, False, True, True),
        ]
    )
    def test_emit_grouped_experts_and_fast_flags_bit_exact(
        self,
        _label: str,
        use_callback: bool,
        packed: bool,
        decode_unlock: bool,
        drop_mid_sync: bool,
    ) -> None:
        stream_id = uuid.uuid4().hex
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        exp_name = "model.layers.0.mlp.experts.down_proj"
        lin_name = "model.layers.0.norm.weight"
        shapes = {exp_name: [4, 4, 4], lin_name: [64]}
        dtypes = {exp_name: "bfloat16", lin_name: "bfloat16"}
        env = {
            "TPU_DELTA_RAW_H2D": "0",
            "TPU_DELTA_PACKED_NONEXPERT": "1" if packed else "0",
            "TPU_DELTA_DECODE_UNLOCK": "1" if decode_unlock else "0",
            "TPU_DELTA_DROP_MID_SYNC": "1" if drop_mid_sync else "0",
        }
        with patch.dict(os.environ, env):
            receiver = tpu_delta_receiver.TpuDeltaReceiver(
                model=model,
                controller_address="127.0.0.1:1",
                job_name="eng0",
                stream_id=stream_id,
                weight_shapes=shapes,
                weight_dtypes=dtypes,
                tp_size=1,
                tp_rank=0,
                ep_size=1,
                ep_rank=0,
                bind_ip="127.0.0.1",
                register_with_controller=False,
            )
            self.addCleanup(receiver.shutdown)
            host, port_s = receiver.data_addr.rsplit(":", 1)
            exp0 = (
                torch.arange(64, dtype=torch.float32)
                .reshape(4, 4, 4)
                .to(torch.bfloat16)
            )
            lin0 = torch.arange(64, dtype=torch.float32).to(torch.bfloat16)

            receiver.begin_receive(
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                is_full=True,
                expected_senders=[0],
            )
            with socket.create_connection((host, int(port_s))) as sock:
                for n, t in ((exp_name, exp0), (lin_name, lin0)):
                    raw = _u8(t).tobytes()
                    _send_shard(
                        sock,
                        stream_id=stream_id,
                        base_version=gap_byteplane.FULL_BASE_VERSION,
                        target_version=1,
                        name=n,
                        dtype_name="bfloat16",
                        global_shape=shapes[n],
                        dst_slice=None,
                        encoding=gap_byteplane.ENCODING_FULL_RAW,
                        body=raw,
                        adler32=gap_byteplane.adler32_u32(raw),
                    )
                _send_done(
                    sock,
                    stream_id=stream_id,
                    base_version=gap_byteplane.FULL_BASE_VERSION,
                    target_version=1,
                    sender_rank=0,
                    shard_count=2,
                )
            seen: dict[str, torch.Tensor] = {}

            def _cb(chunk: list[tuple[str, torch.Tensor]]) -> None:
                for k, v in chunk:
                    seen[k] = v.clone()

            out_v1 = receiver.install(
                target_version=1,
                timeout_s=5.0,
                load_chunk=_cb if use_callback else None,
                emit_grouped_experts=True,
            )
            for k, v in out_v1:
                seen[k] = v.clone()
            self.assertIn(exp_name, seen)
            self.assertEqual(seen[exp_name].shape, (4, 4, 4))
            self.assertTrue(
                torch.equal(seen[exp_name].view(torch.int16), exp0.view(torch.int16))
            )
            self.assertTrue(
                torch.equal(seen[lin_name].view(torch.int16), lin0.view(torch.int16))
            )

            # v=2 delta updates only exp_name; lin_name stays untouched.
            exp1 = exp0.clone()
            exp1[2, 1, 3] = 3.5
            enc, body = gap_byteplane.encode_gap_byteplane_zstd(
                _u8(exp0), _u8(exp1), dtype_name="bfloat16"
            )
            receiver.begin_receive(
                stream_id=stream_id,
                base_version=1,
                target_version=2,
                is_full=False,
                expected_senders=[0],
            )
            with socket.create_connection((host, int(port_s))) as sock:
                _send_shard(
                    sock,
                    stream_id=stream_id,
                    base_version=1,
                    target_version=2,
                    name=exp_name,
                    dtype_name="bfloat16",
                    global_shape=shapes[exp_name],
                    dst_slice=None,
                    encoding=enc,
                    body=body,
                    adler32=gap_byteplane.adler32_u32(body),
                )
                _send_done(
                    sock,
                    stream_id=stream_id,
                    base_version=1,
                    target_version=2,
                    sender_rank=0,
                    shard_count=1,
                )
            seen_v2: dict[str, torch.Tensor] = {}

            def _cb2(chunk: list[tuple[str, torch.Tensor]]) -> None:
                for k, v in chunk:
                    seen_v2[k] = v.clone()

            out_v2 = receiver.install(
                target_version=2,
                timeout_s=5.0,
                load_chunk=_cb2 if use_callback else None,
                emit_grouped_experts=True,
            )
            for k, v in out_v2:
                seen_v2[k] = v.clone()
            self.assertEqual(list(seen_v2), [exp_name])
            self.assertTrue(
                torch.equal(seen_v2[exp_name].view(torch.int16), exp1.view(torch.int16))
            )
            if packed:
                for dt, slab in receiver._packed_local_slabs.items():
                    self.assertEqual(slab.data_ptr() % 64, 0)
                    for name, (
                        m_dt,
                        off,
                        _numel,
                        _shape,
                    ) in receiver._packed_local_map.items():
                        if m_dt == dt:
                            self.assertEqual((off * dt.itemsize) % 64, 0, name)

    def test_direct_copy_grouped_experts_preserves_caller_list(self) -> None:
        w = torch.nn.Parameter(torch.zeros((2, 4, 4), dtype=torch.bfloat16))
        moe_layer = SimpleNamespace(
            moe_ep_rank=0,
            moe_ep_size=1,
            moe_tp_size=1,
            quant_config=None,
            tpu_gmm_pad=None,
            bf16_gmm_layout_applied=False,
            use_flashinfer_trtllm_moe=False,
            use_padded_loading=False,
            enable_shared_expert_fusion=False,
            num_fused_shared_experts=0,
            uses_expert_location=False,
            weight_load_method=SimpleNamespace(load_up_proj_weight_first=False),
            w2_weight=w,
        )
        name = "model.layers.0.mlp.experts.down_proj"
        src = torch.arange(32, dtype=torch.float32).reshape(2, 4, 4).to(torch.bfloat16)
        spec = tpu_delta_receiver.build_receive_spec(
            name, [2, 4, 4], "bfloat16", ep_size=1, ep_rank=0
        )
        caller_weights = [(name, src)]
        rem, d_cnt, fb_cnt, _copy_s, _unroll_s = (
            tpu_delta_handlers._direct_copy_grouped_experts(
                caller_weights,
                {name: (moe_layer, "w2_weight", False)},
                specs={name: spec},
                ep_size=1,
                ep_rank=0,
                allow_empty=True,
            )
        )
        self.assertEqual(len(caller_weights), 1)
        self.assertEqual(rem, [])
        self.assertEqual((d_cnt, fb_cnt), (1, 0))
        self.assertTrue(torch.equal(w.data.view(torch.int16), src.view(torch.int16)))

    def test_ring_relay_full_sync_three_engines_and_invalid_frames(self) -> None:
        stream_id = uuid.uuid4().hex
        shapes = {"w0": [4, 4], "w1": [4, 4]}
        dtypes = {"w0": "bfloat16", "w1": "bfloat16"}
        receivers = [
            _make_receiver(shapes, dtypes, stream_id=stream_id) for _ in range(3)
        ]
        for r in receivers:
            self.addCleanup(r.shutdown)
        for idx, r in enumerate(receivers):
            r.begin_receive(
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                is_full=True,
                expected_senders=[0],
                relay_next_addr=receivers[(idx + 1) % 3].data_addr,
            )

        sid_bytes = gap_byteplane.stream_id_to_bytes(stream_id)
        expected = {
            "w0": torch.full((4, 4), 2.5, dtype=torch.bfloat16),
            "w1": torch.full((4, 4), -3.0, dtype=torch.bfloat16),
        }
        host, port_s = receivers[0].data_addr.rsplit(":", 1)
        with socket.create_connection((host, int(port_s))) as sock:
            for name, tensor in expected.items():
                raw = _u8(tensor).tobytes()
                meta = {
                    "name": name,
                    "dtype": "bfloat16",
                    "global_shape": [4, 4],
                    "slice": None,
                    "encoding": gap_byteplane.ENCODING_FULL_RAW,
                    "adler32": gap_byteplane.adler32_u32(raw),
                }
                gap_byteplane.write_frame(
                    sock,
                    msg_type=gap_byteplane.MSG_RELAY_SHARD,
                    stream_id_bytes=sid_bytes,
                    base_version=gap_byteplane.FULL_BASE_VERSION,
                    target_version=1,
                    payload=gap_byteplane.RELAY_HOPS_STRUCT.pack(2)
                    + gap_byteplane.encode_shard_payload(meta, raw),
                )
            gap_byteplane.write_frame(
                sock,
                msg_type=gap_byteplane.MSG_RELAY_DONE,
                stream_id_bytes=sid_bytes,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                payload=gap_byteplane.RELAY_HOPS_STRUCT.pack(2)
                + gap_byteplane.SYNC_DONE_STRUCT.pack(0, 2),
            )

        results: list[dict[str, torch.Tensor]] = [{} for _ in range(3)]
        errors: list[BaseException] = []

        def _install(idx: int) -> None:
            try:
                results[idx] = dict(
                    receivers[idx].install(target_version=1, timeout_s=5.0)
                )
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=_install, args=(i,)) for i in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            self.assertFalse(t.is_alive())
        self.assertEqual(errors, [])
        for idx in range(3):
            self.assertEqual(receivers[idx].committed_version, 1)
            for name, tensor in expected.items():
                self.assertTrue(torch.equal(results[idx][name], tensor))

        # Relay frames are forbidden during delta syncs.
        receivers[0].begin_receive(
            stream_id=stream_id,
            base_version=1,
            target_version=2,
            is_full=False,
            expected_senders=[0],
        )
        with socket.create_connection((host, int(port_s))) as sock:
            gap_byteplane.write_frame(
                sock,
                msg_type=gap_byteplane.MSG_RELAY_DONE,
                stream_id_bytes=sid_bytes,
                base_version=1,
                target_version=2,
                payload=gap_byteplane.RELAY_HOPS_STRUCT.pack(0)
                + gap_byteplane.SYNC_DONE_STRUCT.pack(0, 0),
            )
        with self.assertRaisesRegex(RuntimeError, "only valid for full syncs"):
            receivers[0].install(target_version=2, timeout_s=2.0)

        # hops_left > 0 requires relay_next_addr.
        receivers[1].begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=3,
            is_full=True,
            expected_senders=[0],
        )
        h1, p1 = receivers[1].data_addr.rsplit(":", 1)
        with socket.create_connection((h1, int(p1))) as sock:
            gap_byteplane.write_frame(
                sock,
                msg_type=gap_byteplane.MSG_RELAY_DONE,
                stream_id_bytes=sid_bytes,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=3,
                payload=gap_byteplane.RELAY_HOPS_STRUCT.pack(1)
                + gap_byteplane.SYNC_DONE_STRUCT.pack(0, 0),
            )
        with self.assertRaisesRegex(RuntimeError, "relay_next_addr is unset"):
            receivers[1].install(target_version=3, timeout_s=2.0)

    @parameterized.expand(
        [
            ("empty_host", ":1234"),
            ("whitespace_host", "  :1234"),
            ("underscore_port", "127.0.0.1:1_000"),
            ("alpha_port", "127.0.0.1:abc"),
            ("self_loop", None),
        ]
    )
    def test_begin_receive_rejects_invalid_relay_next_addr(
        self, _label: str, bad: str | None
    ) -> None:
        stream_id = uuid.uuid4().hex
        r0 = _make_receiver({"w": [4, 4]}, {"w": "bfloat16"}, stream_id=stream_id)
        self.addCleanup(r0.shutdown)
        with self.assertRaises(ValueError):
            r0.begin_receive(
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                is_full=True,
                expected_senders=[0],
                relay_next_addr=r0.data_addr if bad is None else bad,
            )

    def test_ring_relay_handlers_validation_slice_and_recovery(self) -> None:
        stream_id = uuid.uuid4().hex
        shapes = {"w": [4, 4]}
        dtypes = {"w": "bfloat16"}
        r0 = _make_receiver(shapes, dtypes, stream_id=stream_id)
        r1 = _make_receiver(shapes, dtypes, stream_id=stream_id)
        self.addCleanup(r0.shutdown)
        self.addCleanup(r1.shutdown)

        with self.assertRaisesRegex(ValueError, "is_full must be a bool"):
            r0.begin_receive(
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                is_full=0,  # type: ignore[arg-type]
                expected_senders=[0],
                relay_next_addr=r1.data_addr,
            )
        # Bracketed IPv6 parses cleanly.
        self.assertEqual(
            tpu_delta_receiver._parse_host_port("[::1]:12345"), ("::1", 12345)
        )

        # Handler validates every entry before calling receiver.begin_receive.
        ctx = PluginWeightUpdateContext(
            runners=[
                (
                    "target",
                    SimpleNamespace(
                        model=torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
                    ),
                )
            ],
            tp_rank=0,
            tp_size=2,
            state={tpu_delta_handlers._DELTA_RECEIVER_KEY: r0},
        )
        base_payload = {
            "stream_id": stream_id,
            "base_version": gap_byteplane.FULL_BASE_VERSION,
            "target_version": 1,
            "is_full": True,
            "expected_senders": [0],
        }
        fake_tp_parallel = _parallel()
        fake_tp_parallel.tp_group = SimpleNamespace(cpu_group=object())

        def _passthrough_agree(*_args, local_error=None, **_kwargs):
            if local_error is not None:
                raise local_error

        with (
            patch.object(
                tpu_delta_handlers, "get_parallel", return_value=fake_tp_parallel
            ),
            patch.object(
                tpu_delta_handlers,
                "agree_across_tp",
                side_effect=_passthrough_agree,
            ),
        ):
            with self.assertRaisesRegex(ValueError, "length tp_size=2"):
                tpu_delta_handlers.begin_receive(
                    context=ctx,
                    payload={**base_payload, "relay_next_by_tp": [r1.data_addr]},
                )
            with self.assertRaises(ValueError):
                tpu_delta_handlers.begin_receive(
                    context=ctx,
                    payload={**base_payload, "relay_next_by_tp": [r1.data_addr, "bad"]},
                )
            self.assertIsNone(r0._active_sync)

            # Non-contiguous dim-1 slices relay cleanly across r0 -> r1.
            tpu_delta_handlers.begin_receive(
                context=ctx,
                payload={
                    **base_payload,
                    "relay_next_by_tp": [r1.data_addr, "127.0.0.1:23456"],
                },
            )
        r1.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            is_full=True,
            expected_senders=[0],
        )
        sid_bytes = gap_byteplane.stream_id_to_bytes(stream_id)
        full = torch.arange(16, dtype=torch.float32).reshape(4, 4).to(torch.bfloat16)
        h0, p0 = r0.data_addr.rsplit(":", 1)
        with socket.create_connection((h0, int(p0))) as sock:
            for start in (0, 2):
                chunk = full[:, start : start + 2].contiguous()
                raw = _u8(chunk).tobytes()
                meta = {
                    "name": "w",
                    "dtype": "bfloat16",
                    "global_shape": [4, 4],
                    "slice": [1, start, 2],
                    "encoding": gap_byteplane.ENCODING_FULL_RAW,
                    "adler32": gap_byteplane.adler32_u32(raw),
                }
                gap_byteplane.write_frame(
                    sock,
                    msg_type=gap_byteplane.MSG_RELAY_SHARD,
                    stream_id_bytes=sid_bytes,
                    base_version=gap_byteplane.FULL_BASE_VERSION,
                    target_version=1,
                    payload=gap_byteplane.encode_shard_header(
                        meta, prefix=gap_byteplane.RELAY_HOPS_STRUCT.pack(1)
                    ),
                    body=raw,
                )
            gap_byteplane.write_frame(
                sock,
                msg_type=gap_byteplane.MSG_RELAY_DONE,
                stream_id_bytes=sid_bytes,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                payload=gap_byteplane.RELAY_HOPS_STRUCT.pack(1)
                + gap_byteplane.SYNC_DONE_STRUCT.pack(0, 2),
            )
        out0 = dict(r0.install(target_version=1, timeout_s=5.0))
        out1 = dict(r1.install(target_version=1, timeout_s=5.0))
        self.assertTrue(torch.equal(out0["w"], full))
        self.assertTrue(torch.equal(out1["w"], full))

        # Mixing direct and relay frames in one sync fails loudly.
        r0.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=2,
            is_full=True,
            expected_senders=[0],
            relay_next_addr=r1.data_addr,
        )
        raw_full = _u8(full).tobytes()
        full_meta = {
            "name": "w",
            "dtype": "bfloat16",
            "global_shape": [4, 4],
            "slice": None,
            "encoding": gap_byteplane.ENCODING_FULL_RAW,
            "adler32": gap_byteplane.adler32_u32(raw_full),
        }
        with socket.create_connection((h0, int(p0))) as sock:
            gap_byteplane.write_frame(
                sock,
                msg_type=gap_byteplane.MSG_SHARD,
                stream_id_bytes=sid_bytes,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=2,
                payload=gap_byteplane.encode_shard_header(full_meta),
                body=raw_full,
            )
            gap_byteplane.write_frame(
                sock,
                msg_type=gap_byteplane.MSG_RELAY_DONE,
                stream_id_bytes=sid_bytes,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=2,
                payload=gap_byteplane.RELAY_HOPS_STRUCT.pack(1)
                + gap_byteplane.SYNC_DONE_STRUCT.pack(0, 1),
            )
        with self.assertRaisesRegex(RuntimeError, "Mixing direct and relay"):
            r0.install(target_version=2, timeout_s=2.0)
        self.assertIsNone(r0.committed_version)

        # Overlapping slice is rejected before marking coverage or relaying downstream.
        r0.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=3,
            is_full=True,
            expected_senders=[0],
            relay_next_addr=r1.data_addr,
        )
        r1.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=3,
            is_full=True,
            expected_senders=[0],
        )
        half = full[:2].contiguous()
        raw_half = _u8(half).tobytes()
        half_meta = {
            "name": "w",
            "dtype": "bfloat16",
            "global_shape": [4, 4],
            "slice": [0, 0, 2],
            "encoding": gap_byteplane.ENCODING_FULL_RAW,
            "adler32": gap_byteplane.adler32_u32(raw_half),
        }
        half_bad = (half + 1).contiguous()
        raw_half_bad = _u8(half_bad).tobytes()
        half_bad_meta = {
            **half_meta,
            "adler32": gap_byteplane.adler32_u32(raw_half_bad),
        }
        with socket.create_connection((h0, int(p0))) as sock:
            gap_byteplane.write_frame(
                sock,
                msg_type=gap_byteplane.MSG_RELAY_SHARD,
                stream_id_bytes=sid_bytes,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=3,
                payload=gap_byteplane.encode_shard_header(
                    half_meta, prefix=gap_byteplane.RELAY_HOPS_STRUCT.pack(1)
                ),
                body=raw_half,
            )
            # Wait for shard 1 to finish relaying cleanly before triggering the v=3 overlap error.
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                with r0._cond:
                    r0_done = (
                        r0._active_sync is not None
                        and r0._active_sync.relay_pending == 0
                        and r0._active_sync.shards_received == 1
                    )
                with r1._cond:
                    r1_done = (
                        r1._active_sync is not None
                        and r1._active_sync.shards_received == 1
                    )
                if r0_done and r1_done:
                    break
                time.sleep(0.01)
            else:
                self.fail("Timed out waiting for shard 1 relay before overlap check")
            gap_byteplane.write_frame(
                sock,
                msg_type=gap_byteplane.MSG_RELAY_SHARD,
                stream_id_bytes=sid_bytes,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=3,
                payload=gap_byteplane.encode_shard_header(
                    half_bad_meta, prefix=gap_byteplane.RELAY_HOPS_STRUCT.pack(1)
                ),
                body=raw_half_bad,
            )
        with self.assertRaisesRegex(RuntimeError, "Overlapping slice"):
            r0.install(target_version=3, timeout_s=2.0)
        self.assertIsNone(r0._relay_sock_addr)
        self.assertTrue(torch.equal(r0._mirror["w"][:2], half))
        self.assertTrue(torch.equal(r1._mirror["w"][:2], half))
        with self.assertRaises(TimeoutError):
            r1.install(target_version=3, timeout_s=0.3)

        # Recovery immediately after relaying shard 1 to r1 and failing locally must reconnect cleanly
        # to the SAME r1.data_addr (regression: _abort_relay_sock must clear _relay_sock_addr).
        r0.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=4,
            is_full=True,
            expected_senders=[0],
            relay_next_addr=r1.data_addr,
        )
        r1.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=4,
            is_full=True,
            expected_senders=[0],
        )
        with socket.create_connection((h0, int(p0))) as sock:
            gap_byteplane.write_frame(
                sock,
                msg_type=gap_byteplane.MSG_RELAY_SHARD,
                stream_id_bytes=sid_bytes,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=4,
                payload=gap_byteplane.encode_shard_header(
                    full_meta, prefix=gap_byteplane.RELAY_HOPS_STRUCT.pack(1)
                ),
                body=raw_full,
            )
            gap_byteplane.write_frame(
                sock,
                msg_type=gap_byteplane.MSG_RELAY_DONE,
                stream_id_bytes=sid_bytes,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=4,
                payload=gap_byteplane.RELAY_HOPS_STRUCT.pack(1)
                + gap_byteplane.SYNC_DONE_STRUCT.pack(0, 1),
            )
        self.assertTrue(
            torch.equal(dict(r0.install(target_version=4, timeout_s=5.0))["w"], full)
        )
        self.assertTrue(
            torch.equal(dict(r1.install(target_version=4, timeout_s=5.0))["w"], full)
        )
        self.assertEqual(r0.committed_version, 4)
        self.assertEqual(r1.committed_version, 4)
        self.assertIsNone(r0._relay_sock)

        # Hold a non-listening socket so the OS cannot reassign dead_addr mid-test.
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as closed_sock:
            closed_sock.bind(("127.0.0.1", 0))
            dead_addr = f"127.0.0.1:{closed_sock.getsockname()[1]}"
            r0.begin_receive(
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=5,
                is_full=True,
                expected_senders=[0],
                relay_next_addr=dead_addr,
            )
            with socket.create_connection((h0, int(p0))) as sock:
                gap_byteplane.write_frame(
                    sock,
                    msg_type=gap_byteplane.MSG_RELAY_SHARD,
                    stream_id_bytes=sid_bytes,
                    base_version=gap_byteplane.FULL_BASE_VERSION,
                    target_version=5,
                    payload=gap_byteplane.encode_shard_header(
                        full_meta, prefix=gap_byteplane.RELAY_HOPS_STRUCT.pack(1)
                    ),
                    body=raw_full,
                )
                gap_byteplane.write_frame(
                    sock,
                    msg_type=gap_byteplane.MSG_RELAY_DONE,
                    stream_id_bytes=sid_bytes,
                    base_version=gap_byteplane.FULL_BASE_VERSION,
                    target_version=5,
                    payload=gap_byteplane.RELAY_HOPS_STRUCT.pack(1)
                    + gap_byteplane.SYNC_DONE_STRUCT.pack(0, 1),
                )
            with self.assertRaises(RuntimeError):
                r0.install(target_version=5, timeout_s=5.0)
        self.assertIsNone(r0.committed_version)

        # Recovery full sync on v=6 succeeds cleanly.
        r0.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=6,
            is_full=True,
            expected_senders=[0],
            relay_next_addr=r1.data_addr,
        )
        r1.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=6,
            is_full=True,
            expected_senders=[0],
        )
        with socket.create_connection((h0, int(p0))) as sock:
            gap_byteplane.write_frame(
                sock,
                msg_type=gap_byteplane.MSG_RELAY_SHARD,
                stream_id_bytes=sid_bytes,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=6,
                payload=gap_byteplane.encode_shard_header(
                    full_meta, prefix=gap_byteplane.RELAY_HOPS_STRUCT.pack(1)
                ),
                body=raw_full,
            )
            gap_byteplane.write_frame(
                sock,
                msg_type=gap_byteplane.MSG_RELAY_DONE,
                stream_id_bytes=sid_bytes,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=6,
                payload=gap_byteplane.RELAY_HOPS_STRUCT.pack(1)
                + gap_byteplane.SYNC_DONE_STRUCT.pack(0, 1),
            )
        self.assertTrue(
            torch.equal(dict(r0.install(target_version=6, timeout_s=5.0))["w"], full)
        )
        self.assertTrue(
            torch.equal(dict(r1.install(target_version=6, timeout_s=5.0))["w"], full)
        )
        self.assertEqual(r0.committed_version, 6)
        self.assertEqual(r1.committed_version, 6)

        # Unbracketed multi-colon hosts and non-canonical self-loop addresses are rejected.
        with self.assertRaises(ValueError):
            r0.validate_relay_next_addr("::1:12345")
        with self.assertRaises(ValueError):
            r0.validate_relay_next_addr(f"{h0}:0{p0}")

        # Stray brackets in bind_ip are rejected loudly.
        with self.assertRaisesRegex(ValueError, "Invalid bind_ip"):
            tpu_delta_receiver.TpuDeltaReceiver(
                model=torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16),
                controller_address="127.0.0.1:1",
                job_name="eng0",
                stream_id=stream_id,
                weight_shapes=shapes,
                weight_dtypes=dtypes,
                tp_size=1,
                tp_rank=0,
                ep_size=1,
                ep_rank=0,
                bind_ip="[[::1]]",
                register_with_controller=False,
            )

        # Hyphenated uppercase UUID stream_id canonicalizes to lowercase hex.
        hyphen_sid = str(uuid.UUID(hex=stream_id)).upper()
        r0.begin_receive(
            stream_id=hyphen_sid,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=7,
            is_full=True,
            expected_senders=[0],
        )
        self.assertEqual(r0._active_sync.stream_id, stream_id)

    def test_begin_receive_tp_rollback_and_non_shard_warning(self) -> None:
        stream_id = uuid.uuid4().hex
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        runner = SimpleNamespace(
            model=model,
            model_config=SimpleNamespace(quantization=None, dtype=torch.bfloat16),
        )
        fake_parallel = _parallel()
        fake_parallel.tp_group = SimpleNamespace(
            cpu_group=object(), device_group=object()
        )
        ctx = PluginWeightUpdateContext(
            runners=[("target", runner)], tp_rank=0, tp_size=2, state={}
        )
        with (
            patch.object(
                tpu_delta_handlers, "get_parallel", return_value=fake_parallel
            ),
            patch.object(tpu_delta_handlers, "get_exec", return_value=_exec_config()),
            patch.object(tpu_delta_handlers, "TpuDeltaReceiver") as create_receiver,
            self.assertLogs(tpu_delta_handlers.logger, level="WARNING") as logs,
        ):
            tpu_delta_handlers.init_receiver(
                context=ctx,
                payload={
                    "controller_address": "127.0.0.1:1",
                    "job_name": "eng0",
                    "stream_id": stream_id,
                    "weight_shapes": {"w": [4, 4]},
                    "weight_dtypes": {"w": "bfloat16"},
                },
            )
        create_receiver.assert_called_once()
        self.assertTrue(any("tp_shard_non_expert=False" in msg for msg in logs.output))

        receiver = _make_receiver({"w": [4, 4]}, {"w": "bfloat16"}, stream_id=stream_id)
        self.addCleanup(receiver.shutdown)
        ctx.state[tpu_delta_handlers._DELTA_RECEIVER_KEY] = receiver
        with (
            patch.object(
                tpu_delta_handlers, "get_parallel", return_value=fake_parallel
            ),
            patch.object(
                tpu_delta_handlers,
                "agree_across_tp",
                side_effect=RuntimeError("peer rank 1 failed"),
            ),
        ):
            with self.assertRaisesRegex(RuntimeError, "peer rank 1 failed"):
                tpu_delta_handlers.begin_receive(
                    context=ctx,
                    payload={
                        "stream_id": stream_id,
                        "base_version": gap_byteplane.FULL_BASE_VERSION,
                        "target_version": 1,
                        "is_full": True,
                        "expected_senders": [0],
                    },
                )
        self.assertIsNone(receiver._active_sync)

    def test_stale_client_socket_aborted_and_post_done_rst_ignored(self) -> None:
        stream_id = uuid.uuid4().hex
        receiver = _make_receiver({"w": [4, 4]}, {"w": "bfloat16"}, stream_id=stream_id)
        self.addCleanup(receiver.shutdown)
        host, port_s = receiver.data_addr.rsplit(":", 1)
        w1 = torch.ones(4, 4, dtype=torch.bfloat16)
        w2 = torch.full((4, 4), 2.0, dtype=torch.bfloat16)
        raw1 = _u8(w1).tobytes()
        raw2 = _u8(w2).tobytes()

        # Timeout on v=1 aborts open sockets so delayed v=1 frames cannot poison v=2.
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            is_full=True,
            expected_senders=[0],
        )
        with socket.create_connection((host, int(port_s))) as stale_sock:
            deadline = time.monotonic() + 2.0
            while time.monotonic() < deadline:
                with receiver._clients_lock:
                    if receiver._client_sockets:
                        break
                time.sleep(0.01)
            with self.assertRaises(TimeoutError):
                receiver.install(target_version=1, timeout_s=0.05)
            # Recovery v=2 succeeds even if stale_sock tries to send a v=1 frame.
            receiver.begin_receive(
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=2,
                is_full=True,
                expected_senders=[0],
            )
            try:
                _send_shard(
                    stale_sock,
                    stream_id=stream_id,
                    base_version=gap_byteplane.FULL_BASE_VERSION,
                    target_version=1,
                    name="w",
                    dtype_name="bfloat16",
                    global_shape=[4, 4],
                    dst_slice=None,
                    encoding=gap_byteplane.ENCODING_FULL_RAW,
                    body=raw1,
                    adler32=gap_byteplane.adler32_u32(raw1),
                )
            except OSError:
                pass
            time.sleep(0.05)
            with socket.create_connection((host, int(port_s))) as fresh_sock:
                _send_shard(
                    fresh_sock,
                    stream_id=stream_id,
                    base_version=gap_byteplane.FULL_BASE_VERSION,
                    target_version=2,
                    name="w",
                    dtype_name="bfloat16",
                    global_shape=[4, 4],
                    dst_slice=None,
                    encoding=gap_byteplane.ENCODING_FULL_RAW,
                    body=raw2,
                    adler32=gap_byteplane.adler32_u32(raw2),
                )
                _send_done(
                    fresh_sock,
                    stream_id=stream_id,
                    base_version=gap_byteplane.FULL_BASE_VERSION,
                    target_version=2,
                    sender_rank=0,
                    shard_count=1,
                )
                out_v2 = dict(receiver.install(target_version=2, timeout_s=5.0))
                self.assertTrue(torch.equal(out_v2["w"], w2))
                self.assertEqual(receiver.committed_version, 2)

                # Resetting an idle post-DONE socket during v=3 must not abort v=3.
                receiver.begin_receive(
                    stream_id=stream_id,
                    base_version=2,
                    target_version=3,
                    is_full=False,
                    expected_senders=[0],
                )
                fresh_sock.setsockopt(
                    socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0)
                )
            time.sleep(0.05)
            with socket.create_connection((host, int(port_s))) as s3:
                _send_done(
                    s3,
                    stream_id=stream_id,
                    base_version=2,
                    target_version=3,
                    sender_rank=0,
                    shard_count=0,
                )
            self.assertEqual(receiver.install(target_version=3, timeout_s=5.0), [])
            self.assertEqual(receiver.committed_version, 3)

    def test_begin_receive_rejected_during_h2d_and_shutdown_waits(self) -> None:
        stream_id = uuid.uuid4().hex
        receiver = _make_receiver({"w": [4, 4]}, {"w": "bfloat16"}, stream_id=stream_id)
        self.addCleanup(receiver.shutdown)
        w = torch.ones(4, 4, dtype=torch.bfloat16)
        _anchor_single_tensor(
            receiver, stream_id=stream_id, name="w", tensor=w, target_version=1
        )
        host, port_s = receiver.data_addr.rsplit(":", 1)
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=1,
            target_version=2,
            is_full=False,
            expected_senders=[0],
        )
        with socket.create_connection((host, int(port_s))) as sock:
            _send_shard(
                sock,
                stream_id=stream_id,
                base_version=1,
                target_version=2,
                name="w",
                dtype_name="bfloat16",
                global_shape=[4, 4],
                dst_slice=None,
                encoding=gap_byteplane.ENCODING_FULL_RAW,
                body=_u8(w).tobytes(),
                adler32=gap_byteplane.adler32_u32(_u8(w)),
            )
            _send_done(
                sock,
                stream_id=stream_id,
                base_version=1,
                target_version=2,
                sender_rank=0,
                shard_count=1,
            )

        entered_h2d = threading.Event()
        release_h2d = threading.Event()
        orig_h2d = receiver._h2d_chunk

        def _blocked_h2d(names: list[str], **kwargs: Any):
            entered_h2d.set()
            release_h2d.wait(timeout=5.0)
            return orig_h2d(names, **kwargs)

        install_err: list[BaseException] = []
        with patch.object(receiver, "_h2d_chunk", side_effect=_blocked_h2d):
            t_install = threading.Thread(
                target=lambda: _run_capture(
                    lambda: receiver.install(target_version=2, timeout_s=5.0),
                    install_err,
                )
            )
            t_shutdown = threading.Thread(target=receiver.shutdown)
            try:
                t_install.start()
                self.assertTrue(entered_h2d.wait(timeout=2.0))
                with self.assertRaisesRegex(RuntimeError, "still copying weights"):
                    receiver.begin_receive(
                        stream_id=stream_id,
                        base_version=gap_byteplane.FULL_BASE_VERSION,
                        target_version=3,
                        is_full=True,
                        expected_senders=[0],
                    )
                t_shutdown.start()
                time.sleep(0.05)
                self.assertTrue(t_shutdown.is_alive())
            finally:
                release_h2d.set()
                t_install.join(timeout=5.0)
                t_shutdown.join(timeout=5.0)
            self.assertFalse(t_install.is_alive())
            self.assertFalse(t_shutdown.is_alive())
        self.assertEqual(len(install_err), 1)
        self.assertIn("shut down during H2D", str(install_err[0]))
        self.assertIsNone(receiver.committed_version)
        self.assertFalse(receiver._in_h2d)

    def test_h2d_error_drains_device_before_releasing_in_h2d(self) -> None:
        stream_id = uuid.uuid4().hex
        receiver = _make_receiver({"w": [4, 4]}, {"w": "bfloat16"}, stream_id=stream_id)
        self.addCleanup(receiver.shutdown)
        host, port_s = receiver.data_addr.rsplit(":", 1)
        w = torch.ones(4, 4, dtype=torch.bfloat16)
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            is_full=True,
            expected_senders=[0],
        )
        with socket.create_connection((host, int(port_s))) as sock:
            _send_shard(
                sock,
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                name="w",
                dtype_name="bfloat16",
                global_shape=[4, 4],
                dst_slice=None,
                encoding=gap_byteplane.ENCODING_FULL_RAW,
                body=_u8(w).tobytes(),
                adler32=gap_byteplane.adler32_u32(_u8(w)),
            )
            _send_done(
                sock,
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                sender_rank=0,
                shard_count=1,
            )
        in_h2d_on_drain: list[bool] = []

        def _record_sync() -> None:
            in_h2d_on_drain.append(receiver._in_h2d)

        with (
            patch.object(receiver, "_h2d_chunk", side_effect=RuntimeError("copy boom")),
            patch.object(receiver, "_sync_device", side_effect=_record_sync),
        ):
            with self.assertRaisesRegex(RuntimeError, "copy boom"):
                receiver.install(target_version=1, timeout_s=5.0)
        self.assertEqual(in_h2d_on_drain, [True])
        self.assertFalse(receiver._in_h2d)
        self.assertIsNone(receiver.committed_version)

    def test_zero_change_delta_returns_empty_and_commits(self) -> None:
        stream_id = uuid.uuid4().hex
        receiver = _make_receiver({"w": [4, 4]}, {"w": "bfloat16"}, stream_id=stream_id)
        self.addCleanup(receiver.shutdown)
        w = torch.ones(4, 4, dtype=torch.bfloat16)
        _anchor_single_tensor(
            receiver, stream_id=stream_id, name="w", tensor=w, target_version=1
        )
        host, port_s = receiver.data_addr.rsplit(":", 1)
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=1,
            target_version=2,
            is_full=False,
            expected_senders=[0],
        )
        with socket.create_connection((host, int(port_s))) as sock:
            _send_done(
                sock,
                stream_id=stream_id,
                base_version=1,
                target_version=2,
                sender_rank=0,
                shard_count=0,
            )
        self.assertEqual(receiver.install(target_version=2, timeout_s=5.0), [])
        self.assertEqual(receiver.committed_version, 2)

    def test_ipv6_loopback_relay_if_available(self) -> None:
        try:
            with socket.socket(socket.AF_INET6, socket.SOCK_STREAM) as probe:
                probe.bind(("::1", 0))
        except OSError:
            self.skipTest("IPv6 loopback ::1 unavailable")
        stream_id = uuid.uuid4().hex
        shapes = {"w": [4, 4]}
        dtypes = {"w": "bfloat16"}
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        r0 = tpu_delta_receiver.TpuDeltaReceiver(
            model=model,
            controller_address="127.0.0.1:1",
            job_name="eng0",
            stream_id=stream_id,
            weight_shapes=shapes,
            weight_dtypes=dtypes,
            tp_size=1,
            tp_rank=0,
            ep_size=1,
            ep_rank=0,
            bind_ip="[::1]",
            register_with_controller=False,
        )
        r1 = tpu_delta_receiver.TpuDeltaReceiver(
            model=model,
            controller_address="127.0.0.1:1",
            job_name="eng1",
            stream_id=stream_id,
            weight_shapes=shapes,
            weight_dtypes=dtypes,
            tp_size=1,
            tp_rank=0,
            ep_size=1,
            ep_rank=0,
            bind_ip="::1",
            register_with_controller=False,
        )
        self.addCleanup(r0.shutdown)
        self.addCleanup(r1.shutdown)
        self.assertTrue(r0.data_addr.startswith("[::1]:"))
        r0.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            is_full=True,
            expected_senders=[0],
            relay_next_addr=r1.data_addr,
        )
        r1.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            is_full=True,
            expected_senders=[0],
        )
        full = torch.arange(16, dtype=torch.float32).reshape(4, 4).to(torch.bfloat16)
        raw = _u8(full).tobytes()
        meta = {
            "name": "w",
            "dtype": "bfloat16",
            "global_shape": [4, 4],
            "slice": None,
            "encoding": gap_byteplane.ENCODING_FULL_RAW,
            "adler32": gap_byteplane.adler32_u32(raw),
        }
        sid_bytes = gap_byteplane.stream_id_to_bytes(stream_id)
        h0, p0 = tpu_delta_receiver._parse_host_port(r0.data_addr)
        with socket.create_connection((h0, p0)) as sock:
            gap_byteplane.write_frame(
                sock,
                msg_type=gap_byteplane.MSG_RELAY_SHARD,
                stream_id_bytes=sid_bytes,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                payload=gap_byteplane.encode_shard_header(
                    meta, prefix=gap_byteplane.RELAY_HOPS_STRUCT.pack(1)
                ),
                body=raw,
            )
            gap_byteplane.write_frame(
                sock,
                msg_type=gap_byteplane.MSG_RELAY_DONE,
                stream_id_bytes=sid_bytes,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                payload=gap_byteplane.RELAY_HOPS_STRUCT.pack(1)
                + gap_byteplane.SYNC_DONE_STRUCT.pack(0, 1),
            )
        self.assertTrue(
            torch.equal(dict(r0.install(target_version=1, timeout_s=5.0))["w"], full)
        )
        self.assertTrue(
            torch.equal(dict(r1.install(target_version=1, timeout_s=5.0))["w"], full)
        )
        self.assertIsNone(r0._relay_sock)

    def test_plugin_weight_update_integration(self) -> None:
        stream_id = uuid.uuid4().hex
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        weight_updater = SimpleNamespace(
            load_rejection=lambda _op: None,
            load_weights_from_distributed=MagicMock(return_value=(True, "Success")),
        )
        target = SimpleNamespace(
            model=model,
            model_config=SimpleNamespace(quantization=None, dtype=torch.bfloat16),
            weight_updater=weight_updater,
        )
        platform_handlers = TpuSRTPlatform.get_weight_update_handlers(SimpleNamespace())
        manager = None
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
                patch.object(
                    tpu_delta_handlers, "get_parallel", return_value=_parallel()
                ),
                patch.object(
                    tpu_delta_handlers, "get_exec", return_value=_exec_config()
                ),
                patch.object(tpu_delta_receiver, "_register_endpoint"),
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
                        handler="tpu_delta.init_receiver",
                        payload={
                            "controller_address": "127.0.0.1:1",
                            "job_name": "eng0",
                            "stream_id": stream_id,
                            "weight_shapes": {"w": [4, 4]},
                            "weight_dtypes": {"w": "bfloat16"},
                            "bind_ip": "127.0.0.1",
                        },
                    )
                )
                self.assertTrue(init_out.success, init_out.message)
                receiver = manager._plugin_state[tpu_delta_handlers._DELTA_RECEIVER_KEY]

                begin_out = manager.plugin_weight_update(
                    PluginWeightUpdateReqInput(
                        handler="tpu_delta.begin_receive",
                        payload={
                            "stream_id": stream_id,
                            "base_version": gap_byteplane.FULL_BASE_VERSION,
                            "target_version": 1,
                            "is_full": True,
                            "expected_senders": [0],
                        },
                    )
                )
                self.assertTrue(begin_out.success, begin_out.message)
                w = torch.ones(4, 4, dtype=torch.bfloat16)
                host, port_s = receiver.data_addr.rsplit(":", 1)
                with socket.create_connection((host, int(port_s))) as sock:
                    _send_shard(
                        sock,
                        stream_id=stream_id,
                        base_version=gap_byteplane.FULL_BASE_VERSION,
                        target_version=1,
                        name="w",
                        dtype_name="bfloat16",
                        global_shape=[4, 4],
                        dst_slice=None,
                        encoding=gap_byteplane.ENCODING_FULL_RAW,
                        body=_u8(w).tobytes(),
                        adler32=gap_byteplane.adler32_u32(_u8(w)),
                    )
                    _send_done(
                        sock,
                        stream_id=stream_id,
                        base_version=gap_byteplane.FULL_BASE_VERSION,
                        target_version=1,
                        sender_rank=0,
                        shard_count=1,
                    )
                install_out = manager.plugin_weight_update(
                    PluginWeightUpdateReqInput(
                        handler="tpu_delta.install",
                        payload={"target_version": 1, "timeout_s": 5.0},
                    )
                )
                self.assertTrue(install_out.success, install_out.message)
                self.assertEqual(install_out.received_tensor_counts, [1])
                weight_updater.load_weights_from_distributed.assert_called_once()

                begin_v2 = manager.plugin_weight_update(
                    PluginWeightUpdateReqInput(
                        handler="tpu_delta.begin_receive",
                        payload={
                            "stream_id": stream_id,
                            "base_version": 1,
                            "target_version": 2,
                            "is_full": False,
                            "expected_senders": [0],
                        },
                    )
                )
                self.assertTrue(begin_v2.success, begin_v2.message)
                timeout_out = manager.plugin_weight_update(
                    PluginWeightUpdateReqInput(
                        handler="tpu_delta.install",
                        payload={"target_version": 2, "timeout_s": 0.05},
                    )
                )
                self.assertFalse(timeout_out.success)
                self.assertIn("timed out", timeout_out.message)
                self.assertEqual(timeout_out.received_tensor_counts, [])
        finally:
            if manager is not None:
                receiver = manager._plugin_state.pop(
                    tpu_delta_handlers._DELTA_RECEIVER_KEY, None
                )
                if receiver is not None:
                    receiver.shutdown()


def _tp_delta_gloo_worker(
    rank: int,
    ready,
    init_path: str,
    stream_id: str,
    name: str,
    full_shape: list[int],
    v1_full: torch.Tensor,
    v2_full: torch.Tensor,
    out_q,
) -> None:
    import torch.distributed as dist

    info: dict[str, Any] = {"error": None}
    receiver = None
    try:
        ready.wait()
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{init_path}",
            rank=rank,
            world_size=2,
        )
        pg = dist.group.WORLD
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        receiver = tpu_delta_receiver.TpuDeltaReceiver(
            model=model,
            controller_address="127.0.0.1:1",
            job_name="eng0",
            stream_id=stream_id,
            weight_shapes={name: full_shape},
            weight_dtypes={name: "bfloat16"},
            tp_size=2,
            tp_rank=rank,
            ep_size=1,
            ep_rank=0,
            bind_ip="127.0.0.1",
            tp_device_group=pg,
            tp_cpu_group=pg,
            tp_shard_non_expert=True,
            register_with_controller=False,
        )
        info["mirror_shape"] = tuple(receiver._mirror[name].shape)
        host, port_s = receiver.data_addr.rsplit(":", 1)

        # v=1 full sync
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            is_full=True,
            expected_senders=[0],
        )
        shard_v1 = v1_full.narrow(0, rank * 128, 128).contiguous()
        raw_v1 = _u8(shard_v1).tobytes()
        with socket.create_connection((host, int(port_s))) as sock:
            _send_shard(
                sock,
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                name=name,
                dtype_name="bfloat16",
                global_shape=full_shape,
                dst_slice=None,
                encoding=gap_byteplane.ENCODING_FULL_RAW,
                body=raw_v1,
                adler32=gap_byteplane.adler32_u32(raw_v1),
            )
            _send_done(
                sock,
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                sender_rank=0,
                shard_count=1,
            )
        w1 = dict(receiver.install(target_version=1, timeout_s=5.0))
        info["v1_match"] = torch.equal(w1[name], v1_full)

        # v=2 asymmetric delta: only rank 0 receives a dirty shard; rank 1 receives 0 shards.
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=1,
            target_version=2,
            is_full=False,
            expected_senders=[0],
        )
        with socket.create_connection((host, int(port_s))) as sock:
            sent = 0
            if rank == 0:
                shard_v2 = v2_full.narrow(0, 0, 128).contiguous()
                enc, body = gap_byteplane.encode_gap_byteplane_zstd(
                    _u8(shard_v1), _u8(shard_v2), dtype_name="bfloat16"
                )
                _send_shard(
                    sock,
                    stream_id=stream_id,
                    base_version=1,
                    target_version=2,
                    name=name,
                    dtype_name="bfloat16",
                    global_shape=full_shape,
                    dst_slice=None,
                    encoding=enc,
                    body=body,
                    adler32=gap_byteplane.adler32_u32(body),
                )
                sent = 1
            _send_done(
                sock,
                stream_id=stream_id,
                base_version=1,
                target_version=2,
                sender_rank=0,
                shard_count=sent,
            )
        loaded_chunks: list[list[str]] = []
        w2 = dict(
            receiver.install(
                target_version=2,
                timeout_s=5.0,
                load_chunk=lambda c: loaded_chunks.append([n for n, _ in c]),
                h2d_chunk_bytes=512 * 1024,
            )
        )
        info["v2_match"] = torch.equal(w2[name], v2_full)
        info["v2_chunks"] = len(loaded_chunks) + 1

        # v=3: rank 0 times out waiting for sender; rank 1 must fail cleanly via agree_across_tp.
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=2,
            target_version=3,
            is_full=False,
            expected_senders=[0],
        )
        if rank == 1:
            with socket.create_connection((host, int(port_s))) as sock:
                _send_done(
                    sock,
                    stream_id=stream_id,
                    base_version=2,
                    target_version=3,
                    sender_rank=0,
                    shard_count=0,
                )
        try:
            receiver.install(target_version=3, timeout_s=0.1 if rank == 0 else 5.0)
            info["v3_failed_cleanly"] = False
        except (TimeoutError, RuntimeError) as exc:
            rank_ok = (
                isinstance(exc, TimeoutError)
                if rank == 0
                else ("tp_rank=0" in str(exc))
            )
            info["v3_failed_cleanly"] = rank_ok and receiver.committed_version is None

        # Handler install with missing receiver on rank 0 must fail rank 1 cleanly.
        ctx = PluginWeightUpdateContext(
            runners=[("target", SimpleNamespace(model=model, weight_updater=None))],
            tp_rank=rank,
            tp_size=2,
            state={}
            if rank == 0
            else {tpu_delta_handlers._DELTA_RECEIVER_KEY: receiver},
        )
        fake_parallel = _parallel()
        fake_parallel.tp_group = SimpleNamespace(cpu_group=pg, device_group=pg)
        with patch.object(
            tpu_delta_handlers, "get_parallel", return_value=fake_parallel
        ):
            try:
                tpu_delta_handlers.install(context=ctx, payload={"target_version": 4})
                info["missing_receiver_failed_cleanly"] = False
            except RuntimeError as exc:
                msg = str(exc)
                info["missing_receiver_failed_cleanly"] = (
                    "init_receiver" in msg if rank == 0 else "tp_rank=0" in msg
                )
    except BaseException as exc:  # noqa: BLE001
        info["error"] = repr(exc)
    finally:
        if receiver is not None:
            receiver.shutdown()
        if dist.is_initialized():
            dist.destroy_process_group()
        out_q.put((rank, info))


def _tp_delta_multichunk_fail_worker(
    rank: int,
    ready,
    init_path: str,
    stream_id: str,
    mismatched_flag: str | None,
    out_q: Any,
) -> None:
    import torch.distributed as dist

    info: dict[str, Any] = {
        "error": None,
        "failed_cleanly": False,
        "committed_version": -1,
    }
    receiver = None
    try:
        ready.wait()
        dist.init_process_group(
            backend="gloo",
            init_method=f"file://{init_path}",
            rank=rank,
            world_size=2,
        )
        pg = dist.group.WORLD
        if mismatched_flag:
            os.environ[mismatched_flag] = str(rank)
        shapes = {
            "model.layers.0.w.weight": [256, 2048],
            "model.layers.1.w.weight": [256, 2048],
            "model.layers.2.small.weight": [64, 64],
        }
        dtypes = {k: "bfloat16" for k in shapes}
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16)
        receiver = tpu_delta_receiver.TpuDeltaReceiver(
            model=model,
            controller_address="127.0.0.1:1",
            job_name="eng0",
            stream_id=stream_id,
            weight_shapes=shapes,
            weight_dtypes=dtypes,
            tp_size=2,
            tp_rank=rank,
            ep_size=1,
            ep_rank=0,
            bind_ip="127.0.0.1",
            tp_device_group=pg,
            tp_cpu_group=pg,
            tp_shard_non_expert=True,
            register_with_controller=False,
        )
        host, port_s = receiver.data_addr.rsplit(":", 1)
        shard = torch.ones(128, 2048, dtype=torch.bfloat16)
        raw = _u8(shard).tobytes()
        small = torch.ones(64, 64, dtype=torch.bfloat16)
        raw_small = _u8(small).tobytes()

        # v=1 full sync with asymmetric local delta next (v=2) verifies lockstep gather vs local separation.
        for tv, is_full, send_small in ((1, True, True), (2, False, rank == 0)):
            bv = gap_byteplane.FULL_BASE_VERSION if is_full else 1
            receiver.begin_receive(
                stream_id=stream_id,
                base_version=bv,
                target_version=tv,
                is_full=is_full,
                expected_senders=[0],
            )
            sent_names = ["model.layers.0.w.weight", "model.layers.1.w.weight"]
            if send_small:
                sent_names.append("model.layers.2.small.weight")
            with socket.create_connection((host, int(port_s))) as sock:
                for name in sent_names:
                    is_small = name.endswith("small.weight")
                    body = raw_small if is_small else raw
                    gshape = [64, 64] if is_small else [256, 2048]
                    _send_shard(
                        sock,
                        stream_id=stream_id,
                        base_version=bv,
                        target_version=tv,
                        name=name,
                        dtype_name="bfloat16",
                        global_shape=gshape,
                        dst_slice=None,
                        encoding=gap_byteplane.ENCODING_FULL_RAW,
                        body=body,
                        adler32=gap_byteplane.adler32_u32(body),
                    )
                _send_done(
                    sock,
                    stream_id=stream_id,
                    base_version=bv,
                    target_version=tv,
                    sender_rank=0,
                    shard_count=len(sent_names),
                )
            if mismatched_flag:
                # Keep both large tensors in one chunk so batching would change the gather shape.
                with patch.object(receiver, "_gather_chunk") as gather:
                    try:
                        receiver.install(
                            target_version=tv, timeout_s=5.0, load_chunk=lambda _: None
                        )
                    except ValueError as exc:
                        info["failed_cleanly"] = (
                            "disagreed on tpu_delta.install gather settings" in str(exc)
                        )
                    gather.assert_not_called()
                info["committed_version"] = receiver.committed_version
                return
            receiver.install(
                target_version=tv,
                timeout_s=5.0,
                load_chunk=lambda _chunk: None,
                h2d_chunk_bytes=1024 * 1024,
            )
            assert receiver.committed_version == tv

        # v=3: rank 0 fails inline gather chunk load; both ranks exit in lockstep with committed_version=None.
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=2,
            target_version=3,
            is_full=False,
            expected_senders=[0],
        )
        with socket.create_connection((host, int(port_s))) as sock:
            for name in ("model.layers.0.w.weight", "model.layers.1.w.weight"):
                _send_shard(
                    sock,
                    stream_id=stream_id,
                    base_version=2,
                    target_version=3,
                    name=name,
                    dtype_name="bfloat16",
                    global_shape=[256, 2048],
                    dst_slice=None,
                    encoding=gap_byteplane.ENCODING_FULL_RAW,
                    body=raw,
                    adler32=gap_byteplane.adler32_u32(raw),
                )
            _send_done(
                sock,
                stream_id=stream_id,
                base_version=2,
                target_version=3,
                sender_rank=0,
                shard_count=2,
            )

        def _load_chunk(_chunk: list[tuple[str, torch.Tensor]]) -> None:
            if rank == 0:
                raise RuntimeError("rank 0 chunk load boom")

        try:
            receiver.install(
                target_version=3,
                timeout_s=5.0,
                load_chunk=_load_chunk,
                h2d_chunk_bytes=1024 * 1024,
            )
        except RuntimeError as exc:
            info["failed_cleanly"] = "rank 0 chunk load boom" in str(exc)
        info["v3_committed_version"] = receiver.committed_version

        # v=4: rank 0 fails on final rank-local chunk _h2d_chunk; install_commit keeps both ranks at None.
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=4,
            is_full=True,
            expected_senders=[0],
        )
        with socket.create_connection((host, int(port_s))) as sock:
            for name in shapes:
                is_small = name.endswith("small.weight")
                body = raw_small if is_small else raw
                gshape = [64, 64] if is_small else [256, 2048]
                _send_shard(
                    sock,
                    stream_id=stream_id,
                    base_version=gap_byteplane.FULL_BASE_VERSION,
                    target_version=4,
                    name=name,
                    dtype_name="bfloat16",
                    global_shape=gshape,
                    dst_slice=None,
                    encoding=gap_byteplane.ENCODING_FULL_RAW,
                    body=body,
                    adler32=gap_byteplane.adler32_u32(body),
                )
            _send_done(
                sock,
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=4,
                sender_rank=0,
                shard_count=len(shapes),
            )
        real_h2d = receiver._h2d_chunk

        def _failing_h2d(
            names: list[str], **kwargs: Any
        ) -> list[tuple[str, torch.Tensor]]:
            if rank == 0 and "model.layers.2.small.weight" in names:
                raise RuntimeError("rank 0 final h2d boom")
            return real_h2d(names, **kwargs)

        with patch.object(receiver, "_h2d_chunk", side_effect=_failing_h2d):
            try:
                receiver.install(
                    target_version=4,
                    timeout_s=5.0,
                    load_chunk=lambda _chunk: None,
                    h2d_chunk_bytes=1024 * 1024,
                )
                info["failed_cleanly"] = False
            except RuntimeError as exc:
                info["failed_cleanly"] = info["failed_cleanly"] and (
                    "rank 0 final h2d boom" in str(exc)
                )
        info["v4_committed_version"] = receiver.committed_version
    except BaseException as exc:  # noqa: BLE001
        info["error"] = repr(exc)
    finally:
        if receiver is not None:
            receiver.shutdown()
        if dist.is_initialized():
            dist.destroy_process_group()
        out_q.put((rank, info))


def _run_capture(fn, out: list[BaseException]) -> None:
    try:
        fn()
    except BaseException as exc:  # noqa: BLE001
        out.append(exc)


if __name__ == "__main__":
    unittest.main()
