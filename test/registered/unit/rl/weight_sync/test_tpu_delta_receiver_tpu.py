# SPDX-License-Identifier: Apache-2.0
"""TPU CI smoke tests for sglang_tpu.rl.weight_sync tpu-delta receiver."""

from __future__ import annotations

import importlib.util
import socket
import threading
import unittest
import uuid
from unittest.mock import patch

import numpy as np
import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

_HAS_DELTA = importlib.util.find_spec("tpu_weight_sync") is not None
if _HAS_DELTA:
    from sglang_tpu.rl.weight_sync import gap_byteplane, tpu_delta_receiver

register_tpu_ci(est_time=15, suite="stage-a-test-tpu-unit", chips=1)


def _detect_tpu() -> bool:
    if importlib.util.find_spec("torch_tpu") is None:
        return False
    try:
        import torch_tpu  # noqa: F401

        torch.empty(1, device="tpu")
        return True
    except Exception:
        return False


_TPU_AVAILABLE = _detect_tpu()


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
    encoding: int,
    body: bytes,
    adler32: int,
) -> None:
    payload = gap_byteplane.encode_shard_payload(
        {
            "name": name,
            "dtype": dtype_name,
            "global_shape": global_shape,
            "slice": None,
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
) -> None:
    gap_byteplane.write_frame(
        sock,
        msg_type=gap_byteplane.MSG_SYNC_DONE,
        stream_id_bytes=gap_byteplane.stream_id_to_bytes(stream_id),
        base_version=base_version,
        target_version=target_version,
        payload=gap_byteplane.SYNC_DONE_STRUCT.pack(0, 1),
    )


@unittest.skipUnless(_TPU_AVAILABLE, "requires TPU")
@unittest.skipUnless(_HAS_DELTA, "Install the tpu-delta extra for delta receiver tests")
class TestTpuDeltaReceiverOnTpu(CustomTestCase):
    def test_pinned_mirror_full_delta_and_error_drain_on_tpu(self) -> None:
        stream_id = uuid.uuid4().hex
        model = torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16).to("tpu")
        receiver = tpu_delta_receiver.TpuDeltaReceiver(
            model=model,
            controller_address="127.0.0.1:1",
            job_name="eng0",
            stream_id=stream_id,
            weight_shapes={"w": [4, 4], "a": [4]},
            weight_dtypes={"w": "bfloat16", "a": "float32"},
            tp_size=1,
            tp_rank=0,
            ep_size=1,
            ep_rank=0,
            bind_ip="127.0.0.1",
            register_with_controller=False,
        )
        self.addCleanup(receiver.shutdown)
        self.assertEqual(receiver._device.type, "tpu")
        self.assertEqual(receiver._mirror["w"].device.type, "cpu")
        self.assertEqual(receiver._mirror["a"].device.type, "cpu")

        host, port_s = receiver.data_addr.rsplit(":", 1)
        w0 = torch.arange(16, dtype=torch.float32).reshape(4, 4).to(torch.bfloat16)
        a0 = torch.arange(4, dtype=torch.float32)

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
                encoding=gap_byteplane.ENCODING_FULL_RAW,
                body=_u8(w0).tobytes(),
                adler32=gap_byteplane.adler32_u32(_u8(w0)),
            )
            _send_shard(
                sock,
                stream_id=stream_id,
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                name="a",
                dtype_name="float32",
                global_shape=[4],
                encoding=gap_byteplane.ENCODING_FULL_RAW,
                body=_u8(a0).tobytes(),
                adler32=gap_byteplane.adler32_u32(_u8(a0)),
            )
            gap_byteplane.write_frame(
                sock,
                msg_type=gap_byteplane.MSG_SYNC_DONE,
                stream_id_bytes=gap_byteplane.stream_id_to_bytes(stream_id),
                base_version=gap_byteplane.FULL_BASE_VERSION,
                target_version=1,
                payload=gap_byteplane.SYNC_DONE_STRUCT.pack(0, 2),
            )
        out_v1 = dict(
            receiver.install(stream_id=stream_id, target_version=1, timeout_s=5.0)
        )
        self.assertEqual(receiver.committed_version, 1)
        self.assertEqual(out_v1["w"].device.type, "tpu")
        self.assertEqual(out_v1["a"].device.type, "tpu")
        self.assertTrue(torch.equal(out_v1["w"].cpu(), w0))
        self.assertTrue(torch.equal(out_v1["a"].cpu(), a0))

        # Delta sync updates only w bit-exactly on TPU.
        w1 = w0.clone()
        w1[2, 3] = 7.5
        enc, body = gap_byteplane.encode_gap_byteplane_zstd(
            _u8(w0), _u8(w1), dtype_name="bfloat16"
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
                name="w",
                dtype_name="bfloat16",
                global_shape=[4, 4],
                encoding=enc,
                body=body,
                adler32=gap_byteplane.adler32_u32(body),
            )
            _send_done(
                sock,
                stream_id=stream_id,
                base_version=1,
                target_version=2,
            )
        out_v2 = dict(
            receiver.install(stream_id=stream_id, target_version=2, timeout_s=5.0)
        )
        self.assertEqual(list(out_v2), ["w"])
        self.assertEqual(out_v2["w"].device.type, "tpu")
        self.assertTrue(torch.equal(out_v2["w"].cpu(), w1))
        self.assertEqual(receiver.committed_version, 2)

        # Partial H2D error drains the TPU device before releasing _in_h2d.
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=2,
            target_version=3,
            is_full=False,
            expected_senders=[0],
        )
        with socket.create_connection((host, int(port_s))) as sock:
            _send_shard(
                sock,
                stream_id=stream_id,
                base_version=2,
                target_version=3,
                name="w",
                dtype_name="bfloat16",
                global_shape=[4, 4],
                encoding=gap_byteplane.ENCODING_FULL_RAW,
                body=_u8(w0).tobytes(),
                adler32=gap_byteplane.adler32_u32(_u8(w0)),
            )
            _send_done(
                sock,
                stream_id=stream_id,
                base_version=2,
                target_version=3,
            )
        drained = threading.Event()
        orig_sync = receiver._sync_device

        def _track_sync() -> None:
            orig_sync()
            drained.set()

        with (
            patch.object(receiver, "_h2d_chunk", side_effect=RuntimeError("tpu boom")),
            patch.object(receiver, "_sync_device", side_effect=_track_sync),
        ):
            with self.assertRaisesRegex(RuntimeError, "tpu boom"):
                receiver.install(stream_id=stream_id, target_version=3, timeout_s=5.0)
        self.assertTrue(drained.is_set())
        self.assertFalse(receiver._in_h2d)
        self.assertIsNone(receiver.committed_version)


if __name__ == "__main__":
    unittest.main()
