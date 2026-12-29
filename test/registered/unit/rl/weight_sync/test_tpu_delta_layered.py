# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for the layer-by-layer tpu-delta reload of quantized engines."""

from __future__ import annotations

import os
import socket
import tempfile
import unittest
import uuid
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import sglang.srt.model_loader.loader as loader_module
import torch
from sglang.srt.layers.quantization.base_config import QuantizeMethodBase
from sglang.srt.managers.scheduler_components.weight_updater import (
    PluginWeightUpdateContext,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

from sglang_tpu.rl.fp8_reload_state import (
    queue_reload_sentinel_checks,
    record_reload_shapes,
    restore_reload_params,
)
from sglang_tpu.rl.weight_sync import (
    gap_byteplane,
    handlers,
    tpu_delta_handlers,
    tpu_delta_layered,
    tpu_delta_receiver,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_N, _K = 4, 6
_LAYERS = 3


class _ToyQuantMethod(QuantizeMethodBase):
    """Channelwise int8 quantization with a K-major transpose, reloadable like TPU FP8.

    Restore and the unwritten-weight check are the real fp8_reload_state ones.
    """

    def __init__(self, stats: dict) -> None:
        self._stats = stats

    def apply(self, layer, *args, **kwargs):
        raise NotImplementedError

    def process_weights_after_loading(self, layer) -> None:
        queue_reload_sentinel_checks(layer)
        record_reload_shapes(layer, ("weight",))
        w = layer.weight.data.to(torch.float32)
        scale = w.abs().amax(dim=1, keepdim=True).clamp_min(1e-6) / 127.0
        layer.weight.data = torch.round(w / scale).to(torch.int8).t().contiguous()
        layer.scale = scale.squeeze(1)
        self._stats["processed"].append(layer.path)
        self._stats["restored_now"].discard(layer.path)

    def restore_weights_before_loading(self, layer) -> None:
        restore_reload_params(layer)
        self._stats["restored"].append(layer.path)
        self._stats["restored_now"].add(layer.path)
        self._stats["peak_restored"] = max(
            self._stats["peak_restored"], len(self._stats["restored_now"])
        )


class _ToyLinear(torch.nn.Module):
    def __init__(self, path: str, stats: dict) -> None:
        super().__init__()
        self.path = path
        self.weight = torch.nn.Parameter(
            torch.zeros(_N, _K, dtype=torch.bfloat16), requires_grad=False
        )
        self.scale = None
        self.quant_method = _ToyQuantMethod(stats)


class _ToyLayer(torch.nn.Module):
    def __init__(self, index: int, stats: dict, *, extra: bool) -> None:
        super().__init__()
        self.mlp = _ToyLinear(f"model.layers.{index}.mlp", stats)
        if extra:
            self.extra = _ToyLinear(f"model.layers.{index}.extra", stats)


class _ToyBody(torch.nn.Module):
    def __init__(self, stats: dict, extra_in_layer: int | None) -> None:
        super().__init__()
        self.layers = torch.nn.ModuleList(
            _ToyLayer(i, stats, extra=(i == extra_in_layer)) for i in range(_LAYERS)
        )


class _ToyModel(torch.nn.Module):
    """Module paths match the tensor names: model.layers.<i>.mlp.weight and lm_head.weight."""

    def __init__(self, *, extra_in_layer: int | None = None) -> None:
        super().__init__()
        self.stats = {
            "processed": [],
            "restored": [],
            "restored_now": set(),
            "peak_restored": 0,
        }
        self.model = _ToyBody(self.stats, extra_in_layer)
        self.lm_head = _ToyLinear("lm_head", self.stats)

    def load_weights(self, named_tensors) -> None:
        params = dict(self.named_parameters())
        for name, tensor in named_tensors:
            param = params[name]
            # A quantized (unrestored) parameter is int8 and K-major: loading into it fails here.
            assert param.dtype == tensor.dtype, (name, param.dtype, tensor.dtype)
            assert param.shape == tensor.shape, (name, param.shape, tensor.shape)
            param.data.copy_(tensor)

    def quantized_state(self) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
        return {
            path: (module.weight.data.clone(), module.scale.clone())
            for path, module in self.named_modules()
            if isinstance(module, _ToyLinear)
        }


def _names() -> list[str]:
    return [f"model.layers.{i}.mlp.weight" for i in range(_LAYERS)] + ["lm_head.weight"]


def _weights(seed: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return {
        name: torch.randn(_N, _K, generator=gen).to(torch.bfloat16) for name in _names()
    }


def _full_reload(weights: dict[str, torch.Tensor]) -> _ToyModel:
    """The reference: restore everything, load everything, post-process everything."""
    model = _ToyModel()
    for _, module in model.named_modules():
        if isinstance(module, _ToyLinear):
            module.quant_method.process_weights_after_loading(module)
    for _, module in model.named_modules():
        if isinstance(module, _ToyLinear):
            module.quant_method.restore_weights_before_loading(module)
    model.load_weights(list(weights.items()))
    for _, module in model.named_modules():
        if isinstance(module, _ToyLinear):
            module.quant_method.process_weights_after_loading(module)
    return model


def _u8(t: torch.Tensor) -> np.ndarray:
    return t.contiguous().reshape(-1).view(torch.uint8).numpy().copy()


def _frame(sock, *, msg_type, stream_id, base_version, target_version, payload):
    gap_byteplane.write_frame(
        sock,
        msg_type=msg_type,
        stream_id_bytes=gap_byteplane.stream_id_to_bytes(stream_id),
        base_version=base_version,
        target_version=target_version,
        payload=payload,
    )


def _send(
    receiver, *, stream_id, base_version, target_version, shards, shapes=None
) -> None:
    """shards: {name: (encoding, body bytes, adler32 of the body)}; shapes: {name: shape}, [_N, _K] if None."""
    is_full = base_version == gap_byteplane.FULL_BASE_VERSION
    receiver.begin_receive(
        stream_id=stream_id,
        base_version=base_version,
        target_version=target_version,
        is_full=is_full,
        expected_senders=[0],
    )
    host, port_s = receiver.data_addr.rsplit(":", 1)
    with socket.create_connection((host, int(port_s))) as sock:
        for name, (encoding, body, adler) in shards.items():
            _frame(
                sock,
                msg_type=gap_byteplane.MSG_SHARD,
                stream_id=stream_id,
                base_version=base_version,
                target_version=target_version,
                payload=gap_byteplane.encode_shard_payload(
                    {
                        "name": name,
                        "dtype": "bfloat16",
                        "global_shape": [_N, _K] if shapes is None else shapes[name],
                        "slice": None,
                        "encoding": encoding,
                        "adler32": adler,
                    },
                    body,
                ),
            )
        _frame(
            sock,
            msg_type=gap_byteplane.MSG_SYNC_DONE,
            stream_id=stream_id,
            base_version=base_version,
            target_version=target_version,
            payload=gap_byteplane.SYNC_DONE_STRUCT.pack(0, len(shards)),
        )


def _full_shards(weights):
    return {
        name: (
            gap_byteplane.ENCODING_FULL_RAW,
            _u8(t).tobytes(),
            gap_byteplane.adler32_u32(_u8(t)),
        )
        for name, t in weights.items()
    }


class _Engine:
    """A model, its receiver and the three session steps the scheduler runs around install."""

    def __init__(self, test: CustomTestCase, model, shapes=None) -> None:
        self.model = model
        shapes = {name: [_N, _K] for name in _names()} if shapes is None else shapes
        self.stream_id = uuid.uuid4().hex
        self.receiver = tpu_delta_receiver.TpuDeltaReceiver(
            model=model,
            controller_address="127.0.0.1:1",
            job_name="eng0",
            stream_id=self.stream_id,
            weight_shapes=shapes,
            weight_dtypes={name: "bfloat16" for name in shapes},
            tp_size=1,
            tp_rank=0,
            ep_size=1,
            ep_rank=0,
            bind_ip="127.0.0.1",
            register_with_controller=False,
        )
        test.addCleanup(self.receiver.shutdown)
        self.loaded: list[list[str]] = []
        self.core_restore_calls = 0
        self.core_postprocess_calls = 0
        updater = SimpleNamespace(load_weights_from_distributed=self._load)
        self.context = PluginWeightUpdateContext(
            runners=[("target", SimpleNamespace(model=model, weight_updater=updater))],
            tp_rank=0,
            tp_size=1,
            state={tpu_delta_handlers._DELTA_RECEIVER_KEY: self.receiver},
        )

    def _load(self, chunk):
        self.loaded.append([name for name, _ in chunk])
        self.model.load_weights(chunk)
        return True, "ok"

    def _core_restore(self, model, target_device) -> None:
        self.core_restore_calls += 1

    def _core_postprocess(self, model, target_device) -> None:
        # The per-module loop of postprocess_weights must find nothing left to do.
        assert list(loader_module._modules_with_quant_method(model)) == []
        self.core_postprocess_calls += 1

    def session(self, *, target_version: int, h2d_chunk_bytes: int = 1 << 20) -> None:
        cpu = torch.device("cpu")
        tpu_delta_layered.defer_restore_for_layered_reload(
            self._core_restore, self.model, cpu
        )
        final = tpu_delta_handlers.install(
            context=self.context,
            payload={
                "target_version": target_version,
                "timeout_s": 5.0,
                "h2d_chunk_bytes": h2d_chunk_bytes,
            },
        )
        if final:
            self._load(final)
        with patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(tp_rank=0),
        ):
            tpu_delta_layered.finish_layered_reload_around_postprocess(
                self._core_postprocess, self.model, cpu
            )


def _initially_quantized(model: _ToyModel) -> _ToyModel:
    for _, module in model.named_modules():
        if isinstance(module, _ToyLinear):
            module.quant_method.process_weights_after_loading(module)
    for key in ("processed", "restored"):
        model.stats[key].clear()
    return model


class _RecordingInstaller:
    def __init__(self) -> None:
        self.events: list[tuple[str, int]] = []

    def begin_unit(self, unit: int) -> None:
        self.events.append(("begin", unit))

    def end_unit(self, unit: int) -> None:
        self.events.append(("end", unit))


_TP_SHAPE = [256, 2048]  # 1 MiB of bf16: large enough to be TP-sharded
_TP_NAMES = ["model.layers.0.proj.weight", "model.layers.1.proj.weight"]


def _tp_layered_worker(rank, init_path, stream_id, v1, v2, out_q) -> None:
    """One of two TP ranks: full sync, a delta dirty on rank 0 only, then a one-sided timeout."""
    import torch.distributed as dist

    info: dict = {"error": None}
    receiver = None
    try:
        dist.init_process_group(
            backend="gloo", init_method=f"file://{init_path}", rank=rank, world_size=2
        )
        group = dist.group.WORLD
        receiver = tpu_delta_receiver.TpuDeltaReceiver(
            model=torch.nn.Linear(4, 4, bias=False, dtype=torch.bfloat16),
            controller_address="127.0.0.1:1",
            job_name="eng0",
            stream_id=stream_id,
            weight_shapes={name: _TP_SHAPE for name in _TP_NAMES},
            weight_dtypes={name: "bfloat16" for name in _TP_NAMES},
            tp_size=2,
            tp_rank=rank,
            ep_size=1,
            ep_rank=0,
            bind_ip="127.0.0.1",
            tp_device_group=group,
            tp_cpu_group=group,
            tp_shard_non_expert=True,
            register_with_controller=False,
        )

        def shard(full: torch.Tensor) -> torch.Tensor:
            return full.narrow(0, rank * 128, 128).contiguous()

        def run(target_version: int, shards: dict, timeout_s: float = 5.0):
            _send_tp(
                receiver,
                stream_id=stream_id,
                target_version=target_version,
                shards=shards,
            )
            installer = _RecordingInstaller()
            loaded: dict[str, torch.Tensor] = {}
            final = receiver.install(
                target_version=target_version,
                timeout_s=timeout_s,
                load_chunk=lambda chunk: loaded.update(dict(chunk)),
                h2d_chunk_bytes=1 << 30,
                unit_installer=installer,
            )
            loaded.update(dict(final))
            return installer.events, loaded

        events, loaded = run(
            1,
            {
                name: (gap_byteplane.ENCODING_FULL_RAW, _u8(shard(v1[name])).tobytes())
                for name in _TP_NAMES
            },
        )
        info["v1_events"] = events
        info["v1_match"] = all(torch.equal(loaded[n], v1[n]) for n in _TP_NAMES)

        dirty = _TP_NAMES[1]
        delta = {}
        if rank == 0:
            delta[dirty] = gap_byteplane.encode_gap_byteplane_zstd(
                _u8(shard(v1[dirty])), _u8(shard(v2[dirty])), dtype_name="bfloat16"
            )
        events, loaded = run(2, delta)
        info["v2_events"] = events
        info["v2_loaded"] = sorted(loaded)
        info["v2_match"] = torch.equal(loaded[dirty], v2[dirty])

        # v=3: rank 0 never hears from its sender; rank 1 must fail with it, not hang.
        receiver.begin_receive(
            stream_id=stream_id,
            base_version=2,
            target_version=3,
            is_full=False,
            expected_senders=[0],
        )
        if rank == 1:
            host, port_s = receiver.data_addr.rsplit(":", 1)
            with socket.create_connection((host, int(port_s))) as sock:
                _frame(
                    sock,
                    msg_type=gap_byteplane.MSG_SYNC_DONE,
                    stream_id=stream_id,
                    base_version=2,
                    target_version=3,
                    payload=gap_byteplane.SYNC_DONE_STRUCT.pack(0, 0),
                )
        try:
            receiver.install(
                target_version=3,
                timeout_s=0.1 if rank == 0 else 5.0,
                load_chunk=lambda chunk: None,
                unit_installer=_RecordingInstaller(),
            )
            info["v3_failed_cleanly"] = False
        except (TimeoutError, RuntimeError):
            info["v3_failed_cleanly"] = receiver.committed_version is None
    except BaseException as exc:  # noqa: BLE001 — reported to the parent
        info["error"] = repr(exc)
    finally:
        if receiver is not None:
            receiver.shutdown()
        out_q.put((rank, info))


def _send_tp(receiver, *, stream_id, target_version, shards) -> None:
    """shards: {name: (encoding, body)} for this rank's TP shard; base is the previous version."""
    base_version = (
        gap_byteplane.FULL_BASE_VERSION if target_version == 1 else target_version - 1
    )
    receiver.begin_receive(
        stream_id=stream_id,
        base_version=base_version,
        target_version=target_version,
        is_full=target_version == 1,
        expected_senders=[0],
    )
    host, port_s = receiver.data_addr.rsplit(":", 1)
    with socket.create_connection((host, int(port_s))) as sock:
        for name, (encoding, body) in shards.items():
            _frame(
                sock,
                msg_type=gap_byteplane.MSG_SHARD,
                stream_id=stream_id,
                base_version=base_version,
                target_version=target_version,
                payload=gap_byteplane.encode_shard_payload(
                    {
                        "name": name,
                        "dtype": "bfloat16",
                        "global_shape": _TP_SHAPE,
                        "slice": None,
                        "encoding": encoding,
                        "adler32": gap_byteplane.adler32_u32(body),
                    },
                    body,
                ),
            )
        _frame(
            sock,
            msg_type=gap_byteplane.MSG_SYNC_DONE,
            stream_id=stream_id,
            base_version=base_version,
            target_version=target_version,
            payload=gap_byteplane.SYNC_DONE_STRUCT.pack(0, len(shards)),
        )


class TestTpuDeltaLayeredReload(CustomTestCase):
    def setUp(self) -> None:
        env = patch.dict(os.environ, {tpu_delta_layered.LAYERED_RELOAD_ENV: "1"})
        env.start()
        self.addCleanup(env.stop)

    def _assert_same_quantized(self, model: _ToyModel, reference: _ToyModel) -> None:
        got, want = model.quantized_state(), reference.quantized_state()
        self.assertEqual(sorted(got), sorted(want))
        for path in want:
            self.assertEqual(got[path][0].dtype, torch.int8, path)
            self.assertTrue(torch.equal(got[path][0], want[path][0]), path)
            self.assertTrue(torch.equal(got[path][1], want[path][1]), path)

    def test_full_then_delta_equal_a_full_reload_and_restore_one_layer_at_a_time(
        self,
    ) -> None:
        engine = _Engine(self, _initially_quantized(_ToyModel()))
        stats = engine.model.stats

        v1 = _weights(seed=1)
        _send(
            engine.receiver,
            stream_id=engine.stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            shards=_full_shards(v1),
        )
        engine.session(target_version=1)
        self._assert_same_quantized(engine.model, _full_reload(v1))
        # The non-layer unit first, then layer by layer; never two units restored at once.
        self.assertEqual(
            stats["processed"],
            ["lm_head"] + [f"model.layers.{i}.mlp" for i in range(_LAYERS)],
        )
        self.assertEqual(stats["peak_restored"], 1)
        self.assertEqual(engine.core_restore_calls, 0)
        self.assertEqual(engine.core_postprocess_calls, 1)
        self.assertEqual(engine.receiver.committed_version, 1)

        # A delta that changes one element of layer 1 reloads layer 1 only.
        for key in ("processed", "restored"):
            stats[key].clear()
        engine.loaded.clear()
        v2 = {name: t.clone() for name, t in v1.items()}
        name = "model.layers.1.mlp.weight"
        v2[name][2, 3] = 2.5
        encoding, body = gap_byteplane.encode_gap_byteplane_zstd(
            _u8(v1[name]), _u8(v2[name]), dtype_name="bfloat16"
        )
        _send(
            engine.receiver,
            stream_id=engine.stream_id,
            base_version=1,
            target_version=2,
            shards={name: (encoding, body, gap_byteplane.adler32_u32(body))},
        )
        engine.session(target_version=2)
        self.assertEqual(stats["restored"], ["model.layers.1.mlp"])
        self.assertEqual(stats["processed"], ["model.layers.1.mlp"])
        self.assertEqual(engine.loaded, [[name]])
        self._assert_same_quantized(engine.model, _full_reload(v2))
        self.assertEqual(engine.receiver.committed_version, 2)

    def test_small_chunks_still_load_a_whole_layer_before_quantizing_it(self) -> None:
        engine = _Engine(self, _initially_quantized(_ToyModel()))
        v1 = _weights(seed=3)
        _send(
            engine.receiver,
            stream_id=engine.stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            shards=_full_shards(v1),
        )
        engine.session(target_version=1, h2d_chunk_bytes=8)
        self.assertEqual(
            engine.loaded,
            [["lm_head.weight"]]
            + [[f"model.layers.{i}.mlp.weight"] for i in range(_LAYERS)],
        )
        self._assert_same_quantized(engine.model, _full_reload(v1))

    def test_restored_weight_that_no_tensor_writes_fails_the_reload(self) -> None:
        # layers.0.extra is quantized but the trainer sends no tensor for it.
        engine = _Engine(self, _initially_quantized(_ToyModel(extra_in_layer=0)))
        v1 = _weights(seed=4)
        _send(
            engine.receiver,
            stream_id=engine.stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            shards=_full_shards(v1),
        )
        with self.assertRaisesRegex(RuntimeError, "did not fully write"):
            engine.session(target_version=1)
        self.assertIsNone(engine.receiver.committed_version)

    def test_install_without_an_open_reload_is_refused(self) -> None:
        engine = _Engine(self, _initially_quantized(_ToyModel()))
        with self.assertRaisesRegex(RuntimeError, "opened no layered reload"):
            tpu_delta_handlers.install(
                context=engine.context, payload={"target_version": 1}
            )

    def test_switch_off_keeps_the_core_session_and_the_refusal(self) -> None:
        model = _initially_quantized(_ToyModel())
        calls: list[str] = []
        with patch.dict(os.environ, {tpu_delta_layered.LAYERED_RELOAD_ENV: "0"}):
            tpu_delta_layered.defer_restore_for_layered_reload(
                lambda m, d: calls.append("restore"), model, torch.device("cpu")
            )
            self.assertIsNone(tpu_delta_layered.open_reload(model))
            tpu_delta_layered.finish_layered_reload_around_postprocess(
                lambda m, d: calls.append("postprocess"), model, torch.device("cpu")
            )
            self.assertEqual(calls, ["restore", "postprocess"])
            self._assert_init_refused(quantization="fp8", regex="unquantized BF16")

    def test_switch_on_accepts_fp8_only(self) -> None:
        self._assert_init_refused(quantization="awq", regex="unquantized BF16")
        built: list[dict] = []
        runner = SimpleNamespace(
            model=_ToyModel(),
            model_config=SimpleNamespace(quantization="fp8", dtype=torch.bfloat16),
        )
        ctx = PluginWeightUpdateContext(
            runners=[("target", runner)], tp_rank=0, tp_size=1, state={}
        )
        with (
            patch.object(
                tpu_delta_handlers,
                "get_parallel",
                return_value=SimpleNamespace(pp_size=1, moe_ep_size=1, moe_ep_rank=0),
            ),
            patch.object(
                tpu_delta_handlers,
                "get_exec",
                return_value=SimpleNamespace(moe=SimpleNamespace(ep_join_mode=None)),
            ),
            patch.object(
                tpu_delta_handlers,
                "TpuDeltaReceiver",
                side_effect=lambda **kwargs: built.append(kwargs) or object(),
            ),
        ):
            tpu_delta_handlers.init_receiver(context=ctx, payload=self._payload())
        self.assertEqual(len(built), 1)

    def test_tpu_sync_is_refused_on_a_layered_engine(self) -> None:
        ctx = PluginWeightUpdateContext(
            runners=[("target", SimpleNamespace(model=_ToyModel()))],
            tp_rank=0,
            tp_size=1,
            state={},
        )
        with (
            patch.object(
                handlers,
                "get_parallel",
                return_value=SimpleNamespace(pp_size=1, moe_ep_size=1, moe_ep_rank=0),
            ),
            patch.object(
                handlers,
                "get_exec",
                return_value=SimpleNamespace(moe=SimpleNamespace(ep_join_mode=None)),
            ),
            self.assertRaisesRegex(ValueError, "through tpu-delta only"),
        ):
            handlers.init_receiver(context=ctx, payload=self._payload())

    def test_two_tp_ranks_reload_the_same_layers_when_one_rank_is_dirty(self) -> None:
        import multiprocessing as mp

        with tempfile.NamedTemporaryFile(delete=False) as init_file:
            init_path = init_file.name
        self.addCleanup(lambda: os.path.exists(init_path) and os.unlink(init_path))
        base = (torch.arange(256 * 2048, dtype=torch.float32) % 64).reshape(256, 2048)
        v1 = {name: (base + i).to(torch.bfloat16) for i, name in enumerate(_TP_NAMES)}
        v2 = {name: t.clone() for name, t in v1.items()}
        v2[_TP_NAMES[1]][0, 3] = 7.5  # in rank 0's shard only

        ctx = mp.get_context("spawn")
        out_q = ctx.Queue()
        stream_id = uuid.uuid4().hex
        procs = [
            ctx.Process(
                target=_tp_layered_worker,
                args=(rank, init_path, stream_id, v1, v2, out_q),
            )
            for rank in (0, 1)
        ]
        for proc in procs:
            proc.start()
        for proc in procs:
            proc.join(timeout=60)
            self.assertEqual(proc.exitcode, 0)
        results = dict(out_q.get(timeout=5) for _ in range(2))
        for rank in (0, 1):
            info = results[rank]
            self.assertIsNone(info["error"], f"rank {rank}: {info['error']}")
            self.assertTrue(info["v1_match"])
            # The last layer stays open for the scheduler's load of the final chunk.
            self.assertEqual(
                info["v1_events"], [("begin", 0), ("end", 0), ("begin", 1)]
            )
            self.assertEqual(info["v2_events"], [("begin", 1)])
            self.assertEqual(info["v2_loaded"], [_TP_NAMES[1]])
            self.assertTrue(info["v2_match"])
            self.assertTrue(info["v3_failed_cleanly"])

    def test_unit_of(self) -> None:
        self.assertEqual(tpu_delta_layered.unit_of("model.layers.12.mlp.experts"), 12)
        self.assertEqual(tpu_delta_layered.unit_of("layers.3.self_attn.q_proj"), 3)
        self.assertEqual(
            tpu_delta_layered.unit_of("lm_head.weight"),
            tpu_delta_layered.NON_LAYER_UNIT,
        )
        self.assertEqual(
            tpu_delta_layered.unit_of("model.sublayers.4.x"),
            tpu_delta_layered.NON_LAYER_UNIT,
        )

    def _payload(self) -> dict:
        return {
            "controller_address": "127.0.0.1:1",
            "job_name": "eng0",
            "stream_id": uuid.uuid4().hex,
            "weight_shapes": {"w": [4, 4]},
            "weight_dtypes": {"w": "bfloat16"},
        }

    def _assert_init_refused(self, *, quantization: str, regex: str) -> None:
        runner = SimpleNamespace(
            model=_ToyModel(),
            model_config=SimpleNamespace(
                quantization=quantization, dtype=torch.bfloat16
            ),
        )
        ctx = PluginWeightUpdateContext(
            runners=[("target", runner)], tp_rank=0, tp_size=1, state={}
        )
        with (
            patch.object(
                tpu_delta_handlers,
                "get_parallel",
                return_value=SimpleNamespace(pp_size=1, moe_ep_size=1, moe_ep_rank=0),
            ),
            patch.object(
                tpu_delta_handlers,
                "get_exec",
                return_value=SimpleNamespace(moe=SimpleNamespace(ep_join_mode=None)),
            ),
            self.assertRaisesRegex(ValueError, regex),
        ):
            tpu_delta_handlers.init_receiver(context=ctx, payload=self._payload())


_E, _I, _H = 2, 256, 256
_MOE_PARAMS = ("w13_weight", "w2_weight")


def _moe_names() -> list[str]:
    return [
        f"model.layers.{i}.mlp.experts.{p}" for i in range(_LAYERS) for p in _MOE_PARAMS
    ]


def _moe_shapes() -> dict[str, list[int]]:
    shape = {"w13_weight": [_E, 2 * _I, _H], "w2_weight": [_E, _H, _I]}
    return {name: shape[name.rsplit(".", 1)[1]] for name in _moe_names()}


def _moe_weights(seed: int) -> dict[str, torch.Tensor]:
    gen = torch.Generator().manual_seed(seed)
    return {
        name: (torch.randn(*shape, generator=gen) * 0.02).to(torch.bfloat16)
        for name, shape in _moe_shapes().items()
    }


class _Fp4MoeModel(torch.nn.Module):
    """Online-FP8 MoE layers (core Fp8MoEMethod + the TPU reload hooks) named like Qwen3.5's experts."""

    def __init__(self) -> None:
        from sglang.srt.layers.quantization.fp8 import Fp8Config, Fp8MoEMethod

        super().__init__()
        self.model = torch.nn.Module()
        self.model.layers = torch.nn.ModuleList()
        for _ in range(_LAYERS):
            experts = torch.nn.Module()
            method = Fp8MoEMethod(Fp8Config(is_checkpoint_fp8_serialized=False))
            method._aiter_moe_quant_type = lambda: None
            experts.quant_method = method
            experts.num_local_experts = _E
            for name in _MOE_PARAMS:
                shape = _moe_shapes()[f"model.layers.0.mlp.experts.{name}"]
                experts.register_parameter(
                    name,
                    torch.nn.Parameter(
                        torch.zeros(shape, dtype=torch.bfloat16), requires_grad=False
                    ),
                )
            experts.register_parameter(
                "w13_weight_scale",
                torch.nn.Parameter(torch.ones(_E, 2), requires_grad=False),
            )
            experts.register_parameter(
                "w2_weight_scale",
                torch.nn.Parameter(torch.ones(_E), requires_grad=False),
            )
            layer = torch.nn.Module()
            layer.mlp = torch.nn.Module()
            layer.mlp.experts = experts
            self.model.layers.append(layer)

    def experts(self):
        return [layer.mlp.experts for layer in self.model.layers]

    def load_weights(self, named_tensors) -> None:
        params = dict(self.named_parameters())
        for name, tensor in named_tensors:
            param = params[name]
            # A quantized (unrestored) expert is uint8 and K-major: loading into it fails here.
            assert param.dtype == tensor.dtype, (name, param.dtype, tensor.dtype)
            assert param.shape == tensor.shape, (name, param.shape, tensor.shape)
            param.data.copy_(tensor)

    def post_process_all(self) -> None:
        for experts in self.experts():
            experts.quant_method.process_weights_after_loading(experts)


class TestTpuDeltaLayeredFp4Experts(CustomTestCase):
    """tpu-delta into online FP4 experts: BF16 on the wire, re-quantized one layer at a time."""

    def setUp(self) -> None:
        from contextlib import ExitStack

        from sglang.srt.layers.quantization import fp8 as fp8_mod
        from sglang.srt.layers.quantization.fp8 import Fp8MoEMethod
        from sglang.srt.plugins.hook_registry import HookRegistry
        from sglang_tpu.rl import fp8_reload

        saved_hooks = {k: list(v) for k, v in HookRegistry._hooks.items()}
        saved_patched = set(HookRegistry._patched)
        saved_attrs = [
            (attr, attr in Fp8MoEMethod.__dict__, Fp8MoEMethod.__dict__.get(attr))
            for attr in (
                "process_weights_after_loading",
                "restore_weights_before_loading",
            )
        ]

        def _restore_hooks() -> None:
            HookRegistry._hooks.clear()
            HookRegistry._hooks.update(saved_hooks)
            HookRegistry._patched.clear()
            HookRegistry._patched.update(saved_patched)
            for attr, owned, orig in saved_attrs:
                if owned:
                    setattr(Fp8MoEMethod, attr, orig)
                elif attr in Fp8MoEMethod.__dict__:
                    delattr(Fp8MoEMethod, attr)

        self.addCleanup(_restore_hooks)
        HookRegistry.reset()
        for target, hook, hook_type in fp8_reload.hook_specs():
            HookRegistry.register(target, hook, hook_type)
        HookRegistry.apply_hooks()

        backend = SimpleNamespace(
            is_auto=lambda: True,
            is_cutlass=lambda: False,
            is_pallas_tpu_fused_rs=lambda: False,
        )
        parallel = SimpleNamespace(pp_size=1, tp_rank=0)
        stack = ExitStack()
        self.addCleanup(stack.close)
        for p in (
            patch.dict(
                os.environ,
                {
                    tpu_delta_layered.LAYERED_RELOAD_ENV: "1",
                    "SGLANG_TPU_ONLINE_FP4_EXPERTS": "1",
                },
            ),
            patch.object(fp8_mod, "get_moe_runner_backend", return_value=backend),
            patch("sglang.srt.layers.moe.get_moe_runner_backend", return_value=backend),
            patch("sglang_tpu.rl.online_fp8_moe.get_parallel", return_value=parallel),
            patch(
                "sglang_tpu.rl.online_fp4_moe.current_platform",
                SimpleNamespace(get_available_memory=lambda: (1024**3, 0)),
            ),
            patch("torch.accelerator.synchronize"),
            patch(
                "sglang_tpu.fp8_moe._get_tpu_fp8_runtime", return_value="channelwise"
            ),
            patch(
                "sglang_tpu.fp8_moe_fused_rs.prepare_fp8_fused_rs", return_value=False
            ),
            patch(
                "sglang.srt.layers.moe.token_dispatcher.base.build_dispatcher_quant_config",
                return_value={},
            ),
        ):
            stack.enter_context(p)
        from sglang_tpu.rl import online_fp4_moe

        self.quantized_layers: list[int] = []
        prepare = online_fp4_moe.prepare_tpu_online_fp4_moe_weights

        def _recording_prepare(layer) -> None:
            self.quantized_layers.append(id(layer))
            prepare(layer)

        stack.enter_context(
            patch.object(
                online_fp4_moe, "prepare_tpu_online_fp4_moe_weights", _recording_prepare
            )
        )

    def _assert_fp4_of(self, model: _Fp4MoeModel, weights) -> None:
        from sglang_tpu.rl.online_fp4_moe import (
            FP4_BLOCK_SIZE,
            pack_fp4_kmajor,
            quantize_fp4_e2m1_kblock,
        )

        for i, experts in enumerate(model.experts()):
            for name in _MOE_PARAMS:
                bf16 = weights[f"model.layers.{i}.mlp.experts.{name}"]
                packed, scale = pack_fp4_kmajor(
                    *quantize_fp4_e2m1_kblock(bf16, block_size=FP4_BLOCK_SIZE)
                )
                self.assertEqual(getattr(experts, name).dtype, torch.uint8)
                self.assertTrue(
                    torch.equal(getattr(experts, name).data, packed), (i, name)
                )
                self.assertTrue(
                    torch.equal(getattr(experts, f"{name}_scale").data, scale),
                    (i, name),
                )

    def test_full_then_delta_equal_fp4_of_the_bf16_mirror_one_layer_at_a_time(
        self,
    ) -> None:
        model = _Fp4MoeModel()
        model.post_process_all()
        params = [
            getattr(experts, name)
            for experts in model.experts()
            for name in (*_MOE_PARAMS, "w13_weight_scale", "w2_weight_scale")
        ]
        engine = _Engine(self, model, shapes=_moe_shapes())

        v1 = _moe_weights(seed=1)
        _send(
            engine.receiver,
            stream_id=engine.stream_id,
            base_version=gap_byteplane.FULL_BASE_VERSION,
            target_version=1,
            shards=_full_shards(v1),
            shapes=_moe_shapes(),
        )
        self.quantized_layers.clear()
        engine.session(target_version=1)
        self._assert_fp4_of(model, v1)
        self.assertEqual(self.quantized_layers, [id(e) for e in model.experts()])

        # One changed BF16 element of layer 1's w2 re-quantizes layer 1 only.
        v2 = {name: t.clone() for name, t in v1.items()}
        name = "model.layers.1.mlp.experts.w2_weight"
        v2[name][1, 7, 100] = 0.5
        encoding, body = gap_byteplane.encode_gap_byteplane_zstd(
            _u8(v1[name]), _u8(v2[name]), dtype_name="bfloat16"
        )
        _send(
            engine.receiver,
            stream_id=engine.stream_id,
            base_version=1,
            target_version=2,
            shards={name: (encoding, body, gap_byteplane.adler32_u32(body))},
            shapes=_moe_shapes(),
        )
        self.quantized_layers.clear()
        engine.loaded.clear()
        engine.session(target_version=2)
        self.assertEqual(self.quantized_layers, [id(model.experts()[1])])
        # The whole layer is loaded from the mirror, not only the dirty tensor.
        self.assertEqual(
            sorted(n for chunk in engine.loaded for n in chunk),
            [f"model.layers.1.mlp.experts.{p}" for p in _MOE_PARAMS],
        )
        self._assert_fp4_of(model, v2)
        self.assertEqual(engine.receiver.committed_version, 2)
        for before, after in zip(
            params,
            (
                getattr(experts, name)
                for experts in model.experts()
                for name in (*_MOE_PARAMS, "w13_weight_scale", "w2_weight_scale")
            ),
        ):
            self.assertIs(after, before)


if __name__ == "__main__":
    unittest.main()
