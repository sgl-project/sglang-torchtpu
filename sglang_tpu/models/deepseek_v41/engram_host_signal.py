# SPDX-License-Identifier: Apache-2.0
"""Rank-local verify channels backed by pinned host pages and shared FP8 tables.

The worker writes the same per-token payload as engram_host.pack_rows, directly
into the channel staging buffer. Only the weight and scale bytes of requested
rows cross to HBM. The two channels share one worker, with the early layer
served first.
"""

from __future__ import annotations

import ctypes
import hashlib
import os
import subprocess
import weakref
from functools import cache
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch


def load_handler(path):
    """Load engram_host_rows.cc, built with c++ -std=c++17 -O3 -shared -fPIC."""
    library = ctypes.CDLL(str(path))
    callback = library.sglang_engram_gather
    callback.argtypes = [
        ctypes.c_ssize_t,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_void_p,
        ctypes.c_int64,
    ]
    callback.restype = ctypes.c_int64
    return callback


class HostRowTable:
    """Own tensors and callback metadata for the lifetime of the native worker."""

    def __init__(self, weight, scale, heads):
        if not all(
            t.device.type == "cpu"
            and t.ndim == 2
            and t.is_contiguous()
            and t.element_size() == 1
            for t in (weight, scale)
        ):
            raise ValueError(
                "Engram weight and scale must be contiguous byte tables on CPU"
            )
        rows, dim = weight.shape
        if (
            not rows
            or heads <= 0
            or not dim
            or dim % 32
            or scale.shape != (rows, dim // 32)
        ):
            raise ValueError(
                "Expected a nonempty FP8 table with one scale per 32 values"
            )
        self.weight, self.scale = weight, scale
        self.metadata = np.array(
            [weight.data_ptr(), scale.data_ptr(), rows, heads, dim, scale.shape[1]],
            dtype=np.int64,
        )
        self.words_per_token = heads * dim // 4 + (heads * scale.shape[1] + 3) // 4


class _Endpoint(ctypes.Structure):
    _fields_ = [
        ("table", ctypes.c_ssize_t),
        ("ids", ctypes.c_void_p),
        ("request", ctypes.c_void_p),
        ("response", ctypes.c_void_p),
        ("result", ctypes.c_void_p),
        ("max_ids", ctypes.c_int64),
        ("result_bytes", ctypes.c_int64),
    ]


@cache
def native_library():
    sources = [
        Path(__file__).with_name(n)
        for n in ("engram_pinned_view.cc", "engram_host_rows.cc")
    ]
    digest = hashlib.sha256(b"".join(p.read_bytes() for p in sources)).hexdigest()[:16]
    root = Path.home() / ".cache/sglang_tpu/engram"
    root.mkdir(exist_ok=True, parents=True)
    target = root / f"worker_{digest}.so"
    if not target.exists():
        tmp = target.with_suffix(f".{os.getpid()}.tmp")
        try:
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-O3",
                    "-shared",
                    "-fPIC",
                    "-pthread",
                    *map(str, sources),
                    "-ldl",
                    "-o",
                    str(tmp),
                ],
                check=True,
            )
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    lib = ctypes.CDLL(str(target))
    lib.ExtractPinnedHostPtr.argtypes = [
        ctypes.c_void_p,
        ctypes.c_char_p,
        ctypes.c_char_p,
        ctypes.POINTER(ctypes.c_void_p),
    ]
    lib.ReleasePinnedHostRef.argtypes = [ctypes.c_void_p]
    lib.ReleasePinnedHostRef.restype = None
    lib.ExtractPinnedHostPtr.restype = ctypes.c_size_t
    lib.sglang_engram_populate.argtypes = [ctypes.c_void_p, ctypes.c_size_t]
    lib.sglang_engram_populate.restype = ctypes.c_int
    lib.sglang_engram_start.argtypes = [ctypes.POINTER(_Endpoint)]
    lib.sglang_engram_start.restype = ctypes.c_void_p
    lib.sglang_engram_stop.argtypes = [ctypes.c_void_p]
    lib.sglang_engram_stop.restype = None
    lib.sglang_engram_failed.argtypes = [ctypes.c_void_p]
    lib.sglang_engram_failed.restype = ctypes.c_bool
    return lib


@cache
def _offload_schemas():
    # Torch 2.11 ships the TorchTPU Backend kernels without the ao schemas.
    if hasattr(torch.ops.ao, "offload"):
        return None
    lib = torch.library.Library("ao", "FRAGMENT")
    lib.define("offload(Tensor tensor) -> Tensor")
    lib.define(
        "reload(Tensor tensor, Device device, int[]? size=None, int[]? stride=None) -> Tensor"
    )
    return lib


def _host_pointer(page):
    from tpu_sync.api.torch import raw_transfer
    from torch_tpu._internal.compile import tpu_torch_compile

    if not tpu_torch_compile.is_pinned_host(page):
        raise ValueError("Expected a materialized pinned_host channel page")
    try:
        view_type = getattr(raw_transfer, "PinnedHostView", None)
    except ImportError:
        view_type = None
    if view_type is not None:
        view = view_type(page)
        return view.data_ptr, view
    # Compatibility path from the reference branch, gated to the ABI tested
    # with this recipe. Prefer PinnedHostView when the wheel supplies it.
    import torch_tpu

    if (
        version("torch-tpu") != "0.2.1.dev20261028201649"
        or torch.__version__.split("+")[0] != "2.11.0"
    ):
        raise RuntimeError(
            "Engram needs PinnedHostView or the verified v12 TorchTPU ABI"
        )
    base = Path(torch_tpu.__file__).parent / "csrc/common"
    ref = ctypes.c_void_p()
    lib = native_library()
    ptr = lib.ExtractPinnedHostPtr(
        id(page),
        os.fsencode(base / "glue_2_11_0/libpywrap_2_11_0_common.so"),
        os.fsencode(base / "libxla_base.so"),
        ctypes.byref(ref),
    )
    if ref.value:
        weakref.finalize(page, lib.ReleasePinnedHostRef, ref)
    if not ptr or ptr % 4096:
        raise RuntimeError("Invalid pinned_host page address")
    return ptr, page


class VerifyRowChannels:
    def __init__(self, tables, *, heads, max_tokens, device):
        from torch_tpu._internal import sync
        from . import engram_channel_ops
        from .kernels.engram_channel import align_page_words

        _offload_schemas()
        engram_channel_ops.initialize()
        self.tables = [HostRowTable(w, s, heads) for w, s in tables]
        if len(self.tables) != 2 or max_tokens <= 0:
            raise ValueError("Expected two FP8 tables and a positive verify capacity")
        self.lib = native_library()
        for table in self.tables:
            for tensor in (table.weight, table.scale):
                err = self.lib.sglang_engram_populate(tensor.data_ptr(), tensor.nbytes)
                if err:
                    raise OSError(err, "Could not populate the shared Engram mapping")
        self.pages = []
        self.owners = []
        endpoints = (_Endpoint * 2)()
        for index, table in enumerate(self.tables):
            sizes = (
                align_page_words(max_tokens * heads + 1),
                1024,
                1024,
                align_page_words(max_tokens * table.words_per_token),
            )
            pages = tuple(
                torch.ops.ao.offload(torch.zeros(n, dtype=torch.int32, device=device))
                for n in sizes
            )
            sync.synchronize(list(pages), wait=True)
            pointers = []
            for page in pages:
                ptr, view = _host_pointer(page)
                self.owners.append(view)
                pointers.append(ptr)
            self.pages.append(pages)
            endpoints[index] = _Endpoint(
                table.metadata.ctypes.data, *pointers, max_tokens * heads, sizes[-1] * 4
            )
        self.worker = self.lib.sglang_engram_start(endpoints)
        if not self.worker:
            raise RuntimeError("Failed to start Engram host row readers")
        self.close = weakref.finalize(self, self.lib.sglang_engram_stop, self.worker)

    def stage(self, entries):
        if self.lib.sglang_engram_failed(self.worker):
            raise RuntimeError("Engram channel rejected a device request")
        return tuple((entries[i], *pages) for i, pages in enumerate(self.pages))


def _entries(batch):
    from .engram_host import is_channel_stage, staged_inputs

    _, staged = staged_inputs(batch)
    return staged if is_channel_stage(staged) else None


def post_before_forward(original, input_ids, positions, forward_batch, *args, **kwargs):
    entries = _entries(forward_batch)
    if entries is None:
        return original(input_ids, positions, forward_batch, *args, **kwargs)
    receipts = []
    # JAX custom calls use 32-bit integers in this runtime. Keep the model
    # token IDs in their original dtype and pass a separate ordering operand.
    dependency = input_ids.to(torch.int32)
    for hashes, ids, request, _, _ in entries:
        receipt, dependency = torch.ops.sglang_tpu_engram.post(
            hashes, ids, request, dependency
        )
        receipts.append(receipt)
    # Positive generations start at one. Make token embedding and RoPE
    # consumers depend on the early request, including after XLA scheduling.
    posted = (receipts[0][0] > 0) & (receipts[1][0] > 0)
    input_ids = torch.where(posted, input_ids, 0)
    positions = torch.where(posted, positions, 0)
    forward_batch.tpu_engram_receipts = tuple(receipts)
    forward_batch.tpu_engram_readiness = {}
    forward_batch.tpu_engram_transfers = {}
    try:
        return original(input_ids, positions, forward_batch, *args, **kwargs)
    finally:
        forward_batch.tpu_engram_receipts = None
        forward_batch.tpu_engram_readiness = None
        forward_batch.tpu_engram_transfers = None


def set_transfer_windows(model, embeddings, heads):
    from .engram_host import packed_row_words

    # Poll after attention and start the bulk DMA before the same layer's FFN.
    # The later table gets two extra layers for the host gather.
    for target_id in range(model.start_layer, model.end_layer):
        target = model.layers[target_id].engram
        if target is None:
            continue
        layer_index = target.layer_hash_index
        start = min(target_id - 1, model.start_layer + 2)
        if start < model.start_layer:
            continue
        layer = model.layers[start]
        windows = getattr(layer, "tpu_engram_dma_windows", ())
        words = packed_row_words(heads, embeddings[layer_index].dim, 1)
        layer.tpu_engram_dma_windows = (*windows, (layer_index, words))
        layer.self_attn.tpu_engram_poll = layer_index


def _poll(batch, index, hidden):
    _, _, _, response, _ = _entries(batch)[index]
    status, hidden = torch.ops.sglang_tpu_engram.poll(
        batch.tpu_engram_receipts[index], response, hidden
    )
    batch.tpu_engram_readiness[index] = status
    return hidden


def _start_transfer(batch, index, hidden, words):
    if index not in batch.tpu_engram_readiness:
        hidden = _poll(batch, index, hidden)
    rows = _entries(batch)[index][-1]
    status, sem, dst, hidden = torch.ops.sglang_tpu_engram.start_rows(
        batch.tpu_engram_readiness.pop(index), rows, hidden, words
    )
    batch.tpu_engram_transfers[index] = (status, sem, dst)
    return hidden


def poll_before_output_projection(original, attn, output, *, forward_batch, **kwargs):
    index = getattr(attn, "tpu_engram_poll", None)
    if (
        index is not None
        and getattr(forward_batch, "tpu_engram_transfers", None) is not None
        and isinstance(output, torch.Tensor)
    ):
        output = _poll(forward_batch, index, output)
    return original(attn, output, forward_batch=forward_batch, **kwargs)


def start_before_ffn(original, layer, hidden_states, forward_batch, **kwargs):
    if getattr(forward_batch, "tpu_engram_transfers", None) is not None:
        for index, stride in getattr(layer, "tpu_engram_dma_windows", ()):
            hidden_states = _start_transfer(
                forward_batch, index, hidden_states, hidden_states.shape[0] * stride
            )
    return original(layer, hidden_states, forward_batch, **kwargs)


def wait_at_layer(original, engram, x, hash_ids, forward_batch=None, **kwargs):
    receipts = getattr(forward_batch, "tpu_engram_receipts", None)
    if receipts is None:
        return original(engram, x, hash_ids, forward_batch, **kwargs)
    from .engram_host import packed_row_words

    index = engram.layer_hash_index
    _, _, _, _, rows = _entries(forward_batch)[index]
    words = packed_row_words(
        hash_ids.shape[1], engram.embed.dim, hash_ids.shape[0], mxfp4=False
    )
    if index not in forward_batch.tpu_engram_transfers:
        x = _start_transfer(forward_batch, index, x, words)
    status, sem, dst = forward_batch.tpu_engram_transfers.pop(index)
    packed, x = torch.ops.sglang_tpu_engram.finish_rows(
        status, rows, sem, dst, x, words
    )
    forward_batch.tpu_engram_received = packed
    try:
        return original(engram, x, hash_ids, forward_batch, **kwargs)
    finally:
        forward_batch.tpu_engram_received = None


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.envs import envs

    if not envs.SGLANG_TPU_DSV41_ENGRAM_HOST_SIGNAL.get():
        return []
    return [
        (
            "sglang.srt.models.deepseek_v4.MQALayer._project_wo_a",
            poll_before_output_projection,
            HookType.AROUND,
        ),
        (
            "sglang.srt.models.deepseek_v4_platform_stage.NonCudaDecoderMixin._run_moe_ffn_dp_sync",
            start_before_ffn,
            HookType.AROUND,
        ),
        ("sglang.srt.layers.engram.Engram.forward", wait_at_layer, HookType.AROUND),
    ]
