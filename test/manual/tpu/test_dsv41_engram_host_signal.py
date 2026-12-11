"""Byte-level host ABI check for the two-channel FP8 Engram prototype."""

import ctypes
import subprocess
from pathlib import Path

import numpy as np
import pytest
import torch

from sglang_tpu.models.deepseek_v41.engram_host import pack_rows
from sglang_tpu.models.deepseek_v41.engram_host_signal import HostRowTable, load_handler


@pytest.fixture(scope="module")
def handler(tmp_path_factory):
    root = Path(__file__).resolve().parents[3]
    source = root / "sglang_tpu/models/deepseek_v41/engram_host_rows.cc"
    library = tmp_path_factory.mktemp("engram") / "rows.so"
    subprocess.run(
        [
            "c++",
            "-std=c++17",
            "-O3",
            "-shared",
            "-fPIC",
            str(source),
            "-o",
            str(library),
        ],
        check=True,
    )
    return load_handler(library)


@pytest.mark.parametrize("heads,dim", [(3, 32), (24, 256)])
def test_signal_handler_matches_staging(handler, heads, dim):
    rng = np.random.default_rng(123)
    weight = torch.from_numpy(rng.integers(0, 256, (17, dim), dtype=np.uint8))
    scale = torch.from_numpy(rng.integers(0, 256, (17, dim // 32), dtype=np.uint8))
    table = HostRowTable(weight, scale, heads)
    ids = rng.integers(-1, 18, (7, heads), dtype=np.int32)
    ids[0, :3] = [-1, 0, 17]
    expected = pack_rows(
        weight, scale, torch.from_numpy(ids), row_start=0, padded_tokens=7
    )
    out = torch.full_like(expected, -1)
    call = handler
    args = (
        table.metadata.ctypes.data,
        ctypes.c_void_p(ids.ctypes.data),
        ids.size,
        ctypes.c_void_p(out.data_ptr()),
    )
    assert call(*args, out.nbytes - 1) < 0
    assert (out == -1).all()
    assert call(*args, out.nbytes) == out.nbytes
    assert torch.equal(out, expected)


def test_single_graph_dual_host_rows():
    pytest.importorskip("torch_tpu")
    from types import SimpleNamespace

    from sglang_tpu.compilation.direct_compile import direct_compile
    from sglang_tpu.models.deepseek_v41.engram_host_signal import (
        VerifyRowChannels,
        post_before_forward,
    )

    gen = torch.Generator().manual_seed(42)
    heads, dim = 24, 256
    tables = [
        (
            torch.randint(256, (1024, dim), generator=gen, dtype=torch.uint8),
            torch.randint(256, (1024, dim // 32), generator=gen, dtype=torch.uint8),
        )
        for _ in range(2)
    ]
    channels = VerifyRowChannels(tables, heads=heads, max_tokens=384, device="tpu")
    words_per_token = channels.tables[0].words_per_token

    def consume(input_ids, positions, batch):
        staged = batch.tpu_engram_staged
        receipts = batch.tpu_engram_receipts
        hidden = (input_ids + positions).to(torch.bfloat16)
        words = hidden.shape[0] * words_per_token
        transfers = []
        for receipt, (_, _, _, response, rows) in zip(receipts, staged):
            status, hidden = torch.ops.sglang_tpu_engram.poll(receipt, response, hidden)
            status, sem, dst, hidden = torch.ops.sglang_tpu_engram.start_rows(
                status, rows, hidden, words
            )
            transfers.append((status, rows, sem, dst))
        outputs = []
        for transfer in transfers:
            packed, hidden = torch.ops.sglang_tpu_engram.finish_rows(
                *transfer, hidden, words
            )
            outputs.append(packed)
        return tuple(outputs), hidden

    def forward(staged, token_ids):
        batch = SimpleNamespace(
            tpu_engram_local_ids=token_ids, tpu_engram_staged=staged
        )
        return post_before_forward(consume, token_ids, token_ids, batch)

    compiled = direct_compile(
        forward,
        specialization_key=lambda staged, hidden: hidden.shape[0],
        name="dual_host_fp8_canary",
    )
    try:
        # c256 serves six verify rows per request, with up to 64 requests
        # on a logical rank. Alternate hot and partial buckets on the same pages.
        for tokens in (192, 240, 384, 48, 240, 192, 384):
            ids = [
                torch.randint(
                    -4, 1027, (tokens, heads), dtype=torch.int32, generator=gen
                )
                for _ in tables
            ]
            staged = channels.stage({i: t.to("tpu") for i, t in enumerate(ids)})
            outputs, hidden = compiled(
                staged, torch.ones(tokens, device="tpu", dtype=torch.int64)
            )
            assert torch.all(hidden.cpu() == 2)
            for indices, (weight, scales), result in zip(ids, tables, outputs):
                expected = pack_rows(
                    weight, scales, indices, row_start=0, padded_tokens=tokens
                )
                assert torch.equal(result.cpu(), expected)
    finally:
        channels.close()


def test_verify_transfer_windows(monkeypatch):
    from types import SimpleNamespace as NS

    from sglang_tpu.models.deepseek_v41 import engram_host_signal as signal

    layers = [NS(engram=None, self_attn=NS()) for _ in range(15)]
    for layer_id, index in ((1, 0), (14, 1)):
        layers[layer_id].engram = NS(layer_hash_index=index, embed=NS(dim=32))
    model = NS(start_layer=0, end_layer=len(layers), layers=layers)
    signal.set_transfer_windows(
        model, {0: layers[1].engram.embed, 1: layers[14].engram.embed}, heads=2
    )
    entries = tuple(
        (torch.full((4,), i), *(torch.tensor(i) for _ in range(4))) for i in range(2)
    )
    batch = NS(tpu_engram_local_ids=torch.tensor(0), tpu_engram_staged=entries)
    sequence = []

    def post(hashes, ids, request, x):
        assert x.dtype == torch.int32
        sequence.append(("post", int(hashes[0])))
        return torch.ones(1, dtype=torch.int32) * (int(request) + 1), x

    def poll(receipt, response, x):
        sequence.append(("poll", int(receipt) - 1))
        return receipt, x

    def start(receipt, rows, x, words):
        sequence.append(("start", int(receipt) - 1))
        assert words == 34
        return receipt - 1, receipt, receipt, x

    def finish(status, rows, sem, dst, x, words):
        sequence.append(("finish", int(status)))
        return torch.tensor([int(status)]), x

    for name, op in (
        ("post", post),
        ("poll", poll),
        ("start_rows", start),
        ("finish_rows", finish),
    ):
        monkeypatch.setattr(torch.ops.sglang_tpu_engram, name, op, raising=False)

    def embed(engram, x, hash_ids, batch):
        assert int(batch.tpu_engram_received[0]) == engram.layer_hash_index
        return x

    def run(x, positions, batch):
        assert x.dtype == torch.int64
        ids = torch.zeros((2, 2), dtype=torch.int32)

        def ffn(layer, x, batch):
            sequence.append(("ffn", layer.layer_id))
            return x

        def project(attn, out, *, forward_batch):
            if attn is model.layers[0].self_attn:
                sequence.append(("project", 0))
            return out

        for i, layer in enumerate(model.layers):
            layer.layer_id = i
            if layer.engram:
                x = signal.wait_at_layer(embed, layer.engram, x, ids, batch)
            x = signal.poll_before_output_projection(
                project, layer.self_attn, x, forward_batch=batch
            )
            x = signal.start_before_ffn(ffn, layer, x, batch)
        return x

    signal.post_before_forward(
        run, torch.zeros(2, dtype=torch.int64), torch.arange(2), batch
    )
    assert sequence[:10] == [
        ("post", 0),
        ("post", 1),
        ("poll", 0),
        ("project", 0),
        ("start", 0),
        ("ffn", 0),
        ("finish", 0),
        ("ffn", 1),
        ("poll", 1),
        ("start", 1),
    ]
    assert sequence[-3:] == [("ffn", 13), ("finish", 1), ("ffn", 14)]
    assert batch.tpu_engram_receipts is None and batch.tpu_engram_transfers is None
