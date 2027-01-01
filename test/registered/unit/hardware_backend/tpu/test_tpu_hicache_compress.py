# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for lossless TPU HiCache host KV compression."""

from __future__ import annotations

import os
import sys
import threading
import time
from collections.abc import Sequence
from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.compressed_raiden_transfer import (
    CompressedRaidenKVTransfer,
    _collect_futures,
    compressed_staging_pages,
)
from sglang_tpu.hicache_compress_codec import (
    PAGE_MODE_HUFF5_M3,
    PAGE_MODE_RAW,
    CodecTableSet,
    FP8LosslessCodec,
)
from sglang_tpu.kv_pool_host import (
    TpuDMAHostKVPool,
    TpuDMAMambaPoolHost,
    TpuDMAUnifiedHostKVPool,
    _compressed_pool_physical_budget,
)
from sglang_tpu.tpu_dma_hicache import (
    TPU_HICACHE_IO_BACKEND,
    create_tpu_dma_kv_transfer,
)

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


# ---------------------------------------------------------------------------
# Helpers: synthetic FP8 E4M3 / BF16 / adversarial page generators
# ---------------------------------------------------------------------------


def _float_to_fp8_e4m3_bytes(vals: np.ndarray) -> np.ndarray:
    """Convert float32 values into realistic FP8 E4M3 byte encodings."""
    t = torch.from_numpy(vals.astype(np.float32)).to(torch.float8_e4m3fn)
    return t.view(torch.uint8).numpy().copy()


def _make_page_layers(
    kind: str,
    layer_sizes: Sequence[int],
    seed: int,
    *,
    group_bytes: int = 8192,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed)
    layers: list[np.ndarray] = []
    for l_idx, sz in enumerate(layer_sizes):
        if sz == 0:
            layers.append(np.empty(0, dtype=np.uint8))
            continue
        if kind == "gaussian_fp8":
            vals = rng.normal(0.0, 0.35, size=sz).astype(np.float32)
            layers.append(_float_to_fp8_e4m3_bytes(vals))
        elif kind == "skewed_channel_fp8":
            # Different channel groups (e.g. K vs V, outlier vs quiet heads)
            # have distinct scales -> per-group Huffman tables win substantially.
            out = np.empty(sz, dtype=np.uint8)
            off = 0
            g_idx = 0
            while off < sz:
                end = min(sz, off + group_bytes)
                scale = 0.02 if ((l_idx + g_idx) % 2 == 0) else 2.5
                vals = rng.normal(0.0, scale, size=end - off).astype(np.float32)
                out[off:end] = _float_to_fp8_e4m3_bytes(vals)
                off = end
                g_idx += 1
            layers.append(out)
        elif kind == "uniform_random":
            layers.append(rng.integers(0, 256, size=sz, dtype=np.uint8))
        elif kind == "all_zeros":
            layers.append(np.zeros(sz, dtype=np.uint8))
        elif kind == "nans_and_extremes":
            # Mix FP8 E4M3 NaNs (0x7F, 0xFF), +/-0 (0x00, 0x80), and normal FP8.
            vals = _float_to_fp8_e4m3_bytes(rng.normal(0.0, 0.5, size=sz))
            vals[::7] = 0x7F
            vals[1::11] = 0xFF
            vals[2::13] = 0x00
            vals[3::17] = 0x80
            layers.append(vals)
        elif kind == "bf16":
            n_bf16 = (sz + 1) // 2
            t = torch.from_numpy(
                rng.normal(0.0, 0.5, size=n_bf16).astype(np.float32)
            ).to(torch.bfloat16)
            raw = t.view(torch.uint8).numpy().reshape(-1)[:sz].copy()
            layers.append(raw)
        else:
            raise ValueError(f"Unknown kind: {kind}")
    return layers


# ---------------------------------------------------------------------------
# Fake asynchronous Raiden staging backend (supports zero-copy & bytes modes)
# ---------------------------------------------------------------------------


class _AsyncFakeEvent:
    """Poll-only simulated DMA event that executes a copy after a short delay."""

    def __init__(self, work_fn, delay_s: float = 0.0) -> None:
        self._done = threading.Event()
        self._error: BaseException | None = None

        def _run() -> None:
            try:
                if delay_s > 0.0:
                    time.sleep(delay_s)
                work_fn()
            except BaseException as exc:  # noqa: BLE001
                self._error = exc
            finally:
                self._done.set()

        if delay_s > 0.0:
            t = threading.Thread(target=_run, daemon=True)
            t.start()
        else:
            _run()

    def query(self) -> bool:
        if not self._done.is_set():
            return False
        if self._error is not None:
            raise self._error
        return True

    def synchronize(self) -> None:
        while not self.query():
            time.sleep(0.0005)


class _FakeRaidenStagingBackend:
    """In-memory staging ring mimicking ``tpu_sync.KVCacheManager``."""

    def __init__(
        self,
        num_device_pages: int,
        layer_block_bytes: Sequence[int],
        staging_pages: int,
        *,
        expose_ptrs: bool = True,
        dma_delay_s: float = 0.0,
    ) -> None:
        self.layer_block_bytes = tuple(int(x) for x in layer_block_bytes)
        self.layer_num = len(self.layer_block_bytes)
        self.staging_pages = int(staging_pages)
        self._expose_ptrs = expose_ptrs
        self._dma_delay_s = dma_delay_s

        # Device HBM mock: [layer][page, block_bytes]
        self.device_bufs = [
            np.zeros((num_device_pages, sz), dtype=np.uint8)
            for sz in self.layer_block_bytes
        ]
        # DMA-pinned staging ring mock: [layer][staging_slot, block_bytes]
        self.staging_bufs = [
            np.zeros((self.staging_pages, sz), dtype=np.uint8)
            for sz in self.layer_block_bytes
        ]
        self.closed = False

    def write_device_page(self, device_page: int, layers: Sequence[np.ndarray]) -> None:
        for l_idx, arr in enumerate(layers):
            self.device_bufs[l_idx][device_page] = arr

    def read_device_page(self, device_page: int) -> list[np.ndarray]:
        return [
            self.device_bufs[l_idx][device_page].copy()
            for l_idx in range(self.layer_num)
        ]

    def d2h(self, device_pages: list[int], staging_slots: list[int]):
        dev_ids = list(device_pages)
        slot_ids = list(staging_slots)

        def _copy() -> None:
            for d, s in zip(dev_ids, slot_ids, strict=True):
                for l_idx in range(self.layer_num):
                    self.staging_bufs[l_idx][s] = self.device_bufs[l_idx][d]

        return _AsyncFakeEvent(_copy, delay_s=self._dma_delay_s)

    def h2d(self, staging_slots: list[int], device_pages: list[int]):
        slot_ids = list(staging_slots)
        dev_ids = list(device_pages)

        def _copy() -> None:
            for s, d in zip(slot_ids, dev_ids, strict=True):
                for l_idx in range(self.layer_num):
                    self.device_bufs[l_idx][d] = self.staging_bufs[l_idx][s]

        return _AsyncFakeEvent(_copy, delay_s=self._dma_delay_s)

    def slot_layer_ptrs(self, staging_slot: int) -> tuple[int, ...] | None:
        if not self._expose_ptrs:
            return None
        return tuple(
            int(self.staging_bufs[l_idx][staging_slot].ctypes.data)
            for l_idx in range(self.layer_num)
        )

    def read_slot_bytes(self, staging_slot: int) -> list[bytes]:
        return [
            self.staging_bufs[l_idx][staging_slot].tobytes()
            for l_idx in range(self.layer_num)
        ]

    def write_slot_bytes(self, staging_slot: int, layers: Sequence[bytes]) -> None:
        for l_idx, payload in enumerate(layers):
            self.staging_bufs[l_idx][staging_slot] = np.frombuffer(
                payload, dtype=np.uint8
            )

    def close(self) -> None:
        self.closed = True


# ---------------------------------------------------------------------------
# 1. Codec bit-exactness, calibration, fallback, and C <-> NumPy parity
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("force_numpy", [False, True], ids=["native_c", "numpy"])
@pytest.mark.parametrize(
    "kind",
    [
        "gaussian_fp8",
        "skewed_channel_fp8",
        "uniform_random",
        "all_zeros",
        "nans_and_extremes",
        "bf16",
    ],
)
def test_codec_bit_exact_roundtrip_distributions(force_numpy: bool, kind: str):
    layer_sizes = [16384, 16384, 8192, 8192]
    codec = FP8LosslessCodec(
        layer_sizes,
        group_bytes=8192,
        calibration_pages=4,
        refresh_pages=None,
        force_numpy=force_numpy,
    )
    # Calibrate on 4 pages, then verify compressed/fallback round-trip on 4 more.
    ratios: list[float] = []
    for p in range(8):
        layers = _make_page_layers(kind, layer_sizes, seed=1000 + p)
        comp_bytes, is_raw = codec.compress_page_bytes(layers)
        decoded = codec.decompress_page_bytes(comp_bytes)
        for orig, dec in zip(layers, decoded, strict=True):
            assert np.array_equal(orig, dec), f"Mismatch on {kind} page {p}"
        if p >= 4:
            raw_total = sum(layer_sizes)
            ratios.append(raw_total / len(comp_bytes))
            if kind == "uniform_random":
                assert is_raw
                assert comp_bytes[0] == PAGE_MODE_RAW
            elif kind in ("gaussian_fp8", "skewed_channel_fp8", "all_zeros"):
                assert not is_raw
                assert comp_bytes[0] == PAGE_MODE_HUFF5_M3

    if kind == "gaussian_fp8":
        assert min(ratios) > 1.15
    elif kind == "skewed_channel_fp8":
        assert min(ratios) > 1.25
    elif kind == "all_zeros":
        assert min(ratios) > 1.9


@pytest.mark.parametrize("force_numpy", [False, True], ids=["native_c", "numpy"])
@pytest.mark.parametrize(
    "layer_sizes",
    [
        [17, 63, 64, 97],
        [0, 32, 33, 8193, 16385],
        [65536],
    ],
)
def test_codec_edge_layer_sizes(force_numpy: bool, layer_sizes: list[int]):
    codec = FP8LosslessCodec(
        layer_sizes,
        group_bytes=8192,
        calibration_pages=2,
        refresh_pages=None,
        force_numpy=force_numpy,
    )
    for p in range(5):
        layers = _make_page_layers("gaussian_fp8", layer_sizes, seed=500 + p)
        comp_bytes, _ = codec.compress_page_bytes(layers)
        decoded = codec.decompress_page_bytes(comp_bytes)
        for orig, dec in zip(layers, decoded, strict=True):
            assert np.array_equal(orig, dec)


def test_codec_calibration_epoch_transitions_keep_old_pages_decodable():
    layer_sizes = [16384, 16384]
    codec = FP8LosslessCodec(
        layer_sizes,
        group_bytes=8192,
        calibration_pages=3,
        refresh_pages=6,
    )
    stored: list[tuple[int, bytes, list[np.ndarray]]] = []
    # Pages 0..2: epoch 0 (RAW warmup); 3..8: epoch 1; 9..11: epoch 2 (refreshed).
    for p in range(12):
        kind = "gaussian_fp8" if p < 3 else "skewed_channel_fp8"
        layers = _make_page_layers(kind, layer_sizes, seed=2000 + p)
        comp_bytes, _ = codec.compress_page_bytes(layers)
        epoch_in_hdr = 0 if comp_bytes[0] == PAGE_MODE_RAW else comp_bytes[1]
        stored.append((epoch_in_hdr, comp_bytes, layers))

    assert codec.active_epoch == 2
    epochs_seen = [e for e, _, _ in stored]
    assert 0 in epochs_seen and 1 in epochs_seen and 2 in epochs_seen

    # Every page from every historical epoch must still decode bit-exactly.
    for epoch_in_hdr, comp_bytes, orig_layers in stored:
        decoded = codec.decompress_page_bytes(comp_bytes)
        for orig, dec in zip(orig_layers, decoded, strict=True):
            assert np.array_equal(orig, dec), f"Failed decoding epoch {epoch_in_hdr}"


def test_codec_native_c_and_numpy_wire_cross_compatibility():
    layer_sizes = [16384, 8225, 63, 128]
    c_codec = FP8LosslessCodec(
        layer_sizes,
        group_bytes=8192,
        calibration_pages=2,
        refresh_pages=None,
        force_numpy=False,
    )
    np_codec = FP8LosslessCodec(
        layer_sizes,
        group_bytes=8192,
        calibration_pages=2,
        refresh_pages=None,
        force_numpy=True,
    )
    if not c_codec.using_native:
        pytest.skip("Native C compiler not available in test environment")

    # Feed identical calibration pages so both build identical epoch-1 tables.
    for p in range(2):
        cal_layers = _make_page_layers("skewed_channel_fp8", layer_sizes, seed=300 + p)
        c_codec.compress_page_bytes(cal_layers)
        np_codec.compress_page_bytes(cal_layers)

    assert c_codec.active_epoch == 1 and np_codec.active_epoch == 1

    # Encode with C -> decode with NumPy, and encode with NumPy -> decode with C.
    for p in range(4):
        kind = "skewed_channel_fp8" if p < 3 else "uniform_random"
        layers = _make_page_layers(kind, layer_sizes, seed=400 + p)
        c_wire, c_raw = c_codec.compress_page_bytes(layers)
        np_wire, np_raw = np_codec.compress_page_bytes(layers)
        assert c_raw == np_raw
        assert c_wire == np_wire

        dec_from_c = np_codec.decompress_page_bytes(c_wire)
        dec_from_np = c_codec.decompress_page_bytes(np_wire)
        for orig, d1, d2 in zip(layers, dec_from_c, dec_from_np, strict=True):
            assert np.array_equal(orig, d1)
            assert np.array_equal(orig, d2)


def test_arena_scatter_gather_c_numpy_parity():
    codec_c = FP8LosslessCodec([8192], force_numpy=False)
    codec_np = FP8LosslessCodec([8192], force_numpy=True)
    chunk_bytes = 1024
    rng = np.random.default_rng(77)
    nbytes = 5379  # non-multiple of chunk_bytes
    src = rng.integers(0, 256, size=nbytes, dtype=np.uint8)
    chunk_ids = np.array([7, 2, 11, 0, 5, 9], dtype=np.uint32)

    arena_c = np.zeros(16 * chunk_bytes, dtype=np.uint8)
    arena_np = np.zeros(16 * chunk_bytes, dtype=np.uint8)
    codec_c.arena_scatter(arena_c, chunk_bytes, chunk_ids, src, nbytes)
    codec_np.arena_scatter(arena_np, chunk_bytes, chunk_ids, src, nbytes)
    assert np.array_equal(arena_c, arena_np)

    out_c = np.zeros(nbytes, dtype=np.uint8)
    out_np = np.zeros(nbytes, dtype=np.uint8)
    codec_c.arena_gather(arena_c, chunk_bytes, chunk_ids, out_c, nbytes)
    codec_np.arena_gather(arena_np, chunk_bytes, chunk_ids, out_np, nbytes)
    assert np.array_equal(out_c, src)
    assert np.array_equal(out_np, src)


# ---------------------------------------------------------------------------
# 2. CompressedRaidenKVTransfer concurrency, races, waves, spill & lifecycle
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "expose_ptrs", [True, False], ids=["zero_copy_ptr", "bytes_fallback"]
)
def test_transfer_multiwave_roundtrip_and_immediate_load_race(expose_ptrs: bool):
    layer_sizes = [16384, 16384, 16384, 16384]  # 64 KiB/page
    num_host_pages = 32
    staging_pages = 8
    backend = _FakeRaidenStagingBackend(
        num_device_pages=64,
        layer_block_bytes=layer_sizes,
        staging_pages=staging_pages,
        expose_ptrs=expose_ptrs,
        dma_delay_s=0.002,
    )
    transfer = CompressedRaidenKVTransfer(
        device_pool=None,
        num_host_pages=num_host_pages,
        physical_budget_bytes=num_host_pages * sum(layer_sizes),
        pool_label="test",
        staging_pages=staging_pages,
        num_threads=4,
        calibration_pages=4,
        refresh_pages=16,
        staging_backend=backend,
    )
    try:
        # Populate 24 source device pages (3x staging_pages -> forces multi-wave).
        expected: dict[int, list[np.ndarray]] = {}
        for h in range(24):
            kind = "uniform_random" if h % 7 == 0 else "skewed_channel_fp8"
            layers = _make_page_layers(kind, layer_sizes, seed=9000 + h)
            backend.write_device_page(h, layers)
            expected[h] = layers

        # Wave 1 (fast path, 6 pages) + IMMEDIATE load without waiting for compression!
        b_ev1 = transfer.backup([0, 1, 2, 3, 4, 5], [0, 1, 2, 3, 4, 5])
        l_ev1 = transfer.load([0, 1, 2, 3, 4, 5], [32, 33, 34, 35, 36, 37])
        b_ev1.synchronize()
        l_ev1.synchronize()
        for i in range(6):
            got = backend.read_device_page(32 + i)
            for orig, dec in zip(expected[i], got, strict=True):
                assert np.array_equal(orig, dec)

        # Wave 2 (multi-wave: 18 pages > staging_pages=8) + immediate multi-wave load!
        src_pages = list(range(6, 24))
        dst_pages = list(range(38, 56))
        b_ev2 = transfer.backup(src_pages, src_pages)
        l_ev2 = transfer.load(src_pages, dst_pages)
        b_ev2.synchronize()
        l_ev2.synchronize()

        for h, d in zip(src_pages, dst_pages, strict=True):
            got = backend.read_device_page(d)
            for orig, dec in zip(expected[h], got, strict=True):
                assert np.array_equal(orig, dec), f"Mismatch on host page {h}"

        st = transfer.get_stats()
        assert st["live_pages"] == 24
        assert st["compression_ratio"] > 1.15
        assert st["table_epoch"] >= 1
    finally:
        transfer.destroy()
        assert backend.closed


def test_transfer_overwrite_and_free_generation_safety():
    layer_sizes = [8192, 8192]
    backend = _FakeRaidenStagingBackend(
        num_device_pages=16,
        layer_block_bytes=layer_sizes,
        staging_pages=4,
        expose_ptrs=True,
        dma_delay_s=0.005,
    )
    transfer = CompressedRaidenKVTransfer(
        device_pool=None,
        num_host_pages=8,
        physical_budget_bytes=8 * sum(layer_sizes),
        pool_label="gen_test",
        staging_pages=4,
        num_threads=2,
        calibration_pages=2,
        refresh_pages=None,
        staging_backend=backend,
    )
    try:
        page_a = _make_page_layers("gaussian_fp8", layer_sizes, seed=11)
        page_b = _make_page_layers("skewed_channel_fp8", layer_sizes, seed=22)
        backend.write_device_page(0, page_a)
        backend.write_device_page(1, page_b)

        # Rapidly overwrite host page 0 with page_b while page_a's D2H/compress is in flight.
        ev_a = transfer.backup([0], [0])
        ev_b = transfer.backup([1], [0])
        ev_l = transfer.load([0], [8])
        ev_a.synchronize()
        ev_b.synchronize()
        ev_l.synchronize()

        got = backend.read_device_page(8)
        for orig, dec in zip(page_b, got, strict=True):
            assert np.array_equal(orig, dec), "Stale backup overwrote newer generation!"

        # Free page 0 and verify arena chunks are completely reclaimed.
        transfer.free([0])
        transfer.wait_for_pending_backups()
        st = transfer.get_stats()
        assert st["live_pages"] == 0
        assert st["arena_used_bytes"] == 0
    finally:
        transfer.destroy()


def test_transfer_concurrent_stress_backup_load_free():
    layer_sizes = [16384, 16384]  # 32 KiB/page
    num_host_pages = 32
    staging_pages = 8
    backend = _FakeRaidenStagingBackend(
        num_device_pages=64,
        layer_block_bytes=layer_sizes,
        staging_pages=staging_pages,
        expose_ptrs=True,
        dma_delay_s=0.0005,
    )
    transfer = CompressedRaidenKVTransfer(
        device_pool=None,
        num_host_pages=num_host_pages,
        physical_budget_bytes=num_host_pages * sum(layer_sizes),
        pool_label="stress",
        staging_pages=staging_pages,
        num_threads=4,
        calibration_pages=4,
        refresh_pages=16,
        staging_backend=backend,
    )
    try:
        # Partition host and device pages across 4 independent concurrent worker
        # threads performing rapid backup -> immediate load -> verify -> free cycles.
        errors: list[BaseException] = []

        def _worker(tid: int) -> None:
            try:
                base_h = tid * 8
                src_base = tid * 8
                dst_base = 32 + tid * 8
                for it in range(6):
                    h_pages = [base_h + k for k in range(6)]
                    s_pages = [src_base + k for k in range(6)]
                    d_pages = [dst_base + k for k in range(6)]
                    golden: list[list[np.ndarray]] = []
                    for k, sp in enumerate(s_pages):
                        kind = (
                            "uniform_random"
                            if (it + k) % 5 == 0
                            else "skewed_channel_fp8"
                        )
                        layers = _make_page_layers(
                            kind, layer_sizes, seed=100 * tid + 10 * it + k
                        )
                        backend.write_device_page(sp, layers)
                        golden.append(layers)

                    b_ev = transfer.backup(s_pages, h_pages)
                    l_ev = transfer.load(h_pages, d_pages)
                    b_ev.synchronize()
                    l_ev.synchronize()

                    for k, dp in enumerate(d_pages):
                        got = backend.read_device_page(dp)
                        for orig, dec in zip(golden[k], got, strict=True):
                            assert np.array_equal(orig, dec)

                    transfer.free(h_pages[:3])
                    if it == 5:
                        transfer.free(h_pages[3:])
            except BaseException as exc:  # noqa: BLE001
                errors.append(exc)

        threads = [threading.Thread(target=_worker, args=(i,)) for i in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=30.0)
            assert not t.is_alive(), "Deadlock detected in concurrent stress test"

        assert not errors, f"Concurrent stress test errors: {errors!r}"
        transfer.wait_for_pending_backups()
        st = transfer.get_stats()
        assert st["live_pages"] == 0
        assert st["arena_used_bytes"] == 0
        assert st["spill_bytes"] == 0
    finally:
        transfer.destroy()


def test_transfer_spill_reserve_fallback_and_reclaim():
    layer_sizes = [8192, 8192]  # 16 KiB/page
    raw_page = sum(layer_sizes)
    backend = _FakeRaidenStagingBackend(
        num_device_pages=24,
        layer_block_bytes=layer_sizes,
        staging_pages=2,
        expose_ptrs=True,
    )
    # Tight physical budget: staging=2 pages (32 KiB) + arena=3 pages (48 KiB),
    # while storing 10 incompressible random pages -> must spill cleanly and remain bit-exact.
    transfer = CompressedRaidenKVTransfer(
        device_pool=None,
        num_host_pages=10,
        physical_budget_bytes=5 * raw_page,
        pool_label="spill",
        staging_pages=2,
        num_threads=2,
        calibration_pages=2,
        refresh_pages=None,
        chunk_bytes=4096,
        staging_backend=backend,
    )
    try:
        golden = []
        for p in range(10):
            layers = _make_page_layers("uniform_random", layer_sizes, seed=700 + p)
            backend.write_device_page(p, layers)
            golden.append(layers)

        transfer.backup(list(range(10)), list(range(10))).synchronize()
        transfer.wait_for_pending_backups()
        st = transfer.get_stats()
        assert st["live_pages"] == 10
        assert st["spill_bytes"] > 0

        # Every spilled and arena-resident page must still load 100% bit-exact.
        transfer.load(list(range(10)), list(range(10, 20))).synchronize()
        for p in range(10):
            got = backend.read_device_page(10 + p)
            for orig, dec in zip(golden[p], got, strict=True):
                assert np.array_equal(orig, dec)

        # Freeing all pages reclaims both primary arena and spill bytes to 0.
        transfer.clear()
        st_after = transfer.get_stats()
        assert st_after["live_pages"] == 0
        assert st_after["arena_used_bytes"] == 0
        assert st_after["spill_bytes"] == 0
    finally:
        transfer.destroy()


def test_raiden_staging_rejects_decode_dram_offload():
    from sglang_tpu.compressed_raiden_transfer import _RaidenStagingBackend

    with (
        patch.dict(
            os.environ,
            {"SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM": "1"},
            clear=False,
        ),
        pytest.raises(
            ValueError, match="SGLANG_ENABLE_PREFILL_KV_OFFLOAD_TO_DECODE_DRAM"
        ),
    ):
        _RaidenStagingBackend(device_pool=None, staging_pages=8)


# ---------------------------------------------------------------------------
# 3. TpuDMAHostKVPool & TpuDMAUnifiedHostKVPool sizing, preflight & hooks
# ---------------------------------------------------------------------------


def _make_fake_device_pool(
    *, page_bytes: int, page_size: int = 256, num_pages: int = 16
):
    # Represent a single fused page-major tensor with exact page_bytes per page.
    buf = torch.empty((num_pages, page_bytes), dtype=torch.uint8)
    return SimpleNamespace(
        store_dtype=torch.float8_e4m3fn,
        start_layer=0,
        end_layer=16,
        layer_num=16,
        size=num_pages * page_size,
        page_size=page_size,
        page_buffers=lambda: [buf],
    )


def test_host_pool_sizing_and_preflight_musespark_budget():
    """Verify ~1.258x logical pages inside the exact same 72 GB/rank physical budget."""
    page_size = 256
    full_page_bytes = 1024 * 1024  # 1 MiB/page (Muse Spark Full: 16 layers)
    swa_page_bytes = 3584 * 1024  # 3.5 MiB/page (Muse Spark SWA: 46 layers)
    full_host_gb = 72.0 * 0.70  # 50.4 GB
    swa_host_gb = 72.0 * 0.30  # 21.6 GB

    full_dev = _make_fake_device_pool(page_bytes=full_page_bytes, page_size=page_size)
    swa_dev = _make_fake_device_pool(page_bytes=swa_page_bytes, page_size=page_size)

    def _build_pair(env_overrides: dict[str, str]):
        preflight_calls: list[int] = []
        created_transfers: list[dict] = []

        def _fake_preflight(lengths, **_kwargs):
            req = sum(lengths)
            preflight_calls.append(req)
            return (req, 500 * 10**9)

        def _fake_create(io_backend, dev_pool, num_host_pages, **kwargs):
            tr = MagicMock()
            created_transfers.append(
                {
                    "io_backend": io_backend,
                    "num_host_pages": num_host_pages,
                    "kwargs": kwargs,
                    "mock": tr,
                }
            )
            return tr

        with (
            patch.dict(os.environ, env_overrides, clear=False),
            patch(
                "sglang_tpu.kv_pool_host.host_memory_preflight",
                side_effect=_fake_preflight,
            ),
            patch(
                "sglang_tpu.kv_pool_host.create_tpu_dma_kv_transfer",
                side_effect=_fake_create,
            ),
        ):
            full_pool = TpuDMAHostKVPool(
                full_dev,
                host_to_device_ratio=2.0,
                host_size=full_host_gb,
                page_size=page_size,
                layout="page_first_fused",
                pool_label="full",
            )
            swa_pool = TpuDMAHostKVPool(
                swa_dev,
                host_to_device_ratio=2.0,
                host_size=swa_host_gb,
                page_size=page_size,
                layout="page_first_fused",
                pool_label="swa",
            )
        return full_pool, swa_pool, preflight_calls, created_transfers

    raw_full, raw_swa, raw_pf, raw_tr = _build_pair(
        {"SGLANG_TPU_HICACHE_COMPRESS": "0"}
    )
    cmp_full, cmp_swa, cmp_pf, cmp_tr = _build_pair(
        {
            "SGLANG_TPU_HICACHE_COMPRESS": "1",
            "SGLANG_TPU_HICACHE_COMPRESS_SLOT_RATIO": "0.795",
        }
    )

    # Logical page capacity scales by ~1 / 0.795 = 1.258x on both Full and SWA.
    full_scale = cmp_full.page_num / raw_full.page_num
    swa_scale = cmp_swa.page_num / raw_swa.page_num
    assert 1.255 <= full_scale <= 1.262, f"Unexpected Full scale: {full_scale}"
    assert 1.255 <= swa_scale <= 1.262, f"Unexpected SWA scale: {swa_scale}"

    # Physical RAM checked by host_memory_preflight stays within 72 GB/rank (+1 page rounding).
    assert sum(raw_pf) <= 72.01 * 1e9
    assert sum(cmp_pf) <= 72.01 * 1e9
    # Raw uncompressed path explicitly passes compress=False so _raiden never falls back to env.
    assert raw_tr[0]["kwargs"] == {"draft_pools": (), "compress": False}
    assert cmp_tr[0]["kwargs"]["compress"] is True
    assert cmp_tr[0]["kwargs"]["physical_budget_bytes"] == cmp_pf[0]
    assert cmp_tr[1]["kwargs"]["pool_label"] == "swa"

    # free(), clear(), destroy() forward cleanly to the transfer engine.
    alloc_idx = cmp_full.alloc(2 * page_size)
    assert alloc_idx is not None
    cmp_full.free(alloc_idx)
    cmp_tr[0]["mock"].free.assert_called_once_with([0, 1])

    cmp_full.clear()
    cmp_tr[0]["mock"].clear.assert_called_once()

    cmp_full.destroy()
    cmp_tr[0]["mock"].destroy.assert_called_once()


@pytest.mark.parametrize("bad_ratio", ["0.0", "-0.25", "1.01"])
def test_host_pool_rejects_invalid_slot_ratio(bad_ratio: str):
    dev = _make_fake_device_pool(page_bytes=65536, page_size=256)
    with (
        patch.dict(
            os.environ,
            {
                "SGLANG_TPU_HICACHE_COMPRESS": "1",
                "SGLANG_TPU_HICACHE_COMPRESS_SLOT_RATIO": bad_ratio,
            },
            clear=False,
        ),
        pytest.raises(ValueError, match="SGLANG_TPU_HICACHE_COMPRESS_SLOT_RATIO"),
    ):
        TpuDMAHostKVPool(
            dev,
            host_to_device_ratio=2.0,
            host_size=1,
            page_size=256,
            layout="page_first_fused",
        )


def test_mamba_pool_skips_compression():
    mamba_dev = SimpleNamespace(
        num_mamba_layers=4,
        size=16,
        get_state=lambda: [torch.empty((16, 4096), dtype=torch.float32)],
    )
    created_kwargs = []

    def _fake_create(io_backend, dev_pool, num_host_pages, **kwargs):
        created_kwargs.append(kwargs)
        return MagicMock()

    with (
        patch.dict(os.environ, {"SGLANG_TPU_HICACHE_COMPRESS": "1"}, clear=False),
        patch(
            "sglang_tpu.kv_pool_host.host_memory_preflight", return_value=(0, 1 << 40)
        ),
        patch(
            "sglang_tpu.kv_pool_host.create_tpu_dma_kv_transfer",
            side_effect=_fake_create,
        ),
        patch(
            "sglang_tpu.kv_pool_host.page_major_tensors",
            side_effect=lambda p: p.get_state(),
        ),
    ):
        mamba_pool = TpuDMAMambaPoolHost(
            mamba_dev,
            host_to_device_ratio=2.0,
            host_size=0,
        )

    assert created_kwargs == [{"draft_pools": (), "compress": False}]
    assert mamba_pool.effective_size_per_token == mamba_pool.size_per_token


def test_mamba_pool_routes_to_uncompressed_raiden_when_env_enabled():
    """End-to-end check through create_tpu_dma_kv_transfer -> _raiden.

    Verifies that pool_label="mamba" with SGLANG_TPU_HICACHE_COMPRESS=1 builds
    RaidenKVTransfer rather than falling through _raiden's env fallback to
    CompressedRaidenKVTransfer.
    """
    mamba_dev = SimpleNamespace(
        num_mamba_layers=4,
        size=16,
        get_state=lambda: [torch.empty((16, 4096), dtype=torch.float32)],
    )
    with (
        patch.dict(os.environ, {"SGLANG_TPU_HICACHE_COMPRESS": "1"}, clear=False),
        patch(
            "sglang_tpu.kv_pool_host.host_memory_preflight", return_value=(0, 1 << 40)
        ),
        patch(
            "sglang_tpu.kv_pool_host.page_major_tensors",
            side_effect=lambda p: p.get_state(),
        ),
        patch(
            "sglang_tpu.compressed_raiden_transfer.CompressedRaidenKVTransfer"
        ) as cmp_cls,
        patch("sglang_tpu.raiden_transfer.RaidenKVTransfer") as raw_cls,
    ):
        mamba_pool = TpuDMAMambaPoolHost(
            mamba_dev,
            host_to_device_ratio=2.0,
            host_size=0,
        )

    assert mamba_pool.effective_size_per_token == mamba_pool.size_per_token
    raw_cls.assert_called_once()
    cmp_cls.assert_not_called()


def test_mamba_pool_label_with_unsharded_draft_passes_compress_false_to_both():
    device_page = 16
    widened_page = 128
    target = SimpleNamespace(
        size=32 * device_page,
        page_size=device_page,
        store_dtype=torch.float8_e4m3fn,
        start_layer=0,
        end_layer=2,
        layer_num=2,
        page_buffers=lambda: [
            torch.empty((33, device_page, 64), dtype=torch.uint8),
            torch.empty((33, device_page, 64), dtype=torch.uint8),
        ],
    )
    unsharded_draft = SimpleNamespace(
        size=32 * widened_page,
        page_size=device_page,
        store_dtype=torch.float8_e4m3fn,
        start_layer=0,
        end_layer=1,
        layer_num=1,
        page_buffers=lambda: [
            torch.empty((33 * 8, device_page, 64), dtype=torch.uint8),
        ],
    )
    created_kwargs = []

    def _fake_create(io_backend, dev_pool, num_host_pages, **kwargs):
        created_kwargs.append(kwargs)
        return MagicMock()

    with (
        patch.dict(os.environ, {"SGLANG_TPU_HICACHE_COMPRESS": "1"}, clear=False),
        patch(
            "sglang_tpu.kv_pool_host.host_memory_preflight", return_value=(0, 1 << 40)
        ),
        patch(
            "sglang_tpu.kv_pool_host.create_tpu_dma_kv_transfer",
            side_effect=_fake_create,
        ),
    ):
        pool = TpuDMAHostKVPool(
            target,
            host_to_device_ratio=2.0,
            host_size=0,
            page_size=widened_page,
            layout="page_first_fused",
            pool_label="mamba",
            mtp_draft_device_pools=(unsharded_draft,),
        )

    assert pool.effective_size_per_token == pool.size_per_token
    assert len(created_kwargs) == 2
    assert all(kw["compress"] is False for kw in created_kwargs)


@pytest.mark.parametrize(
    "page_num, slot_ratio, expected_staging_pages, expects_exceed_nominal",
    [
        # Staging capped at 256 // 4 = 64 pages <= 203.52 nominal compressed pages.
        (256, 0.795, 64, False),
        # Tiny pool: staging = max(1, 2 // 4) = 1 page <= 1.59 nominal pages.
        (2, 0.795, 1, False),
        # Single-page pool: staging = 1 page > 0.795 nominal pages -> floor wins.
        (1, 0.795, 1, True),
        # Extreme ratio (< 0.25): staging = 16 // 4 = 4 pages > 3.2 nominal pages.
        (16, 0.20, 4, True),
    ],
    ids=[
        "small_256_pages_capped_at_64",
        "tiny_2_pages_staging_1",
        "single_page_staging_floor_exceeds_nominal",
        "extreme_ratio_lt_0_25_staging_floor_exceeds_nominal",
    ],
)
def test_compressed_pool_physical_budget_small_pool_boundaries(
    page_num: int,
    slot_ratio: float,
    expected_staging_pages: int,
    expects_exceed_nominal: bool,
):
    page_size = 256
    size_per_token = 4096  # 1 MiB raw page
    raw_page_bytes = size_per_token * page_size
    effective_page_bytes = max(1, int(size_per_token * slot_ratio)) * page_size
    nominal_budget = page_num * effective_page_bytes

    with patch.dict(
        os.environ, {"SGLANG_TPU_HICACHE_COMPRESS_STAGING_PAGES": "256"}, clear=False
    ):
        staging = compressed_staging_pages(page_num)
        budget = _compressed_pool_physical_budget(
            page_num, raw_page_bytes, effective_page_bytes
        )

    assert staging == expected_staging_pages
    staging_bytes = expected_staging_pages * raw_page_bytes
    if expects_exceed_nominal:
        assert budget == staging_bytes
        assert budget > nominal_budget
    else:
        assert budget == nominal_budget
        assert staging_bytes <= nominal_budget


def test_create_tpu_dma_kv_transfer_routes_to_compressed_when_enabled():
    with (
        patch.dict(os.environ, {"SGLANG_TPU_HICACHE_COMPRESS": "1"}, clear=False),
        patch(
            "sglang_tpu.compressed_raiden_transfer.CompressedRaidenKVTransfer"
        ) as cmp_cls,
        patch("sglang_tpu.raiden_transfer.RaidenKVTransfer") as raw_cls,
    ):
        create_tpu_dma_kv_transfer(
            TPU_HICACHE_IO_BACKEND,
            "dev_pool",
            64,
            physical_budget_bytes=1024,
            pool_label="full",
        )
        cmp_cls.assert_called_once_with(
            "dev_pool",
            64,
            draft_pools=(),
            physical_budget_bytes=1024,
            pool_label="full",
        )
        raw_cls.assert_not_called()


def test_unified_host_pool_compression_sizing_and_refcounted_destroy():
    page_size = 256
    page_bytes = 1024 * 1024  # 1 MiB per physical unified page
    backing = SimpleNamespace(
        store_dtype=torch.float8_e4m3fn,
        page_buffers=lambda: [torch.empty((16, page_bytes), dtype=torch.uint8)],
    )
    unified_pool = SimpleNamespace(
        layout=SimpleNamespace(num_swa_groups=2),
        kv_pool=backing,
        size=16 * page_size,
        full=SimpleNamespace(num_layers=8),
        swa=SimpleNamespace(num_layers=16),
        swa_group_pages=torch.zeros((1, 16), dtype=torch.int32),
    )

    tr_mock = MagicMock()
    preflight_req: list[int] = []

    def _fake_preflight(lengths, **_kwargs):
        req = sum(lengths)
        preflight_req.append(req)
        return (req, 500 * 10**9)

    with (
        patch.dict(
            os.environ,
            {
                "SGLANG_TPU_HICACHE_COMPRESS": "1",
                "SGLANG_TPU_HICACHE_COMPRESS_SLOT_RATIO": "0.795",
            },
            clear=False,
        ),
        patch(
            "sglang_tpu.kv_pool_host.host_memory_preflight", side_effect=_fake_preflight
        ),
        patch("sglang_tpu.kv_pool_host.unified_hicache_swa_share", return_value=0.3),
        patch(
            "sglang_tpu.kv_pool_host.create_tpu_dma_kv_transfer", return_value=tr_mock
        ) as create_mock,
    ):
        full_host, swa_host = TpuDMAUnifiedHostKVPool.build_pair(
            unified_pool,
            io_backend=TPU_HICACHE_IO_BACKEND,
            host_to_device_ratio=2.0,
            host_size=10.0,
            page_size=page_size,
        )

    assert preflight_req[0] <= 10.01 * 1e9
    # Uncompressed 10 GB at 1 MiB/page would be ~9537 pages; at 0.795 -> ~11997 pages (~1.258x).
    assert 11900 <= full_host.page_num <= 12100
    assert create_mock.call_args.kwargs["compress"] is True
    assert create_mock.call_args.kwargs["pool_label"] == "unified"

    idx = full_host.alloc(2 * page_size)
    assert idx is not None
    full_host.free(idx)
    tr_mock.free.assert_called_once()

    # Destroying the first unified endpoint must NOT destroy the shared transfer.
    full_host.destroy()
    tr_mock.destroy.assert_not_called()
    # Destroying the second unified endpoint releases the shared transfer once.
    swa_host.destroy()
    tr_mock.destroy.assert_called_once()


def test_unified_host_pool_uncompressed_passes_compress_false():
    page_size = 256
    page_bytes = 1024 * 1024
    backing = SimpleNamespace(
        store_dtype=torch.float8_e4m3fn,
        page_buffers=lambda: [torch.empty((16, page_bytes), dtype=torch.uint8)],
    )
    unified_pool = SimpleNamespace(
        layout=SimpleNamespace(num_swa_groups=2),
        kv_pool=backing,
        size=16 * page_size,
        full=SimpleNamespace(num_layers=8),
        swa=SimpleNamespace(num_layers=16),
        swa_group_pages=torch.zeros((1, 16), dtype=torch.int32),
    )

    with (
        patch.dict(os.environ, {"SGLANG_TPU_HICACHE_COMPRESS": "0"}, clear=False),
        patch(
            "sglang_tpu.kv_pool_host.host_memory_preflight",
            side_effect=lambda lengths, **_: (sum(lengths), 500 * 10**9),
        ),
        patch("sglang_tpu.kv_pool_host.unified_hicache_swa_share", return_value=0.3),
        patch(
            "sglang_tpu.kv_pool_host.create_tpu_dma_kv_transfer",
            return_value=MagicMock(),
        ) as create_mock,
    ):
        TpuDMAUnifiedHostKVPool.build_pair(
            unified_pool,
            io_backend=TPU_HICACHE_IO_BACKEND,
            host_to_device_ratio=2.0,
            host_size=10.0,
            page_size=page_size,
        )

    assert create_mock.call_args.kwargs == {"compress": False}


@pytest.mark.parametrize(
    "ordered_slots, max_wave, expected_waves",
    [
        (False, 0, 2),
        (True, 0, 2),
        (True, 8, 3),
    ],
    ids=[
        "default_fifo_slots_half_wave",
        "ordered_slots_half_wave",
        "ordered_slots_small_wave_8",
    ],
)
def test_ordered_slots_wave_telemetry_and_coalescing(
    ordered_slots, max_wave, expected_waves
):
    layer_sizes = (4096, 4096)
    num_dev_pages = 40
    num_host_pages = 40
    staging_pages = 32
    backend = _FakeRaidenStagingBackend(
        num_device_pages=num_dev_pages,
        layer_block_bytes=layer_sizes,
        staging_pages=staging_pages,
        expose_ptrs=True,
        dma_delay_s=0.001,
    )
    transfer = CompressedRaidenKVTransfer(
        device_pool=None,
        num_host_pages=num_host_pages,
        physical_budget_bytes=num_host_pages * sum(layer_sizes),
        pool_label="ordered_test",
        staging_pages=staging_pages,
        num_threads=4,
        calibration_pages=4,
        refresh_pages=None,
        ordered_slots=ordered_slots,
        max_wave=max_wave,
        staging_backend=backend,
    )
    try:
        # Seed 24 device pages and back them up in interleaved chunks to
        # scramble a FIFO free-slot deque.
        originals: dict[int, list[np.ndarray]] = {}
        for p in range(24):
            layers = _make_page_layers("gaussian_fp8", layer_sizes, seed=500 + p)
            originals[p] = layers
            backend.write_device_page(p, layers)

        ev_a = transfer.backup([0, 2, 4, 6, 8, 10], [0, 2, 4, 6, 8, 10])
        ev_b = transfer.backup([1, 3, 5, 7, 9, 11], [1, 3, 5, 7, 9, 11])
        ev_c = transfer.backup(list(range(12, 24)), list(range(12, 24)))
        ev_a.synchronize()
        ev_b.synchronize()
        ev_c.synchronize()
        transfer.wait_for_pending_backups()

        # Reload 24 pages into contiguous device range [16..39] passed in
        # shuffled order so ordered_slots must sort (dev, host) and acquire
        # contiguous staging runs.
        src_host = list(range(24))
        dst_dev = list(range(16, 40))
        perm = [
            17,
            2,
            23,
            8,
            0,
            14,
            5,
            20,
            11,
            1,
            19,
            6,
            13,
            3,
            22,
            9,
            4,
            15,
            7,
            21,
            12,
            10,
            18,
            16,
        ]
        shuffled_host = [src_host[i] for i in perm]
        shuffled_dev = [dst_dev[i] for i in perm]

        load_ev = transfer.load(shuffled_host, shuffled_dev)
        load_ev.synchronize()

        for h, d in zip(src_host, dst_dev, strict=True):
            got = backend.read_device_page(d)
            for l_idx in range(len(layer_sizes)):
                assert np.array_equal(got[l_idx], originals[h][l_idx])

        st = transfer.get_stats()
        assert st["load_ops"] == 1
        assert st["load_waves"] == expected_waves
        assert st["load_pages"] == 24
        assert st["load_decompress_s"] >= 0.0
        assert st["load_dma_wait_s"] >= 0.0
        assert st["load_wall_s"] >= 0.0
        if ordered_slots:
            # Global op-level sort before wave slicing packs shuffled pages
            # targeting contiguous device range [16..39] into exactly 1
            # contiguous DMA run per wave.
            assert st["load_contiguous_runs"] == expected_waves
    finally:
        transfer.destroy()


@pytest.mark.parametrize("wave_kind", ["compress", "decompress"])
def test_wave_drains_all_sibling_workers_before_raising_on_error(wave_kind: str):
    """Error in one worker must wait for all sibling workers before unwinding.

    Otherwise the caller's ``finally:`` block releases staging slots back to
    the free ring while sibling ``_codec_pool`` threads are still reading or
    writing those raw staging buffers.
    """
    layer_sizes = (4096, 4096)
    backend = _FakeRaidenStagingBackend(
        num_device_pages=8,
        layer_block_bytes=layer_sizes,
        staging_pages=4,
        expose_ptrs=True,
    )
    transfer = CompressedRaidenKVTransfer(
        device_pool=None,
        num_host_pages=8,
        physical_budget_bytes=8 * sum(layer_sizes),
        pool_label=f"err_drain_{wave_kind}",
        staging_pages=4,
        num_threads=2,
        staging_backend=backend,
    )
    try:
        sibling_started = threading.Event()
        allow_sibling_finish = threading.Event()
        sibling_finished = threading.Event()
        caller_done = threading.Event()
        events: list[str] = []
        caught: list[BaseException] = []

        if wave_kind == "compress":

            def _stub_compress(host_page: int, expected_gen: int, staging_slot: int):
                if host_page == 0:
                    assert sibling_started.wait(timeout=5.0)
                    raise RuntimeError("injected compress failure")
                sibling_started.set()
                assert allow_sibling_finish.wait(timeout=5.0)
                events.append("sibling_finished")
                sibling_finished.set()
                return (sum(layer_sizes), sum(layer_sizes), False, 0.001)

            patch_target = patch.object(
                transfer, "_compress_one_page", side_effect=_stub_compress
            )

            def _run_wave() -> None:
                try:
                    transfer._compress_and_commit_wave([0, 1], [1, 1], [0, 1])
                except BaseException as exc:  # noqa: BLE001
                    caught.append(exc)
                finally:
                    events.append("caller_exited")
                    caller_done.set()

        else:

            def _stub_decompress(host_page: int, staging_slot: int):
                if host_page == 0:
                    assert sibling_started.wait(timeout=5.0)
                    raise RuntimeError("injected decompress failure")
                sibling_started.set()
                assert allow_sibling_finish.wait(timeout=5.0)
                events.append("sibling_finished")
                sibling_finished.set()
                return (sum(layer_sizes), 0.001)

            patch_target = patch.object(
                transfer, "_decompress_one_page", side_effect=_stub_decompress
            )

            def _run_wave() -> None:
                try:
                    transfer._decompress_wave([0, 1], [0, 1])
                except BaseException as exc:  # noqa: BLE001
                    caught.append(exc)
                finally:
                    events.append("caller_exited")
                    caller_done.set()

        with patch_target:
            caller = threading.Thread(target=_run_wave, daemon=True)
            caller.start()
            assert sibling_started.wait(timeout=5.0)
            # Failing page 0 has raised, but caller must remain blocked waiting
            # for sibling page 1 to finish before returning/raising.
            assert not caller_done.wait(timeout=0.05)
            allow_sibling_finish.set()
            caller.join(timeout=5.0)
            assert not caller.is_alive()

        assert sibling_finished.is_set()
        assert len(caught) == 1
        assert isinstance(caught[0], RuntimeError)
        assert f"injected {wave_kind} failure" in str(caught[0])
        assert events == ["sibling_finished", "caller_exited"]
    finally:
        transfer.destroy()


def test_collect_futures_preserves_first_exception_after_draining_all():
    f0: Future[int] = Future()
    f1: Future[int] = Future()
    f2: Future[int] = Future()
    f0.set_exception(ValueError("first"))
    f1.set_result(42)
    f2.set_exception(RuntimeError("second"))

    with pytest.raises(ValueError, match="first"):
        _collect_futures([f0, f1, f2])


def test_codec_concurrent_calibration_and_refresh_distinct_epochs():
    """Concurrent calibration + refresh table builds must get distinct epochs.

    If worker A triggers ``calibration_pages`` and builds its table outside
    ``_cal_lock`` while worker B hits ``refresh_pages`` and publishes first,
    both must get distinct monotonic epochs (1 and 2), both tables must remain
    in ``_tables_by_epoch``, and the slower epoch 1 must not regress
    ``_active_tables`` back below epoch 2.
    """
    layer_sizes = (8192, 8192)
    codec = FP8LosslessCodec(
        layer_sizes,
        calibration_pages=1,
        refresh_pages=2,
    )
    page_a = _make_page_layers("gaussian_fp8", layer_sizes, seed=101)
    page_b = _make_page_layers("skewed_channel_fp8", layer_sizes, seed=202)
    ptrs_a = [int(a.ctypes.data) for a in page_a]
    ptrs_b = [int(a.ctypes.data) for a in page_b]

    orig_from_hists = CodecTableSet.from_hists
    epoch1_entered = threading.Event()
    allow_epoch1_finish = threading.Event()
    seen_epochs: list[int] = []
    seen_lock = threading.Lock()

    def _wrapped_from_hists(epoch: int, hists: np.ndarray, lib):
        with seen_lock:
            seen_epochs.append(epoch)
        if epoch == 1:
            epoch1_entered.set()
            assert allow_epoch1_finish.wait(timeout=5.0)
        return orig_from_hists(epoch, hists, lib)

    with patch.object(CodecTableSet, "from_hists", side_effect=_wrapped_from_hists):
        worker_a = threading.Thread(
            target=codec.observe_layers, args=(ptrs_a,), daemon=True
        )
        worker_a.start()
        assert epoch1_entered.wait(timeout=5.0)

        # Worker B triggers refresh_pages while Worker A is still building epoch 1.
        codec.observe_layers(ptrs_b)
        assert codec.active_epoch == 2
        assert 2 in codec._tables_by_epoch
        assert 1 not in codec._tables_by_epoch

        # Let Worker A finish and publish epoch 1 after epoch 2 is already active.
        allow_epoch1_finish.set()
        worker_a.join(timeout=5.0)
        assert not worker_a.is_alive()

    assert seen_epochs == [1, 2]
    assert set(codec._tables_by_epoch.keys()) == {1, 2}
    assert codec._tables_by_epoch[1].epoch == 1
    assert codec._tables_by_epoch[2].epoch == 2
    assert codec._active_tables is codec._tables_by_epoch[2]
    assert codec.active_epoch == 2

    # Pages encoded with either epoch's table decode bit-exact.
    blob_e2, is_raw_e2 = codec.compress_page_bytes(page_b, observe=False)
    assert not is_raw_e2 and blob_e2[1] == 2
    dec_e2 = codec.decompress_page_bytes(blob_e2)
    for orig, got in zip(page_b, dec_e2, strict=True):
        assert np.array_equal(orig, got)

    # Also verify a payload encoded under epoch 1 decodes cleanly via _tables_by_epoch[1].
    codec._active_tables = codec._tables_by_epoch[1]
    try:
        blob_e1, is_raw_e1 = codec.compress_page_bytes(page_a, observe=False)
    finally:
        codec._active_tables = codec._tables_by_epoch[2]
    assert not is_raw_e1 and blob_e1[0] == PAGE_MODE_HUFF5_M3 and blob_e1[1] == 1
    dec_e1 = codec.decompress_page_bytes(blob_e1)
    for orig, got in zip(page_a, dec_e1, strict=True):
        assert np.array_equal(orig, got)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
