# SPDX-License-Identifier: Apache-2.0
"""Bitwise unit tests for SGLANG_TPU_DSV41_EXTEND_HOST_FAST (host-only extend
prep & long-prompt admission cuts) and SGLANG_TPU_DSV41_HICACHE_POLL_STRIDE."""

from __future__ import annotations

import array
import types

import numpy as np
import pytest
import torch

from pathlib import Path

from sglang.srt.mem_cache import allocation as alloc
from sglang.srt.mem_cache.radix_cache import RadixKey
from sglang.srt.model_executor.forward_batch_info import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu import compile_cache
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.envs import extend_host_fast_enabled, extend_host_fast_flag
from sglang_tpu.experimental.speculative import extend_host_cuts
from sglang_tpu.experimental.speculative.block_spec_worker import (
    TpuBlockSpecWorker,
)
from sglang_tpu.hiradix_cache import HiRadixCache, HiTreeNode
from sglang_tpu.models.deepseek_v41 import (
    attention_backend as ab,
    decoder_replay as dr,
    extend_host_rows as ext,
    hicache as dsv41_hc,
    request_window as rw,
)

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def _assert_tree_eq(a, b, path="root"):
    if isinstance(a, torch.Tensor):
        assert isinstance(b, torch.Tensor), f"{path}: expected Tensor"
        assert a.dtype == b.dtype and a.shape == b.shape, (
            f"{path}: {a.dtype}/{a.shape} != {b.dtype}/{b.shape}"
        )
        assert torch.equal(a, b), f"{path}: tensor values differ"
    elif isinstance(a, dict):
        assert isinstance(b, dict) and list(a.keys()) == list(b.keys()), path
        for k in a:
            _assert_tree_eq(a[k], b[k], f"{path}.{k}")
    elif hasattr(a, "__struct_fields__"):
        for f in a.__struct_fields__:
            _assert_tree_eq(getattr(a, f), getattr(b, f), f"{path}.{f}")
    elif isinstance(a, tuple):
        assert type(a) is type(b) and len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            _assert_tree_eq(x, y, f"{path}[{i}]")
    elif hasattr(a, "__dict__"):
        assert set(a.__dict__.keys()) == set(b.__dict__.keys()), path
        for k in a.__dict__:
            _assert_tree_eq(a.__dict__[k], b.__dict__[k], f"{path}.{k}")
    else:
        assert a == b, f"{path}: {a!r} != {b!r}"


def test_flags_default_off_and_unkeyed_in_caches():
    assert tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.get() is False
    assert extend_host_fast_enabled() is False
    assert tpu_envs.SGLANG_TPU_DSV41_HICACHE_POLL_STRIDE.get() == 1
    lgc_src = (
        Path(__file__).resolve().parents[5]
        / "sglang_tpu"
        / "compilation"
        / "lowered_graph_cache.py"
    ).read_text()
    for name in (
        "SGLANG_TPU_DSV41_EXTEND_HOST_FAST",
        "SGLANG_TPU_DSV41_HICACHE_POLL_STRIDE",
    ):
        assert f'"{name}"' in lgc_src
        assert name in compile_cache._ENV_FIELDS_NOT_KEYED


def test_extend_host_fast_subflag_precedence():
    f = tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_ROWS
    with tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(False):
        assert extend_host_fast_flag(f) is False
        assert ext.host_rows_on() is False
        assert extend_host_cuts.shared_extend_positions_on() is False
    with tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(True):
        assert extend_host_fast_flag(f) is True
        assert ext.host_rows_on() is True
        assert ext.slot_row_cache_on() is True
        assert ext.extend_slot_mirror_on() is True
        assert ext.zero_tail_on() is True
        assert ext.idle_extend_on() is True
        assert extend_host_cuts.shared_extend_positions_on() is True
        with f.override(False):
            assert extend_host_fast_flag(f) is False
            assert ext.host_rows_on() is False


@pytest.mark.parametrize("is_final", [True, False])
@pytest.mark.parametrize("n_reqs", [1, 3])
def test_build_forward_metadata_bitwise_extend_host_fast(is_final, n_reqs):
    frozen = ab._COMPILED_ROWS_STATE[0]
    ab._COMPILED_ROWS_STATE[0] = True
    try:
        max_ctx = 65536
        bs = 4
        slots = 9
        num_tokens = 2048
        g = torch.Generator().manual_seed(42 + n_reqs + int(is_final))
        r2t = torch.randint(0, 1 << 20, (slots, max_ctx), generator=g, dtype=torch.int32)
        r2t[0].zero_()
        swa_valid_from = torch.zeros((slots,), dtype=torch.int32)
        window = types.SimpleNamespace(
            workspace_first_page=rw.RESERVED_PAGES + rw.RING_PAGES * slots,
            workspace_pages=rw._workspace_pages(
                num_slots=slots, chunk_tokens=num_tokens, batch_rows=bs
            ),
            plan_requests=slots - 1,
        )

        def make_fb():
            counts = [0] * bs
            prefixes = [0] * bs
            req_slots = [0] * bs
            fills = [0] * bs
            pos = torch.zeros((num_tokens,), dtype=torch.int64)
            loc = torch.zeros((num_tokens,), dtype=torch.int64)
            off = 0
            per = 512 if n_reqs > 1 else num_tokens
            for i in range(n_reqs):
                p = 4096 + i * 1024
                req_slots[i] = i + 1
                prefixes[i] = p
                counts[i] = per
                fills[i] = p + per if is_final else p + per + 4096
                pos[off : off + per] = torch.arange(p, p + per, dtype=torch.int64)
                loc[off : off + per] = torch.arange(
                    1024 + off, 1024 + off + per, dtype=torch.int64
                )
                off += per
            seq = [p + c for p, c in zip(prefixes, counts)]
            bucket = 512 if (is_final and n_reqs > 1) else (128 if is_final else 0)
            return types.SimpleNamespace(
                forward_mode=ForwardMode.EXTEND,
                batch_size=bs,
                positions=pos,
                out_cache_loc=loc,
                req_pool_indices=torch.tensor(req_slots, dtype=torch.int64),
                req_pool_indices_cpu=torch.tensor(req_slots, dtype=torch.int64),
                extend_seq_lens=torch.tensor(counts, dtype=torch.int64),
                extend_seq_lens_cpu=counts,
                extend_prefix_lens_cpu=prefixes,
                seq_lens_cpu=torch.tensor(seq, dtype=torch.int64),
                encoder_swa_row_floor=None,
                encoder_swa_compress_rows=None,
                decoder_rows_bucket=bucket,
                decoder_fill_lens=fills,
                decoder_replay_warmup=False,
                spec_info=None,
            )

        with tpu_envs.SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS.override("prompt"):
            ext.reset_for_tests()
            ab._reset_tail_metadata_lean()
            with tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(False):
                ref = ab.build_forward_metadata(
                    make_fb(),
                    req_to_token=r2t,
                    full_to_swa_index_mapping=None,
                    request_window=window,
                    swa_ring_valid_from=swa_valid_from,
                    max_context_len=max_ctx,
                    low_ratios=(1, 2),
                    device=torch.device("cpu"),
                    decoder_replay=True,
                    decoder_low_ratios=(1, 2),
                )
            ext.reset_for_tests()
            ab._reset_tail_metadata_lean()
            with tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(True):
                got = ab.build_forward_metadata(
                    make_fb(),
                    req_to_token=r2t,
                    full_to_swa_index_mapping=None,
                    request_window=window,
                    swa_ring_valid_from=swa_valid_from,
                    max_context_len=max_ctx,
                    low_ratios=(1, 2),
                    device=torch.device("cpu"),
                    decoder_replay=True,
                    decoder_low_ratios=(1, 2),
                )
                # Mutate 2 pages on slot 1 and verify incremental mirror update
                r2t[1, 4096:4608] = torch.arange(512, dtype=torch.int32) + 77777
                got2 = ab.build_forward_metadata(
                    make_fb(),
                    req_to_token=r2t,
                    full_to_swa_index_mapping=None,
                    request_window=window,
                    swa_ring_valid_from=swa_valid_from,
                    max_context_len=max_ctx,
                    low_ratios=(1, 2),
                    device=torch.device("cpu"),
                    decoder_replay=True,
                    decoder_low_ratios=(1, 2),
                )
            with tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(False):
                ref2 = ab.build_forward_metadata(
                    make_fb(),
                    req_to_token=r2t,
                    full_to_swa_index_mapping=None,
                    request_window=window,
                    swa_ring_valid_from=swa_valid_from,
                    max_context_len=max_ctx,
                    low_ratios=(1, 2),
                    device=torch.device("cpu"),
                    decoder_replay=True,
                    decoder_low_ratios=(1, 2),
                )
        _assert_tree_eq(ref, got, "first")
        _assert_tree_eq(ref2, got2, "updated")
    finally:
        ab._COMPILED_ROWS_STATE[0] = frozen
        ext.reset_for_tests()
        ab._reset_tail_metadata_lean()


def test_plan_tail_rows_bitwise_edge_cases():
    qsl = torch.tensor([0, 300, 500, 500, 500], dtype=torch.int64)
    pos = torch.zeros(512, dtype=torch.int64)
    pos[:300] = torch.arange(1000, 1300)
    pos[300:500] = torch.arange(500, 700)
    valid = torch.zeros(512, dtype=torch.bool)
    valid[:295] = True
    valid[300:500] = True
    floors = torch.tensor([1000, 500, 0, 0], dtype=torch.int64)
    for fills, bucket in [
        ([1300, 700, 0, 0], 256),
        ([5000, 5000, 0, 0], 128),
        ([1300, 5000, 0, 0], 128),
    ]:
        with tpu_envs.SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS.override("prompt"):
            with tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(False):
                ref = dr.plan_tail_rows(
                    fill_lens=fills,
                    query_start_loc=qsl,
                    positions=pos,
                    valid=valid,
                    floors=floors,
                    bucket=bucket,
                )
            with tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(True):
                got = dr.plan_tail_rows(
                    fill_lens=fills,
                    query_start_loc=qsl,
                    positions=pos,
                    valid=valid,
                    floors=floors,
                    bucket=bucket,
                )
        _assert_tree_eq(ref, got, f"tail_{bucket}")


def test_radix_key_match_at_bitwise_and_hiradix_offset_walk():
    # Edge cases: full match, mismatch at 0/1/mid/end, bigram, limit, offset
    base = array.array("q", range(4096))
    for mismatch_pos in (None, 0, 1, 63, 64, 255, 256, 2047, 4095):
        other_arr = array.array("q", base)
        if mismatch_pos is not None:
            other_arr[mismatch_pos] = -999
        for is_bigram in (False, True):
            for page_size in (1, 256):
                for offset in (0, 256):
                    k0 = RadixKey(base, is_bigram=is_bigram, limit=3584)
                    padded = array.array("q", [0] * offset) + other_arr
                    k1 = RadixKey(padded, is_bigram=is_bigram)
                    with tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(False):
                        ref = k0.match_at(k1, offset=offset, page_size=page_size)
                    with tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(True):
                        got = k0.match_at(k1, offset=offset, page_size=page_size)
                    assert ref == got, (mismatch_pos, is_bigram, page_size, offset)

    # HiRadixCache offset walk parity (including node split)
    def make_tree():
        cache = HiRadixCache.__new__(HiRadixCache)
        cache.disable = False
        cache.is_eagle = False
        cache.page_size = 256
        root = HiTreeNode()
        root.key = RadixKey(array.array("q"))
        root.value = torch.empty(0, dtype=torch.int64)
        root.host_value = torch.empty(0, dtype=torch.int64)
        cache.root_node = root
        parent = root
        for lvl in range(6):
            nd = HiTreeNode()
            nd.parent = parent
            nd.key = RadixKey(array.array("q", range(lvl * 512, (lvl + 1) * 512)))
            nd.value = torch.arange(lvl * 512, (lvl + 1) * 512, dtype=torch.int64)
            nd.host_value = nd.value.clone()
            parent.children[nd.key.child_key(256)] = nd
            parent = nd
        return cache

    q_arr = array.array("q", range(6 * 512))
    q_arr[4 * 512 + 300] = -1  # forces split inside level 4 at page boundary 256
    params = types.SimpleNamespace(key=RadixKey(q_arr))
    c_off = make_tree()
    with tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(False):
        r_off = c_off.match_prefix(params)
    c_on = make_tree()
    with tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(True):
        r_on = c_on.match_prefix(params)
    assert r_off.device_prefix_len == r_on.device_prefix_len == 4 * 512 + 256
    assert r_off.host_hit_length == r_on.host_hit_length


def test_write_cache_indices_skips_held_prefix_bitwise(monkeypatch):
    monkeypatch.setattr(alloc, "attention_backends", lambda: ("dsv4", "dsv4"))
    monkeypatch.setattr(alloc, "support_triton", lambda _backend: False)
    class RecordingPool:
        def __init__(self, r2t):
            self.req_to_token = r2t
            self.host_resident = True
            self.device = torch.device("cpu")
            self.writes = []

        def write(self, indices, values):
            self.writes.append(indices)
            self.req_to_token[indices] = values

    r2t_off = torch.zeros((4, 8192), dtype=torch.int32)
    r2t_off[1, :4096] = torch.arange(4096, dtype=torch.int32) + 100
    r2t_on = r2t_off.clone()
    pool_off, pool_on = RecordingPool(r2t_off), RecordingPool(r2t_on)

    out_loc = torch.arange(512, dtype=torch.int32) + 9000
    rpi = torch.tensor([1], dtype=torch.int64)
    pref_l = torch.tensor([4096], dtype=torch.int64)
    seq_l = torch.tensor([4608], dtype=torch.int64)
    ext_l = torch.tensor([512], dtype=torch.int64)

    # Flag off passes full prefix tensor and performs 2 writes
    alloc.write_cache_indices(
        out_loc, rpi, rpi, pref_l, pref_l, seq_l, seq_l, ext_l, ext_l,
        [r2t_off[1, :4096].to(torch.int64)], pool_off,
    )
    # Flag on passes None for holds_kv prefix and performs only 1 write
    alloc.write_cache_indices(
        out_loc, rpi, rpi, pref_l, pref_l, seq_l, seq_l, ext_l, ext_l,
        [None], pool_on,
    )
    assert len(pool_off.writes) == 2
    assert len(pool_on.writes) == 1
    assert torch.equal(r2t_off, r2t_on)


def test_hicache_segments_vectorized_bitwise():
    rng = np.random.default_rng(7)
    src_p, dst_p = [], []
    for _ in range(40):
        run = int(rng.integers(1, 20))
        s0 = int(rng.integers(0, 50000))
        d0 = int(rng.integers(0, 50000))
        for k in range(run):
            src_p.append(s0 + k)
            dst_p.append(d0 + k)
    for rows in (256, 128, 66, 33):
        with tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(False):
            ref = dsv41_hc._segments(src_p, dst_p, rows)
        with tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(True):
            got = dsv41_hc._segments(src_p, dst_p, rows)
        assert ref == got


def test_block_spec_worker_extend_ring_skip_bitwise():
    worker = TpuBlockSpecWorker.__new__(TpuBlockSpecWorker)
    worker._target_worker = types.SimpleNamespace(
        model_runner=types.SimpleNamespace(
            attn_backend=types.SimpleNamespace(decoder_replay=True)
        )
    )
    for fill_len in (20000, 4096):  # mid-prompt (skip all) vs final chunk
        batch = types.SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            prefix_lens=[2048],
            extend_lens=[2048],
            encoder_swa_reset=[False],
            decoder_fill_lens=[fill_len],
            reqs=[object()],
            out_cache_loc=torch.zeros((2048,), dtype=torch.int32),
        )
        positions = torch.arange(2048, 4096, dtype=torch.int64)
        ring_rows = torch.arange(100, 100 + 2048, dtype=torch.int64)
        with tpu_envs.SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS.override("prompt"):
            with tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(False):
                ref = worker._skip_rows_below_decoder_replay(
                    batch, positions, ring_rows
                ).to(batch.out_cache_loc.dtype)
            with tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(True):
                fast_all = worker._try_skip_all_extend_ring_rows(batch, positions)
                if fill_len == 20000:
                    assert fast_all is not None
                    got = fast_all
                else:
                    assert fast_all is None
                    got = worker._skip_rows_below_decoder_replay(
                        batch, positions, ring_rows
                    ).to(batch.out_cache_loc.dtype)
        assert torch.equal(ref, got)
        assert ref.dtype == got.dtype


def test_audit_fix1_extend_host_fast_applies_encoder_swa_reset_when_skipping_ring_rows():
    """Regression test for Audit Fix 1:
    When EXTEND_HOST_FAST=1 runs without DRAFT_EXTEND_KV_SKIP_OLD, a newly
    admitted multi-chunk prompt's first chunk has encoder_swa_reset=True and
    plan.num_rows == 0. _try_skip_all_extend_ring_rows() must still call
    ring_pool.set_swa_valid_from(...) so the slot cannot retain a previous
    request's stale swa_valid_from."""
    reset_calls: list[tuple[list[int], list[int]]] = []

    class _FakeRingPool:
        def set_swa_valid_from(self, slots, valid_from):
            reset_calls.append((slots.tolist(), valid_from.tolist()))

    ring_pool = _FakeRingPool()
    worker = TpuBlockSpecWorker.__new__(TpuBlockSpecWorker)
    worker._target_worker = types.SimpleNamespace(
        model_runner=types.SimpleNamespace(
            attn_backend=types.SimpleNamespace(decoder_replay=True)
        )
    )
    worker._block_draft_worker = types.SimpleNamespace(swa_ring_pool=ring_pool)

    # First chunk of a newly admitted 20K prompt on slot 3 with a 4096-token prefix,
    # alongside a continuing chunk on slot 5 (encoder_swa_reset=False).
    batch = types.SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        prefix_lens=[4096, 8192],
        extend_lens=[1024, 1024],
        encoder_swa_reset=[True, False],
        decoder_fill_lens=[20000, 24000],
        req_pool_indices_cpu=torch.tensor([3, 5], dtype=torch.int64),
        reqs=[object(), object()],
        out_cache_loc=torch.zeros((2048,), dtype=torch.int32),
    )
    positions = torch.cat(
        [
            torch.arange(4096, 5120, dtype=torch.int64),
            torch.arange(8192, 9216, dtype=torch.int64),
        ]
    )
    with (
        tpu_envs.SGLANG_TPU_DSV41_DECODER_REPLAY_ROWS.override("prompt"),
        tpu_envs.SGLANG_TPU_DSV41_EXTEND_HOST_FAST.override(True),
    ):
        skipped = worker._try_skip_all_extend_ring_rows(
            batch, positions, ring_pool=ring_pool
        )
    assert skipped is not None
    assert torch.equal(skipped, torch.full((2048,), -1, dtype=torch.int32))
    # Must reset ONLY slot 3 to prefix_len 4096 (not slot 5).
    assert reset_calls == [([3], [4096])], reset_calls


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v"]))
