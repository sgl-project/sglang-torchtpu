"""Head-major KV pages (rank-4 RPA-seq, SEQ_ALONG_LANE) crossing a Raiden
pipeline transfer.

Applies the spans head_slice_spans emits to per-rank destination pages, byte
for byte, and checks every rank ends up with exactly the kv-heads it owns.
SEQ_ALONG_LANE cases use real TpuSeqAlongLaneKVPool buffers built on CPU.
"""

import sys
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest
import torch

from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.disaggregation.raiden import common as raiden_common
from sglang_tpu.disaggregation.raiden import pool_side_engine
from sglang_tpu.disaggregation.raiden import pool_transfer as pl
from sglang_tpu.disaggregation.raiden.pool_spans import (
    head_slice_spans,
    part_spans,
    seq_along_lane_head_run_bytes,
    splits_head_packs,
)
from sglang_tpu.experimental.speculative import pd_hidden_pool
from sglang_tpu.kv_pool import TpuFusedMHATokenToKVPool, TpuSeqAlongLaneKVPool

register_cpu_ci(est_time=12, suite="base-a-test-cpu")


def _groups(full, swa, full_ids, swa_ids):
    return SimpleNamespace(
        full=full,
        swa=swa,
        full_layer_ids=full_ids,
        swa_layer_ids=swa_ids,
        num_draft_full=0,
        num_hidden_full=0,
        target_seq_along_lane=False,
        draft_seq_along_lane=None,
        num_draft_swa=0,
    )


def _apply(spans, src_pages, dst_pages_per_rank):
    """Copy span bytes from source pages into each rank's flat destination space."""
    for span in spans.spans:
        src = src_pages[span.src_block_ordinal]
        dst = dst_pages_per_rank[span.dst_unit_ordinal]
        for i in range(span.count):
            s = span.src_offset_bytes + i * span.src_stride_bytes
            d = span.dst_offset_bytes + i * span.dst_stride_bytes
            dst[d : d + span.size_bytes] = src[s : s + span.size_bytes]


@pytest.mark.parametrize(
    "total_kv_heads,dst_tp,dtype",
    [
        (16, 16, torch.bfloat16),  # one head per rank
        (16, 8, torch.bfloat16),  # two heads per rank
        (8, 16, torch.bfloat16),  # each head replicated on two ranks
        (16, 16, torch.float8_e4m3fn),
    ],
)
def test_rank4_head_slices_land_on_owning_rank(total_kv_heads, dst_tp, dtype):
    head_dim, page = 128, 512
    src = torch.zeros((6, 2 * total_kv_heads, head_dim, page), dtype=dtype)
    swa_src = torch.zeros((4, 2 * total_kv_heads, head_dim, page), dtype=dtype)
    pools = pl.pool_manifest(_groups([src], [swa_src], [1], [2]))
    full_ids, swa_ids = [4, 0, 2], [1, 3]
    spans = head_slice_spans(
        pools, [src, swa_src], full_ids, swa_ids, dst_tp, total_kv_heads
    )
    rng = np.random.default_rng(0)
    heads_per_rank = max(1, total_kv_heads // dst_tp)
    replication = max(1, dst_tp // total_kv_heads)
    run = 2 * head_dim * page * src.element_size()
    for pool_spans, block_ids in zip(spans, (full_ids, swa_ids)):
        n = len(block_ids)
        pages = rng.integers(
            0, 255, size=(n, 2 * total_kv_heads * run // 2), dtype=np.uint8
        )
        dst_page_bytes = heads_per_rank * run
        dst = [np.zeros(n * dst_page_bytes, dtype=np.uint8) for _ in range(dst_tp)]
        # Every rank receives its heads, so replicated heads count once per rank.
        assert pool_spans.declared_bytes == n * dst_tp * dst_page_bytes
        _apply(pool_spans, pages, dst)
        for rank in range(dst_tp):
            first_head = rank // replication * heads_per_rank
            for index in range(n):
                want = pages[index][
                    first_head * run : (first_head + heads_per_rank) * run
                ]
                got = dst[rank][index * dst_page_bytes : (index + 1) * dst_page_bytes]
                assert np.array_equal(got, want), (rank, index)


def test_rank4_fingerprint_ignores_per_rank_heads():
    """A PP producer holds every kv-head and a TP consumer a slice of them; the
    pools must still match, or the controller rejects the transfer."""
    getter = lambda t: ((3, 2, 1, 0), ((16, 128),), 16)  # noqa: E731
    prefill = torch.zeros((5, 32, 128, 512), dtype=torch.bfloat16)
    decode = torch.zeros((7, 2, 128, 512), dtype=torch.bfloat16)
    p_pools = pl.pool_manifest(_groups([prefill], [], [5], []))
    d_pools = pl.pool_manifest(_groups([decode], [], [5], []))
    assert pl.layout_fingerprint(
        p_pools, [prefill], getter, ships_pd_hidden=False
    ) == pl.layout_fingerprint(d_pools, [decode], getter, ships_pd_hidden=False)


def test_unsupported_or_mixed_kv_layouts_are_rejected():
    fused = torch.zeros((4, 512, 16, 2, 128), dtype=torch.bfloat16)
    seq = torch.zeros((4, 32, 128, 512), dtype=torch.bfloat16)
    with pytest.raises(ValueError, match="share one page layout"):
        pl.pool_manifest(_groups([fused], [seq], [1], [0]))
    with pytest.raises(ValueError, match="rank-5 fused or rank-4"):
        pl.pool_manifest(_groups([torch.zeros((4, 8, 8))], [], [1], []))


# Muse Spark: 16 KV heads, 128-wide heads, 256-token pages.
HEADS, HEAD_DIM, PAGE = 16, 128, 256
LAYERS = 2


def _head_dim_without_tpu(*, head_dim, kv_packing):
    # The pool asks Pallas for the sublane count, which needs a TPU; tpu7x has 8.
    tile = 8 * kv_packing
    return -(-head_dim // tile) * tile


def _pool(pool_cls, *, heads: int, dtype: torch.dtype, pages: int):
    with patch("sglang_tpu.kv_pool._seq_along_lane_head_dim", _head_dim_without_tpu):
        return pool_cls(
            size=pages * PAGE,
            page_size=PAGE,
            dtype=dtype,
            head_num=heads,
            head_dim=HEAD_DIM,
            layer_num=LAYERS,
            device="cpu",
            enable_memory_saver=False,
        )


def _sal_swa_pool(*, heads: int, swa_ids, full_ids, swa_pages: int):
    with patch("sglang_tpu.kv_pool._seq_along_lane_head_dim", _head_dim_without_tpu):
        return SWAKVPool(
            size=6 * PAGE,
            size_swa=swa_pages * PAGE,
            page_size=PAGE,
            dtype=torch.float8_e4m3fn,
            head_num=heads,
            head_dim=HEAD_DIM,
            swa_attention_layer_ids=swa_ids,
            full_attention_layer_ids=full_ids,
            device="cpu",
            token_to_kv_pool_class=TpuSeqAlongLaneKVPool,
        )


def _page_bytes(tensor: torch.Tensor) -> np.ndarray:
    """[num_blocks, page bytes] uint8 view sharing the tensor's storage."""
    return tensor.view(torch.uint8).reshape(tensor.shape[0], -1).numpy()


def _randomize(tensor: torch.Tensor, seed: int) -> None:
    rng = np.random.default_rng(seed)
    view = _page_bytes(tensor)
    view[...] = rng.integers(0, 256, size=view.shape, dtype=np.uint8)


def _land(pool_spans, src: torch.Tensor, consumers: list[torch.Tensor], dst_blocks):
    """Run one transfer of src's pages into each rank's consumer pages."""
    page_bytes = _page_bytes(consumers[0]).shape[1]
    n = len(pool_spans.block_ids)
    flat = [np.zeros(n * page_bytes, dtype=np.uint8) for _ in consumers]
    src_pages = _page_bytes(src)
    for span in pool_spans.spans:
        page = src_pages[pool_spans.block_ids[span.src_block_ordinal]]
        dst = flat[span.dst_unit_ordinal]
        for i in range(span.count):
            s = span.src_offset_bytes + i * span.src_stride_bytes
            d = span.dst_offset_bytes + i * span.dst_stride_bytes
            dst[d : d + span.size_bytes] = page[s : s + span.size_bytes]
    for consumer, staged in zip(consumers, flat):
        _page_bytes(consumer)[dst_blocks] = staged.reshape(n, page_bytes)


def _consumers(dst_tp: int, dtype: torch.dtype, pages: int) -> list[torch.Tensor]:
    return [
        _pool(
            TpuSeqAlongLaneKVPool, heads=HEADS // dst_tp, dtype=dtype, pages=pages
        ).get_fused_kv_buffer(0)
        for _ in range(dst_tp)
    ]


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("dst_tp", [2, 4, 8])
def test_sal_each_rank_gets_its_heads_of_every_page(dst_tp, dtype):
    producer = _pool(TpuSeqAlongLaneKVPool, heads=HEADS, dtype=dtype, pages=6)
    groups = raiden_common.get_raiden_kv_caches(producer)
    assert groups.target_seq_along_lane and groups.draft_seq_along_lane is None
    src = groups.full[0]
    _randomize(src, seed=dst_tp)
    pools = pl.pool_manifest(groups)
    assert all(pool["seq_along_lane"] for pool in pools)
    src_blocks, dst_blocks = [4, 1, 3], [2, 5, 1]
    # A pipeline stage (attention TP 1) feeding a TP decode.
    (pool_spans, _) = part_spans(
        pools, groups.full, src_blocks, [], dst_tp, HEADS, with_swa=True
    )
    # One contiguous run per page and destination rank.
    assert len(pool_spans.spans) == dst_tp * len(src_blocks)
    assert all(span.count == 1 for span in pool_spans.spans)
    consumers = _consumers(dst_tp, dtype, pages=6)
    _land(pool_spans, src, consumers, dst_blocks)
    per_rank = HEADS // dst_tp
    for rank, consumer in enumerate(consumers):
        rows = slice(2 * rank * per_rank, 2 * (rank + 1) * per_rank)
        for s, d in zip(src_blocks, dst_blocks):
            want = src[s, rows].view(torch.uint8)
            assert torch.equal(consumer[d].view(torch.uint8), want), (rank, s)


def test_sal_tensor_parallel_producer_sends_its_heads():
    """A TP2 prefill's ranks each send their 8 heads to the TP8 ranks holding them."""
    src_tp, dst_tp = 2, 8
    dtype = torch.float8_e4m3fn
    full = _pool(TpuSeqAlongLaneKVPool, heads=HEADS, dtype=dtype, pages=4)
    whole = full.get_fused_kv_buffer(0)
    _randomize(whole, seed=3)
    consumers = _consumers(dst_tp, dtype, pages=4)
    src_blocks, dst_blocks = [3, 0], [1, 2]
    per_src = HEADS // src_tp
    for src_rank in range(src_tp):
        shard = _pool(TpuSeqAlongLaneKVPool, heads=per_src, dtype=dtype, pages=4)
        groups = raiden_common.get_raiden_kv_caches(shard)
        rows = slice(2 * src_rank * per_src, 2 * (src_rank + 1) * per_src)
        groups.full[0].copy_(whole[:, rows])
        pools = pl.pool_manifest(groups, src_tp)
        assert not splits_head_packs(pools[0], groups.full[0], HEADS, src_tp)
        (pool_spans, _) = head_slice_spans(
            pools,
            groups.full,
            src_blocks,
            [],
            dst_tp,
            HEADS,
            src_shard=(src_rank, src_tp),
        )
        assert {s.dst_unit_ordinal for s in pool_spans.spans} == set(
            range(src_rank * 4, src_rank * 4 + 4)
        )
        mine = [consumers[r] for r in range(dst_tp)]
        staged = [c.clone() for c in mine]
        _land(pool_spans, groups.full[0], staged, dst_blocks)
        for r in range(src_rank * 4, src_rank * 4 + 4):
            consumers[r].copy_(staged[r])
    for rank, consumer in enumerate(consumers):
        rows = slice(2 * rank * 2, 2 * rank * 2 + 4)
        for s, d in zip(src_blocks, dst_blocks):
            want = whole[s, rows].view(torch.uint8)
            assert torch.equal(consumer[d].view(torch.uint8), want), (rank, s)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_sal_head_run_matches_the_pool_strides(dtype):
    buf = _pool(TpuSeqAlongLaneKVPool, heads=HEADS, dtype=dtype, pages=2)
    buf = buf.get_fused_kv_buffer(0)
    run = seq_along_lane_head_run_bytes(buf)
    assert run == 2 * buf.stride(1) * buf.element_size()
    assert HEADS * run == buf.stride(0) * buf.element_size()


def test_sal_window_pages_are_sliced_on_the_side_engine():
    """Muse's hybrid pool: the SWA layers ride the second engine, sliced the same."""
    dst_tp = 8
    producer = _sal_swa_pool(heads=HEADS, swa_ids=[0], full_ids=[1], swa_pages=3)
    groups = raiden_common.get_raiden_kv_caches(producer)
    assert groups.target_seq_along_lane
    pools = pl.pool_manifest(groups)
    assert [p["tag"] for p in pools] == ["fa.l1", "swa.l0"]
    _, side_pools = pool_side_engine.split_manifest(pools)
    src = groups.swa[0]
    _randomize(src, seed=7)
    window_blocks, dst_blocks = [2, 1], [0, 2]
    (swa_spans,) = part_spans(
        side_pools, groups.swa, [], window_blocks, dst_tp, HEADS, with_swa=True
    )
    assert swa_spans.tag == "swa.l0"
    consumers = [
        _sal_swa_pool(
            heads=HEADS // dst_tp, swa_ids=[0], full_ids=[1], swa_pages=3
        ).swa_kv_pool.get_fused_kv_buffer(0)
        for _ in range(dst_tp)
    ]
    _land(swa_spans, src, consumers, dst_blocks)
    for rank, consumer in enumerate(consumers):
        rows = slice(4 * rank, 4 * rank + 4)
        for s, d in zip(window_blocks, dst_blocks):
            want = src[s, rows].view(torch.uint8)
            assert torch.equal(consumer[d].view(torch.uint8), want), rank


def test_sal_fingerprint_names_the_layout_and_ignores_per_rank_heads():
    getter = lambda t: ((4, 3, 2, 1, 0), ((8, 128),), 8)  # noqa: E731

    def fingerprint(pool_cls, heads):
        dev = _pool(pool_cls, heads=heads, dtype=torch.float8_e4m3fn, pages=2)
        groups = raiden_common.get_raiden_kv_caches(dev)
        return pl.layout_fingerprint(
            pl.pool_manifest(groups), groups.full, getter, ships_pd_hidden=False
        )

    prefill = fingerprint(TpuSeqAlongLaneKVPool, HEADS)
    assert prefill == fingerprint(TpuSeqAlongLaneKVPool, 2)
    assert prefill != fingerprint(TpuFusedMHATokenToKVPool, HEADS)
    # The same tensors read as fused pages must not fingerprint alike.
    sal = _pool(TpuSeqAlongLaneKVPool, heads=HEADS, dtype=torch.bfloat16, pages=2)
    groups = raiden_common.get_raiden_kv_caches(sal)
    pools = pl.pool_manifest(groups)
    fused = [{k: v for k, v in p.items() if k != "seq_along_lane"} for p in pools]
    assert pl.layout_fingerprint(
        pools, groups.full, getter, ships_pd_hidden=False
    ) != pl.layout_fingerprint(fused, groups.full, getter, ships_pd_hidden=False)


def test_sal_producer_missing_heads_is_refused():
    dev = _pool(TpuSeqAlongLaneKVPool, heads=8, dtype=torch.bfloat16, pages=2)
    groups = raiden_common.get_raiden_kv_caches(dev)
    with pytest.raises(ValueError, match="does not hold 16 of 16 kv-heads"):
        head_slice_spans(pl.pool_manifest(groups), groups.full, [0], [], 8, HEADS)


def test_sal_target_with_fused_bf16_draft_transfers_and_fingerprints():
    """Muse PP8 -> TP8 with DFlash2: FP8 SEQ_ALONG_LANE target paired with BF16
    fused SWA draft (8 total draft heads -> 1 head per TP8 decode rank)."""
    dst_tp = 8
    draft_heads = 8
    getter = lambda t: ((4, 3, 2, 1, 0), ((8, 128),), t.element_size() * 8)  # noqa: E731

    target_stage0 = _sal_swa_pool(heads=HEADS, swa_ids=[0], full_ids=[1], swa_pages=3)
    target_stage7 = _sal_swa_pool(heads=HEADS, swa_ids=[58], full_ids=[59], swa_pages=3)
    draft_stage7 = _pool(
        TpuFusedMHATokenToKVPool, heads=draft_heads, dtype=torch.bfloat16, pages=3
    )
    # Build an all-SWA draft pool matching windowed_draft.py.
    draft_stage7_swa = SWAKVPool(
        size=draft_stage7.size,
        size_swa=draft_stage7.size,
        swa_attention_layer_ids=[0, 1],
        full_attention_layer_ids=[],
        token_to_kv_pool_class=TpuFusedMHATokenToKVPool,
        dtype=torch.bfloat16,
        head_num=draft_heads,
        head_dim=HEAD_DIM,
        page_size=PAGE,
        device="cpu",
        enable_memory_saver=False,
    )
    target_decode = _sal_swa_pool(
        heads=HEADS // dst_tp, swa_ids=[0, 58], full_ids=[1, 59], swa_pages=3
    )
    draft_decode_swa = SWAKVPool(
        size=draft_stage7.size,
        size_swa=draft_stage7.size,
        swa_attention_layer_ids=[0, 1],
        full_attention_layer_ids=[],
        token_to_kv_pool_class=TpuFusedMHATokenToKVPool,
        dtype=torch.bfloat16,
        head_num=draft_heads // dst_tp,
        head_dim=HEAD_DIM,
        page_size=PAGE,
        device="cpu",
        enable_memory_saver=False,
    )
    with patch.object(pd_hidden_pool, "_pd_hidden_pool", None):
        g_stage0 = raiden_common.get_raiden_kv_caches(target_stage0)
        g_stage7 = raiden_common.get_raiden_kv_caches(
            target_stage7, draft_pool=draft_stage7_swa
        )
        g_decode = raiden_common.get_raiden_kv_caches(
            target_decode, draft_pool=draft_decode_swa
        )
    assert g_stage7.target_seq_along_lane is True
    assert g_stage7.draft_seq_along_lane is False
    p_stage0 = pl.pool_manifest(g_stage0)
    p_stage7 = pl.pool_manifest(g_stage7)
    p_decode = pl.pool_manifest(g_decode)
    assert [(p["tag"], bool(p.get("seq_along_lane", False))) for p in p_stage7] == [
        ("fa.l59", True),
        ("swa.l58", True),
        ("draft.swa.l0", False),
        ("draft.swa.l1", False),
    ]
    # Stages without the draft (0..6), the last stage (7), and TP8 decode must
    # share one layout fingerprint so the controller accepts every stage.
    fp0 = pl.layout_fingerprint(
        p_stage0, [*g_stage0.full, *g_stage0.swa], getter, ships_pd_hidden=False
    )
    fp7 = pl.layout_fingerprint(
        p_stage7, [*g_stage7.full, *g_stage7.swa], getter, ships_pd_hidden=False
    )
    fpd = pl.layout_fingerprint(
        p_decode, [*g_decode.full, *g_decode.swa], getter, ships_pd_hidden=False
    )
    assert fp0 == fp7 == fpd

    # Verify head slicing for the BF16 fused draft SWA layers on the side engine.
    _, side_pools = pool_side_engine.split_manifest(p_stage7)
    for buf in g_stage7.swa:
        _randomize(buf, seed=11)
    assert not any(
        splits_head_packs(
            pool,
            buf,
            HEADS if not pool["tag"].startswith("draft.") else draft_heads,
            dst_tp,
        )
        for pool, buf in zip(side_pools, g_stage7.swa)
    )
    window_blocks, dst_blocks = [2, 1], [0, 2]
    spans = part_spans(
        side_pools,
        g_stage7.swa,
        [],
        window_blocks,
        dst_tp,
        HEADS,
        draft_swa_total_kv_heads=draft_heads,
        with_swa=True,
    )
    draft_l0_spans = [s for s in spans if s.tag == "draft.swa.l0"][0]
    consumers = [
        _pool(
            TpuFusedMHATokenToKVPool,
            heads=draft_heads // dst_tp,
            dtype=torch.bfloat16,
            pages=3,
        ).get_fused_kv_buffer(0)
        for _ in range(dst_tp)
    ]
    src_draft_l0 = g_stage7.swa[1]
    _land(draft_l0_spans, src_draft_l0, consumers, dst_blocks)
    for rank, consumer in enumerate(consumers):
        for s, d in zip(window_blocks, dst_blocks):
            want = src_draft_l0[s, :, rank : rank + 1].view(torch.uint8)
            assert torch.equal(consumer[d].view(torch.uint8), want), (rank, s)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
