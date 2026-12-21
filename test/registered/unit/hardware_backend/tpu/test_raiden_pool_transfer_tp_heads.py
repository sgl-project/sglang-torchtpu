"""Per-head KV from a tensor-parallel prefill on the Raiden pool transfer
(P: TP -> D: TP or DP).

Each attention-TP rank of the prefill holds its heads' share of every per-head
KV page, so every rank sends its heads of every page to the decode ranks that
hold them, and a head several prefill ranks hold is dealt among them so that
each decode byte has exactly one writer.

The byte oracle fills every head of every token of a reference page with its
own bytes, builds each prefill rank's pages from it, applies the registered
spans as the reshard controller would (request-global destination bytes split
at the decode's pages, each span to the rank it names), and checks every
decode rank against the heads it should hold, built from the reference on its
own. The end-to-end tests run real RaidenPoolTransfer workers that exchange
their control messages over the in-memory bus of
test_raiden_pipeline_overlap.py, with a fake reshard store executing each
coordinated transfer byte for byte. No TPU or tpu-sync.
"""

import importlib.util
import pathlib
import threading
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.disaggregation.raiden import pool_transfer as pl
from sglang_tpu.disaggregation.raiden.host_pool import StagingAdmission
from sglang_tpu.disaggregation.raiden.pool_spans import head_runs, head_slice_spans

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _load(name, file):
    spec = importlib.util.spec_from_file_location(
        name, pathlib.Path(__file__).with_name(file)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


harness = _load("raiden_pipeline_overlap_harness", "test_raiden_pipeline_overlap.py")
pp_tp = _load("raiden_pool_transfer_pp_tp_test", "test_raiden_pool_transfer_pp_tp.py")

PREFILL, DECODE = DisaggregationMode.PREFILL, DisaggregationMode.DECODE
PAGE_TOKENS, PAGES, HEAD_DIM = 4, 16, 8
ROOM = 987654321
# kv_packing of a fused page: one head per 32-bit pack in bf16, two in fp8.
PACKING = {torch.bfloat16: 2, torch.float8_e4m3fn: 4}


def heads_of(rank, tp, total):
    """The global kv-heads attention-TP rank ``rank`` of ``tp`` holds."""
    per_rank, replicas = max(1, total // tp), max(1, tp // total)
    first = rank // replicas * per_rank
    return list(range(first, first + per_rank))


def reference(total, dtype, seed=0):
    """Every token's every head as its own random bytes:
    ``[PAGES, PAGE_TOKENS, total, head_bytes]`` uint8."""
    head_bytes = 2 * HEAD_DIM * torch.empty((), dtype=dtype).element_size()
    generator = torch.Generator().manual_seed(seed)
    return torch.randint(
        0,
        256,
        (PAGES, PAGE_TOKENS, total, head_bytes),
        dtype=torch.uint8,
        generator=generator,
    )


def fused_pages(ref, heads, dtype, rank4=False):
    """A rank's KV pages holding ``heads`` of ``ref``: a fused rank-5 tensor
    ``[PAGES, PAGE_TOKENS, heads / per-pack, packing, HEAD_DIM]``, or a
    head-major rank-4 one ``[PAGES, 2 * heads, HEAD_DIM, PAGE_TOKENS]``,
    whose page holds each head's K and V for every token contiguously."""
    picked = ref[:, :, heads]  # [PAGES, tokens, heads, head_bytes]
    if rank4:
        tensor = torch.zeros(PAGES, 2 * len(heads), HEAD_DIM, PAGE_TOKENS, dtype=dtype)
        view = tensor.view(torch.uint8).reshape(PAGES, len(heads), -1)
        view.copy_(picked.permute(0, 2, 1, 3).reshape(PAGES, len(heads), -1))
        return tensor
    packing = PACKING[dtype]
    packs = len(heads) * 2 // packing
    tensor = torch.zeros(PAGES, PAGE_TOKENS, packs, packing, HEAD_DIM, dtype=dtype)
    tensor.view(torch.uint8).reshape(PAGES, PAGE_TOKENS, -1).copy_(
        picked.reshape(PAGES, PAGE_TOKENS, -1)
    )
    return tensor


def page_bytes(tensor):
    return tensor.view(torch.uint8).reshape(tensor.shape[0], -1)


def apply(registrations, src_tensors, dst_tensors, src_pages, dst_pages):
    """Run every rank's registered spans as the controller would: offsets in
    the request-global destination bytes split at the decode's pages, each
    span to the decode rank it names (every rank without a name). Every byte
    of every destination page must be written exactly once."""
    for dst_rank, dst_tensor in enumerate(dst_tensors):
        dst = page_bytes(dst_tensor)
        written = torch.zeros(len(dst_pages), dst.shape[1], dtype=torch.int32)
        for src_rank, (entry,) in enumerate(registrations):
            assert entry.dst_space_version == 1
            assert entry.block_ids == src_pages
            assert entry.declared_bytes == sum(
                s.size_bytes * s.count for s in entry.spans
            )
            src = page_bytes(src_tensors[src_rank])
            for span in entry.spans:
                target = getattr(span, "dst_unit_ordinal", None)
                if target is not None and target != dst_rank:
                    continue
                for repeat in range(span.count):
                    at = span.src_offset_bytes + repeat * span.src_stride_bytes
                    to = span.dst_offset_bytes + repeat * span.dst_stride_bytes
                    block, to = divmod(to, dst.shape[1])
                    assert to + span.size_bytes <= dst.shape[1]
                    dst[dst_pages[block], to : to + span.size_bytes] = src[
                        src_pages[span.src_block_ordinal], at : at + span.size_bytes
                    ]
                    written[block, to : to + span.size_bytes] += 1
        assert (written == 1).all(), dst_rank


# (prefill attention TP, decode attention TP): fan-in, equal, fan-out, and the
# attention-DP decode (TP 1).
WIDTHS = [(8, 4), (8, 2), (8, 1), (8, 8), (4, 4), (4, 8), (2, 8), (1, 8)]


def whole_packs(src_tp, dst_tp, total, dtype):
    """Whether every rank's heads are whole fp8 packs (two heads each)."""
    per_pack = PACKING[dtype] // 2
    return all(len(heads_of(0, tp, total)) % per_pack == 0 for tp in (src_tp, dst_tp))


# Every width pair and head count, bf16 and fp8 fused pages, and bf16
# head-major pages (that pool holds no fp8).
ORACLE_CASES = [
    pytest.param(
        src_tp,
        dst_tp,
        total,
        dtype,
        rank4,
        id=f"tp{src_tp}-tp{dst_tp}-kv{total}-{name}",
    )
    for src_tp, dst_tp in WIDTHS
    for total in (8, 4, 2, 1)
    for dtype, rank4, name in (
        (torch.bfloat16, False, "bf16"),
        (torch.float8_e4m3fn, False, "fp8"),
        (torch.bfloat16, True, "head-major"),
    )
    if rank4 or whole_packs(src_tp, dst_tp, total, dtype)
]


@pytest.mark.parametrize("src_tp,dst_tp,total,dtype,rank4", ORACLE_CASES)
def test_every_decode_rank_holds_its_heads_once(src_tp, dst_tp, total, dtype, rank4):
    ref = reference(total, dtype)
    src = [
        fused_pages(ref, heads_of(r, src_tp, total), dtype, rank4)
        for r in range(src_tp)
    ]
    dst = [
        torch.zeros_like(fused_pages(ref, heads_of(r, dst_tp, total), dtype, rank4))
        for r in range(dst_tp)
    ]
    # Three request pages, scattered differently on each side.
    src_pages, dst_pages = [5, 2, 9], [7, 0, 3]
    registrations = [
        head_slice_spans(
            [dict(tag="fa.l0")],
            [src[rank]],
            src_pages,
            [],
            dst_tp,
            total,
            src_shard=(rank, src_tp) if src_tp > 1 else None,
        )
        for rank in range(src_tp)
    ]
    apply(registrations, src, dst, src_pages, dst_pages)
    for rank in range(dst_tp):
        expected = torch.zeros_like(dst[rank])
        whole = fused_pages(ref, heads_of(rank, dst_tp, total), dtype, rank4)
        for s, d in zip(src_pages, dst_pages):
            page_bytes(expected)[d] = page_bytes(whole)[s]
        assert torch.equal(page_bytes(dst[rank]), page_bytes(expected)), rank


def test_a_replicated_head_is_dealt_among_its_holders():
    """Two kv-heads at prefill TP8: ranks 0-3 hold head 0, ranks 4-7 head 1.
    A TP8 decode holds head 0 on ranks 0-3 and head 1 on ranks 4-7, and each
    decode rank takes its head from a different holder; a TP2 decode needs
    each head once, from the first holder, so six prefill ranks send nothing."""
    tp8 = {
        r: head_runs(src_tp=8, src_rank=r, dst_tp=8, total_kv_heads=2) for r in range(8)
    }
    assert {r: [run.dst_rank for run in runs] for r, runs in tp8.items()} == {
        r: [r] for r in range(8)
    }
    tp2 = {
        r: head_runs(src_tp=8, src_rank=r, dst_tp=2, total_kv_heads=2) for r in range(8)
    }
    assert {r for r, runs in tp2.items() if runs} == {0, 4}


def test_a_run_that_is_the_whole_row_moves_as_one_span_per_page():
    """A rank whose row is exactly the run it sends (one bf16 head per rank on
    both sides) declares one whole-page span per page, not one per token: the
    controller expands every repeat when it checks coverage."""
    ref = reference(2, torch.bfloat16)
    pages = [5, 2, 9]
    (entry,) = head_slice_spans(
        [dict(tag="fa.l0")],
        [fused_pages(ref, heads_of(3, 8, 2), torch.bfloat16)],
        pages,
        [],
        8,
        2,
        src_shard=(3, 8),
    )
    page = PAGE_TOKENS * 2 * HEAD_DIM * 2
    assert [(s.count, s.size_bytes, s.dst_offset_bytes) for s in entry.spans] == [
        (1, page, index * page) for index in range(len(pages))
    ]
    # Fan-in sends part of each destination row, so it still repeats per token.
    (entry,) = head_slice_spans(
        [dict(tag="fa.l0")],
        [fused_pages(ref, heads_of(0, 8, 8), torch.bfloat16)],
        pages,
        [],
        2,
        8,
        src_shard=(0, 8),
    )
    assert {s.count for s in entry.spans} == {PAGE_TOKENS}


def test_fan_in_concatenates_the_ranks_heads():
    """Eight heads from TP8 into TP2: decode rank 1 takes one head from each of
    prefill ranks 4-7, at its local heads 0-3."""
    runs = {
        r: head_runs(src_tp=8, src_rank=r, dst_tp=2, total_kv_heads=8) for r in range(8)
    }
    assert [runs[r] for r in range(4, 8)] == [[(1, 0, r - 4, 1)] for r in range(4, 8)]


def test_uneven_heads_are_refused():
    with pytest.raises(ValueError, match="do not shard evenly"):
        head_runs(src_tp=4, src_rank=0, dst_tp=8, total_kv_heads=6)


def test_a_split_fp8_pack_is_refused():
    """fp8 packs two heads into each 32-bit word; a prefill rank holding one
    head would have to send half a pack."""
    ref = reference(8, torch.float8_e4m3fn)
    tensor = fused_pages(ref, [0, 1], torch.float8_e4m3fn)
    with pytest.raises(ValueError, match="Partial FP8"):
        head_slice_spans([dict(tag="fa.l0")], [tensor], [1], [], 8, 8, src_shard=(0, 4))


def test_a_draft_pool_needs_its_head_count_from_a_sharded_producer():
    ref = reference(8, torch.bfloat16)
    tensor = fused_pages(ref, [0, 1], torch.bfloat16)
    with pytest.raises(ValueError, match="draft model's kv-head count"):
        head_slice_spans(
            [dict(tag="draft.fa.l0")], [tensor], [1], [], 2, 8, src_shard=(0, 4)
        )
    (entry,) = head_slice_spans(
        [dict(tag="draft.fa.l0")],
        [tensor],
        [1],
        [],
        2,
        8,
        draft_total_kv_heads=8,
        src_shard=(0, 4),
    )
    assert {span.dst_unit_ordinal for span in entry.spans} == {0}


def test_a_page_row_that_does_not_match_the_rank_s_heads_is_refused():
    ref = reference(8, torch.bfloat16)
    tensor = fused_pages(ref, [0, 1, 2, 3], torch.bfloat16)  # 4 heads, not 2
    with pytest.raises(ValueError, match="does not hold"):
        head_slice_spans([dict(tag="fa.l0")], [tensor], [1], [], 2, 8, src_shard=(0, 4))


# ----- end to end: real workers, a fake reshard store --------------------------


LAYERS = [0, 1]


def make(w, mode, rank, tp, total, dtype):
    """A RaidenPoolTransfer of per-head KV only, built like __init__ would:
    attention-TP rank ``rank`` of ``tp`` on the prefill or the decode."""
    producer = mode == PREFILL
    t = object.__new__(pl.RaidenPoolTransfer)
    mgr = harness.Manager(mode, 0, 1, w.bus, f"{'p' if producer else 'd'}{rank}")
    mgr.attn_tp_size, mgr.attn_tp_rank = tp, rank
    mgr.kv_args = SimpleNamespace(total_kv_head_num=total, page_size=PAGE_TOKENS)
    heads = heads_of(rank, tp, total)
    full = [
        fused_pages(w.refs[layer], heads, dtype)
        if producer
        else torch.zeros_like(fused_pages(w.refs[layer], heads, dtype))
        for layer in LAYERS
    ]
    t.groups = SimpleNamespace(
        full=full,
        swa=[],
        full_layer_ids=LAYERS,
        swa_layer_ids=[],
        num_draft_full=0,
        num_hidden_full=0,
        target_seq_along_lane=False,
        draft_seq_along_lane=None,
        num_draft_swa=0,
    )
    t.manager, t.producer, t.lock = mgr, producer, threading.RLock()
    t.pools = pl.pool_manifest(t.groups, tp)
    t._check_pools(None)
    t.tensors = list(t.groups.full)
    t.rank, t.workers = rank, tp
    t._split_among_ranks()
    assert t.head_shard == ((rank, tp) if producer and tp > 1 else None)
    assert t.stripe is None
    t.client_type = w.client_type
    t._init_overlap_state()
    t.executor = harness.SyncExecutor()
    t.hbm_mem_type = 2
    t.sent, t.replies, t.release_requests, t.receives = {}, {}, {}, {}
    t.cleared, t.done_send, t.done_recv, t.failed, t.retired = (set() for _ in range(5))
    t.controller = "pkv" if producer else "dkv"

    def fields(replica):
        return dict(
            job_name="sglang",
            job_replica_id=t.controller,
            data_name="prefill" if producer else "decode",
            data_replica_idx=replica,
        )

    t.unit_fields = fields(rank)
    t.unit = SimpleNamespace(**t.unit_fields)
    t.client = w.client_type(t.controller)
    t.dst_units = [
        SimpleNamespace(**fields(r)) for r in ([rank] if producer else range(tp))
    ]
    t.max_blocks = PAGES
    t.admission = StagingAdmission(4 * PAGES, 4)
    t.engine = harness.Engine()
    t.side = None
    w.kv.add(t.unit, dict(zip((p["tag"] for p in t.pools), t.tensors)), t.engine)
    return t


def make_world(src_tp, dst_tp, total, dtype):
    w = SimpleNamespace(bus={"queue": []}, kv=pp_tp.TpStore())
    # Both engines' units live in one store, found by either controller.
    pp_tp.TpStore.stores = dict(pkv=w.kv, dkv=w.kv)
    w.refs = {layer: reference(total, dtype, seed=layer) for layer in LAYERS}
    w.client_type = lambda address: w.kv.client()
    w.prefill = [make(w, PREFILL, r, src_tp, total, dtype) for r in range(src_tp)]
    w.decode = [make(w, DECODE, r, dst_tp, total, dtype) for r in range(dst_tp)]
    actors = {t.manager.bus[pp_tp._endpoint(t)]: t for t in (*w.prefill, *w.decode)}

    def pump():
        while w.bus["queue"]:
            name, frames = w.bus["queue"].pop(0)
            actors[name].on_message(frames)

    w.pump = pump
    # As the bootstrap lists a tensor-parallel prefill for a pipeline-transfer
    # decode (RaidenKVManager._resolve_rank_mapping): every rank, pp_rank 0.
    w.infos = [
        dict(pp_rank=0, rank_ip=t.manager.local_ip, rank_port=t.manager.rank_port)
        for t in w.prefill
    ]
    return w


def run_request(w, src_pages, dst_pages):
    for t in w.decode:
        t.register_decode(ROOM, list(dst_pages), [], None, w.infos)
    w.pump()
    for t in w.prefill:
        with t.manager._state_lock:
            t.manager._prefill.send_blocks[ROOM] = list(src_pages)
        assert t.finalize_send(ROOM, None)
    w.pump()
    for _ in range(3):
        for t in w.decode:
            t.maybe_start_pull(ROOM)
        for t in (*w.prefill, *w.decode):
            harness.poll(t)
        w.pump()


@pytest.mark.parametrize(
    "src_tp,dst_tp,total,dtype",
    [
        (8, 4, 8, torch.bfloat16),
        (8, 1, 8, torch.bfloat16),
        (4, 8, 8, torch.bfloat16),
        (8, 8, 4, torch.bfloat16),
        (8, 2, 2, torch.bfloat16),
        (4, 2, 8, torch.float8_e4m3fn),
    ],
)
def test_a_tensor_parallel_prefill_feeds_every_decode_rank(
    src_tp, dst_tp, total, dtype
):
    w = make_world(src_tp, dst_tp, total, dtype)
    src_pages, dst_pages = [3, 11, 6], [9, 1, 14]
    run_request(w, src_pages, dst_pages)

    for rank, t in enumerate(w.decode):
        for layer, landed in zip(LAYERS, t.tensors):
            whole = fused_pages(w.refs[layer], heads_of(rank, dst_tp, total), dtype)
            expected = torch.zeros_like(landed)
            for s, d in zip(src_pages, dst_pages):
                page_bytes(expected)[d] = page_bytes(whole)[s]
            assert torch.equal(page_bytes(landed), page_bytes(expected)), (rank, layer)
        assert str(ROOM) in t.manager._completed_recv

    # A rank dealt no head registers nothing, and only what a rank registered
    # is completed.
    senders = {
        r
        for r in range(src_tp)
        if head_runs(src_tp=src_tp, src_rank=r, dst_tp=dst_tp, total_kv_heads=total)
    }
    registered = w.kv.registered[str(ROOM)]
    for r in range(src_tp):
        block_ids, entries = registered[("pkv", r)]
        if r in senders:
            assert block_ids == src_pages and len(entries) == len(LAYERS)
        else:
            assert (block_ids, entries) == ([], [])
    assert {rank for _, rank in w.kv.completed} == senders
    for t in w.prefill:
        assert str(ROOM) in t.manager._completed_send and not t.active(ROOM)
    assert not any(t.manager._failed for t in (*w.prefill, *w.decode))


def test_a_prefill_rank_holding_half_an_fp8_pack_is_refused_at_startup():
    """Two kv-heads at TP8 leave each rank one head, half of an fp8 pack: no
    request could move it, so the prefill refuses to start."""
    t = object.__new__(pl.RaidenPoolTransfer)
    t.producer = True
    t.manager = SimpleNamespace(
        attn_tp_size=8,
        attn_tp_rank=0,
        pp_size=1,
        kv_args=SimpleNamespace(total_kv_head_num=2),
    )
    t.rank, t.workers = 0, 8
    t.pools = [dict(tag="fa.l0")]
    t.tensors = [
        torch.zeros(PAGES, PAGE_TOKENS, 1, 4, HEAD_DIM, dtype=torch.float8_e4m3fn)
    ]
    with pytest.raises(NotImplementedError, match="bf16 KV cache"):
        t._split_among_ranks()
    t.tensors = [torch.zeros(PAGES, PAGE_TOKENS, 1, 2, HEAD_DIM, dtype=torch.bfloat16)]
    t._split_among_ranks()
    assert t.head_shard == (0, 8)


@pytest.mark.parametrize(
    "env", ["SGLANG_RAIDEN_PIPELINE_STAGE_PARTS", "SGLANG_RAIDEN_PIPELINE_EARLY_CLOSE"]
)
def test_stage_overlap_modes_are_refused_on_a_head_sharded_prefill(monkeypatch, env):
    monkeypatch.setenv(env, "1")
    t = object.__new__(pl.RaidenPoolTransfer)
    t.producer, t.head_shard = True, (0, 8)
    with pytest.raises(ValueError, match=env.removeprefix("SGLANG_RAIDEN_PIPELINE_")):
        t._init_overlap_state()


def run_request_with_early_part(w, src_pages, dst_pages, split):
    """Offers src_pages[:split] as an early part from every prefill rank, then
    closes with all pages; returns the early transfers the decode registered."""
    for t in w.decode:
        t.register_decode(ROOM, list(dst_pages), [], None, w.infos)
    w.pump()
    for t in w.prefill:
        t.early_parts, t.part_min_pages = True, 1
        with t.manager._state_lock:
            t.manager._prefill.send_blocks[ROOM] = list(src_pages[:split])
        t.offer_part(ROOM, 0, list(src_pages[:split]))
    w.pump()
    for _ in range(3):
        for t in w.decode:
            t.maybe_start_pull(ROOM)
        w.pump()
    early = sorted({r for r in w.kv.registered if r != str(ROOM)})
    for t in w.prefill:
        with t.manager._state_lock:
            t.manager._prefill.send_blocks[ROOM] = list(src_pages)
        assert t.finalize_send(ROOM, None)
    w.pump()
    for _ in range(4):
        for t in w.decode:
            t.maybe_start_pull(ROOM)
        for t in (*w.prefill, *w.decode):
            harness.poll(t)
        w.pump()
    return early


@pytest.mark.parametrize(
    "src_tp,dst_tp,total",
    [(8, 8, 2), (8, 1, 2), (8, 1, 4), (8, 1, 8), (8, 4, 8)],
)
def test_an_early_part_from_a_tensor_parallel_prefill_lands_byte_exact(
    src_tp, dst_tp, total
):
    """Pages a head-sharded prefill sends before it finishes, then the rest in
    the closing transfer, land on every decode rank as one transfer would."""
    dtype = torch.bfloat16
    w = make_world(src_tp, dst_tp, total, dtype)
    src_pages, dst_pages = [3, 11, 6, 9, 2, 14], [9, 1, 14, 4, 7, 0]
    assert run_request_with_early_part(w, src_pages, dst_pages, split=4)
    for rank, t in enumerate(w.decode):
        for layer, landed in zip(LAYERS, t.tensors):
            whole = fused_pages(w.refs[layer], heads_of(rank, dst_tp, total), dtype)
            expected = torch.zeros_like(landed)
            for s, d in zip(src_pages, dst_pages):
                page_bytes(expected)[d] = page_bytes(whole)[s]
            assert torch.equal(page_bytes(landed), page_bytes(expected)), (rank, layer)
        assert str(ROOM) in t.manager._completed_recv
    assert not any(t.manager._failed for t in (*w.prefill, *w.decode))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))
