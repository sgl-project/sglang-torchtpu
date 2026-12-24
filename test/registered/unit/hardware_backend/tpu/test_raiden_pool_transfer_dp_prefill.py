"""An attention-DP prefill on the Raiden pool transfer (P: DP -> D: TP or DP).

Each attention-DP rank of the prefill serves its own requests and holds their
KV whole (attention TP 1), so it is a producer of its own: it hosts its own
reshard controller, and a decode hears, for each request, only the DP rank
that served it (the common rank mapping, by the request's prefill DP rank).
Every decode rank takes its heads of per-head KV, or every page whole, and
its heads' share of each linear-attention state row.

The DP ranks hold different bytes and each has its own fake reshard store, so
a decode that asked the wrong rank, or coordinated at the wrong controller,
finds no registration ("Missing producer") or lands the wrong bytes. The
workers exchange their real control messages over the in-memory bus of
test_raiden_pipeline_overlap.py. No TPU or tpu-sync.
"""

import importlib.util
import pathlib
import threading
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.disaggregation.raiden import pool_side_engine as ps
from sglang_tpu.disaggregation.raiden import pool_transfer as pl
from sglang_tpu.disaggregation.raiden.host_pool import StagingAdmission
from sglang_tpu.disaggregation.raiden.pool_spans import head_runs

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
heads = _load(
    "raiden_pool_transfer_tp_heads_test", "test_raiden_pool_transfer_tp_heads.py"
)
tp_test = pp_tp.tp_test

PREFILL, DECODE = DisaggregationMode.PREFILL, DisaggregationMode.DECODE
LAYERS = heads.LAYERS
PAGES = heads.PAGES
# Two requests per DP rank, each with its own pages on both sides.
SRC_PAGES = [[3, 11, 6], [0, 7, 15]]
DST_PAGES = [[9, 1, 14], [2, 12, 5], [4, 8, 13], [10, 6, 0]]


def room_of(dp_rank, k):
    return 1000 + 10 * dp_rank + k


def make_worker(w, mode, *, rank, tp, total, dtype, dp_rank=None):
    """Per-head KV only: attention-TP rank ``rank`` of ``tp`` of attention-DP
    rank ``dp_rank`` of the prefill, whose pages hold its heads of its DP
    rank's own reference, or attention-TP rank ``rank`` of ``tp`` on the
    decode."""
    producer = mode == PREFILL
    t = object.__new__(pl.RaidenPoolTransfer)
    name = f"p{dp_rank}.{rank}" if producer else f"d{rank}"
    mgr = harness.Manager(mode, 0, 1, w.bus, name)
    mgr.attn_tp_size, mgr.attn_tp_rank = tp, rank
    mgr.attn_cp_size, mgr.attn_dp_size = 1, w.dp if producer else 1
    mgr.kv_args = SimpleNamespace(total_kv_head_num=total, page_size=heads.PAGE_TOKENS)
    held = heads.heads_of(rank, tp, total)
    full = []
    for layer in LAYERS:
        pages = heads.fused_pages(w.refs[dp_rank or 0][layer], held, dtype)
        full.append(pages if producer else torch.zeros_like(pages))
    t.groups = SimpleNamespace(
        full=full,
        swa=[],
        full_layer_ids=LAYERS,
        swa_layer_ids=[],
        num_draft_full=0,
        num_hidden_full=0,
        num_draft_swa=0,
    )
    t.manager, t.producer, t.lock = mgr, producer, threading.RLock()
    support = SimpleNamespace(fields_by_name={"wire_pool_indices": None})
    t._check_support(
        SimpleNamespace(StartTransferRequest=SimpleNamespace(DESCRIPTOR=support))
    )
    t.pools = pl.pool_manifest(t.groups, tp)
    t._check_pools(None)
    t.tensors = list(t.groups.full)
    t.rank, t.workers = rank, tp
    t._split_among_ranks()
    # A DP rank sends its pages as a prefill of its attention TP does.
    assert t.head_shard == ((rank, tp) if producer and tp > 1 else None)
    assert t.stripe is None and t.stage_tp == 1
    t.client_type = w.client_type
    t._init_overlap_state()
    t.executor = harness.SyncExecutor()
    t.hbm_mem_type = 2
    t.sent, t.replies, t.release_requests, t.receives = {}, {}, {}, {}
    t.cleared, t.done_send, t.done_recv, t.failed, t.retired = (set() for _ in range(5))
    # Rank 0 of every attention-TP group hosts a controller: each DP rank's,
    # which all of that rank's attention-TP ranks share.
    t.controller = f"pkv{dp_rank}" if producer else "dkv"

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
    t.admission = StagingAdmission(4 * PAGES, 8)
    t.engine = harness.Engine()
    t.side = None
    store = w.stores[t.controller]
    store.add(t.unit, dict(zip((p["tag"] for p in t.pools), t.tensors)), t.engine)
    return t


def make_world(dp, dst_tp, total, dtype, src_tp=1):
    w = SimpleNamespace(bus={"queue": []}, dp=dp)
    w.stores = {f"pkv{r}": pp_tp.TpStore() for r in range(dp)}
    w.stores["dkv"] = pp_tp.TpStore()
    pp_tp.TpStore.stores = w.stores
    w.client_type = lambda address: w.stores[address].client()
    w.refs = [
        {
            layer: heads.reference(total, dtype, seed=100 * dp_rank + layer)
            for layer in LAYERS
        }
        for dp_rank in range(dp)
    ]
    # The attention-TP ranks of each DP rank.
    w.prefill = [
        [
            make_worker(
                w, PREFILL, rank=rank, tp=src_tp, total=total, dtype=dtype, dp_rank=r
            )
            for rank in range(src_tp)
        ]
        for r in range(dp)
    ]
    w.producers = [t for group in w.prefill for t in group]
    w.decode = [
        make_worker(w, DECODE, rank=r, tp=dst_tp, total=total, dtype=dtype)
        for r in range(dst_tp)
    ]
    actors = {t.manager.bus[pp_tp._endpoint(t)]: t for t in (*w.producers, *w.decode)}

    def pump():
        while w.bus["queue"]:
            name, frames = w.bus["queue"].pop(0)
            actors[name].on_message(frames)

    w.pump = pump
    return w


def info_of(group):
    """What the bootstrap lists for a decode rank of a request that the DP
    rank of attention-TP ranks ``group`` served: those ranks alone, pp_rank 0
    (RaidenKVManager._resolve_rank_mapping, by the request's prefill DP rank)."""
    return [
        dict(pp_rank=0, rank_ip=t.manager.local_ip, rank_port=t.manager.rank_port)
        for t in group
    ]


def run_requests(w, served):
    """``served``: (room, DP rank, source pages, destination pages). The
    decode asks for every room, then each DP rank finishes its own rooms."""
    for room, dp_rank, _, dst in served:
        for t in w.decode:
            t.register_decode(room, list(dst), [], None, info_of(w.prefill[dp_rank]))
    w.pump()
    for room, dp_rank, src, _ in served:
        for t in w.prefill[dp_rank]:
            with t.manager._state_lock:
                t.manager._prefill.send_blocks[room] = list(src)
            assert t.finalize_send(room, None)
    w.pump()
    for _ in range(3):
        for room, *_ in served:
            for t in w.decode:
                t.maybe_start_pull(room)
        for t in (*w.producers, *w.decode):
            harness.poll(t)
        w.pump()


def served_rooms(dp):
    return [
        (room_of(r, k), r, SRC_PAGES[k], DST_PAGES[(2 * r + k) % len(DST_PAGES)])
        for k in range(2)
        for r in range(dp)
    ][: len(DST_PAGES)]


def expected_pages(w, landed, layer, rank, dst_tp, total, dtype, served):
    expected = torch.zeros_like(landed)
    for _, dp_rank, src, dst in served:
        whole = heads.fused_pages(
            w.refs[dp_rank][layer], heads.heads_of(rank, dst_tp, total), dtype
        )
        for s, d in zip(src, dst):
            heads.page_bytes(expected)[d] = heads.page_bytes(whole)[s]
    return expected


# DP8 x TP1 and DP2 x TP1 prefills (eight and two chips of attention TP 1),
# and DP2 x TP4 and DP4 x TP2 (eight chips of attention TP 4 and 2); decodes of
# attention TP 1 (attention DP), 2, 4 and 8; 8 to 1 kv-heads; bf16 and fp8
# fused pages where every rank holds whole fp8 packs.
CASES = [
    pytest.param(
        dp,
        src_tp,
        dst_tp,
        total,
        dtype,
        id=f"dp{dp}xtp{src_tp}-tp{dst_tp}-kv{total}-{name}",
    )
    for dp, src_tp in ((2, 1), (8, 1), (2, 4), (4, 2))
    for dst_tp in (1, 2, 4, 8)
    for total in (8, 4, 2, 1)
    for dtype, name in ((torch.bfloat16, "bf16"), (torch.float8_e4m3fn, "fp8"))
    if heads.whole_packs(src_tp, dst_tp, total, dtype)
]


@pytest.mark.parametrize("dp,src_tp,dst_tp,total,dtype", CASES)
def test_each_request_moves_from_the_dp_rank_that_served_it(
    dp, src_tp, dst_tp, total, dtype
):
    w = make_world(dp, dst_tp, total, dtype, src_tp=src_tp)
    served = served_rooms(dp)
    run_requests(w, served)

    for rank, t in enumerate(w.decode):
        for layer, landed in zip(LAYERS, t.tensors):
            expected = expected_pages(
                w, landed, layer, rank, dst_tp, total, dtype, served
            )
            assert torch.equal(heads.page_bytes(landed), heads.page_bytes(expected)), (
                rank,
                layer,
            )
        for room, *_ in served:
            assert str(room) in t.manager._completed_recv
    for room, dp_rank, src, _ in served:
        # Only the serving DP rank's attention-TP ranks registered the room,
        # at its own controller, and only they heard of the room. A rank dealt
        # no head registers nothing.
        for r, group in enumerate(w.prefill):
            registered = w.stores[f"pkv{r}"].registered.get(str(room), {})
            if r != dp_rank:
                assert not registered
                assert not any(room in t.replies for t in group)
                continue
            assert set(registered) == {(f"pkv{r}", rank) for rank in range(src_tp)}
            for rank, t in enumerate(group):
                block_ids, entries = registered[(f"pkv{r}", rank)]
                sends = bool(
                    head_runs(
                        src_tp=src_tp,
                        src_rank=rank,
                        dst_tp=dst_tp,
                        total_kv_heads=total,
                    )
                )
                if src_tp == 1 or sends:
                    assert block_ids == src and len(entries) == len(LAYERS)
                else:
                    assert (block_ids, entries) == ([], [])
                assert str(room) in t.manager._completed_send
                assert not t.active(room)
    assert not any(t.manager._failed for t in (*w.producers, *w.decode))


@pytest.mark.parametrize("dst_tp,total", [(8, 4), (4, 8), (1, 4)])
def test_an_early_part_from_a_dp_rank_lands_byte_exact(dst_tp, total):
    """Pages a DP rank sends before its prefill ends, then the rest in the
    closing transfer, land as one transfer would, from that rank alone."""
    dtype = torch.bfloat16
    w = make_world(2, dst_tp, total, dtype)
    room, dp_rank = room_of(1, 0), 1
    src, dst, split = [3, 11, 6, 9, 2, 14], [9, 1, 14, 4, 7, 0], 4
    (t,) = w.prefill[dp_rank]
    for d in w.decode:
        d.register_decode(room, list(dst), [], None, info_of([t]))
    w.pump()
    t.early_parts, t.part_min_pages = True, 1
    with t.manager._state_lock:
        t.manager._prefill.send_blocks[room] = list(src[:split])
    t.offer_part(room, 0, list(src[:split]))
    w.pump()
    for _ in range(3):
        for d in w.decode:
            d.maybe_start_pull(room)
        w.pump()
    store = w.stores[f"pkv{dp_rank}"]
    assert sorted(r for r in store.registered if r != str(room)) == [f"{room}.p0"]
    with t.manager._state_lock:
        t.manager._prefill.send_blocks[room] = list(src)
    assert t.finalize_send(room, None)
    w.pump()
    for _ in range(4):
        for d in w.decode:
            d.maybe_start_pull(room)
        for x in (*w.producers, *w.decode):
            harness.poll(x)
        w.pump()
    served = [(room, dp_rank, src, dst)]
    for rank, d in enumerate(w.decode):
        for layer, landed in zip(LAYERS, d.tensors):
            expected = expected_pages(
                w, landed, layer, rank, dst_tp, total, dtype, served
            )
            assert torch.equal(heads.page_bytes(landed), heads.page_bytes(expected)), (
                rank,
                layer,
            )
        assert str(room) in d.manager._completed_recv
    assert not w.stores["pkv0"].registered
    assert not any(x.manager._failed for x in (*w.producers, *w.decode))


def make_state_world(dp, tp=pp_tp.TP):
    """GLM-5.3-Flash's pools (split sparse MLA, KDA state, MTP draft): every
    DP rank holds all eight layers whole, as one stage of attention TP 1."""
    w = SimpleNamespace(bus={"queue": []}, ringkv=pp_tp.TpStore())
    w.stores = {"dkv": pp_tp.TpStore(), "dstate": pp_tp.TpStore()}
    for r in range(dp):
        w.stores[f"pkv{r}"], w.stores[f"pstate{r}"] = pp_tp.TpStore(), pp_tp.TpStore()
    pp_tp.TpStore.stores = w.stores
    w.client_type = lambda address: w.stores[address].client()
    stages = [range(8)]
    w.prefill = []
    for r in range(dp):
        # make() files each worker's units under w.kv / w.state.
        w.kv, w.state = w.stores[f"pkv{r}"], w.stores[f"pstate{r}"]
        w.prefill.append(
            pp_tp.make(w, PREFILL, 0, f"p{r}", stages=stages, replica=str(r))
        )
    w.kv, w.state = w.stores["dkv"], w.stores["dstate"]
    w.decode = [pp_tp.make(w, DECODE, r, f"d{r}", tp=tp) for r in range(tp)]
    actors = {f"p{r}": t for r, t in enumerate(w.prefill)}
    actors |= {f"d{r}": t for r, t in enumerate(w.decode)}

    def pump():
        while w.bus["queue"]:
            name, frames = w.bus["queue"].pop(0)
            actors[name].on_message(frames)

    w.pump = pump
    return w


def test_a_dp_rank_s_pages_and_state_rows_reach_every_decode_rank():
    """Each DP rank sends its request's pages whole to every decode rank, and
    cuts its full-width state row into the decode ranks' shares."""
    dp = 2
    w = make_state_world(dp)
    src_pages, src_row = [5, 6, 7], 2
    served = [(room_of(r, 0), r, [30 - r, 21 - r, 12 - r], 1 + r) for r in range(dp)]
    for room, r, dst_pages, dst_row in served:
        for t in w.decode:
            t.register_decode(room, dst_pages, [dst_row], None, info_of([w.prefill[r]]))
    w.pump()
    for room, r, _, _ in served:
        t = w.prefill[r]
        with t.manager._state_lock:
            t.manager._prefill.send_blocks[room] = list(src_pages)
            t.manager._prefill.send_state_rows[room] = [src_row]
        assert t.finalize_send(room, None)
    w.pump()
    for room, *_ in served:
        for t in w.decode:
            assert t.maybe_start_pull(room)
    for t in (*w.prefill, *w.decode):
        harness.poll(t)

    for t in w.decode:
        for pool, landed in pp_tp.paged(t):
            tag = pool["tag"]
            expected = torch.zeros_like(landed)
            for _, r, dst_pages, _ in served:
                src = w.stores[f"pkv{r}"].units[(f"pkv{r}", 0)][0][tag]
                if pl.is_last_page_pool(tag):
                    expected[dst_pages[-1]] = src[src_pages[-1]]
                    continue
                for s, d in zip(src_pages, dst_pages):
                    expected[d] = src[s]
            assert torch.equal(tp_test.blocks_of(landed), tp_test.blocks_of(expected))
        for tag, landed, shard in zip(
            t.side.tags, t.groups.state, t.groups.state_shards, strict=True
        ):
            expected = torch.zeros_like(landed)
            for _, r, _, dst_row in served:
                p = w.prefill[r]
                src = p.groups.state[p.side.tags.index(tag)]
                expected[dst_row] = pp_tp.shard_of(
                    src[src_row], shard, t.manager.attn_tp_rank
                )
            assert torch.equal(
                tp_test.blocks_of(landed), tp_test.blocks_of(expected)
            ), (t.rank, tag)
        for room, *_ in served:
            assert str(room) in t.manager._completed_recv
    # The DP ranks hold different bytes, so a room from the wrong rank shows.
    a, b = (w.prefill[r].groups.state[0] for r in range(dp))
    assert not torch.equal(a, b)
    for room, r, _, _ in served:
        assert str(room) in w.prefill[r].manager._completed_send
        assert room not in w.prefill[1 - r].replies
    assert not any(t.manager._failed for t in (*w.prefill, *w.decode))


swa = _load("raiden_pipeline_swa_test", "test_raiden_pipeline_swa.py")


def make_swa_worker(w, mode, *, rank, tp, dp_rank=None):
    """gpt-oss-like hybrid pools: full-attention layers 1 and 3 on the first
    engine, sliding-window layers 0 and 2 on the second. Attention-DP rank
    ``dp_rank`` of the prefill holds every head of every layer, with its own
    bytes and controllers; attention-TP rank ``rank`` of ``tp`` on the decode
    holds its heads."""
    producer = mode == PREFILL
    t = object.__new__(pl.RaidenPoolTransfer)
    name = f"p{dp_rank}" if producer else f"d{rank}"
    mgr = harness.Manager(mode, 0, 1, w.bus, name)
    mgr.attn_tp_size, mgr.attn_tp_rank = tp, rank
    mgr.attn_cp_size, mgr.attn_dp_size = 1, w.dp if producer else 1
    mgr.kv_args.total_kv_head_num = swa.HEADS
    if producer:
        held, blocks = swa.HEADS, swa.PRODUCER_BLOCKS
        gen = torch.Generator().manual_seed(2000 + dp_rank)
    else:
        held, blocks, gen = swa.HEADS // tp, swa.DECODE_BLOCKS, None
    groups = SimpleNamespace(
        full=[swa.kv(blocks["full"], held, gen) for _ in range(2)],
        swa=[swa.kv(blocks["swa"], held, gen) for _ in range(2)],
        full_layer_ids=[1, 3],
        swa_layer_ids=[0, 2],
        num_draft_full=0,
        num_hidden_full=0,
        num_draft_swa=0,
    )
    t.manager, t.producer, t.lock = mgr, producer, threading.RLock()
    support = SimpleNamespace(fields_by_name={"wire_pool_indices": None})
    t._check_support(
        SimpleNamespace(StartTransferRequest=SimpleNamespace(DESCRIPTOR=support))
    )
    t.pools, swa_pools = ps.split_manifest(pl.pool_manifest(groups))
    t._check_pools(ps.family_of(swa_pools))
    t.tensors = list(groups.full)
    t.rank, t.workers = rank, tp
    t._split_among_ranks()
    assert t.head_shard is None and t.stripe is None
    t.client_type = w.client_type
    t._init_overlap_state()
    t.executor = harness.SyncExecutor()
    t.hbm_mem_type = 2
    t.sent, t.replies, t.release_requests, t.receives = {}, {}, {}, {}
    t.cleared, t.done_send, t.done_recv, t.failed, t.retired = (set() for _ in range(5))
    suffix = dp_rank if producer else ""
    side = "p" if producer else "d"
    t.controller = f"{side}fa{suffix}"
    t.unit_fields = dict(
        job_name="sglang",
        job_replica_id=t.controller,
        data_name="prefill" if producer else "decode",
        data_replica_idx=rank,
    )
    t.unit = SimpleNamespace(**t.unit_fields)
    t.client = w.client_type(t.controller)
    ranks = [rank] if producer else range(tp)
    t.dst_units = [
        SimpleNamespace(**(t.unit_fields | {"data_replica_idx": r})) for r in ranks
    ]
    t.max_blocks = swa.PRODUCER_BLOCKS["full"]
    t.admission = StagingAdmission(4 * t.max_blocks, 4 * swa.WINDOW_PAGES)
    t.engine = harness.Engine()
    window = f"{side}swa{suffix}"
    link = ps.SideLink(
        family=ps.SWA,
        pools=swa_pools,
        tensors=list(groups.swa),
        controller=window,
        unit_fields=t.unit_fields | {"job_replica_id": window},
        dst_units=[
            SimpleNamespace(
                **(t.unit_fields | {"job_replica_id": window, "data_replica_idx": r})
            )
            for r in ranks
        ],
        max_blocks=swa.WINDOW_PAGES,
        slots=4,
        hold_undeclared=not producer,
    )
    link.client = w.client_type(link.controller)
    link.executor = None if producer else harness.SyncExecutor()
    link.engine = harness.Engine()
    t.side = link
    full = {p["tag"]: x for p, x in zip(t.pools, t.tensors)}
    window_tensors = {p["tag"]: x for p, x in zip(link.pools, link.tensors)}
    # A DP rank's domains are its own; every one of them reaches the decode.
    for r in [dp_rank] if producer else range(w.dp):
        w.fa[r].add_unit(t, t.unit, full, t.engine)
        w.swa[r].add_unit(t, link.unit, window_tensors, link.engine)
    return t


def make_swa_world(dp, tp):
    w = SimpleNamespace(bus={"queue": []}, dp=dp)
    w.fa = [swa.Domain("fa") for _ in range(dp)]
    w.swa = [swa.Domain("swa") for _ in range(dp)]
    by_address = {}
    for r in range(dp):
        for domain in (w.fa[r], w.swa[r]):
            domain.producer_address += str(r)
            by_address[domain.producer_address] = domain
    w.client_type = lambda address: (
        by_address[address].client(address) if address in by_address else None
    )
    w.prefill = [
        make_swa_worker(w, PREFILL, rank=0, tp=1, dp_rank=r) for r in range(dp)
    ]
    w.decode = [make_swa_worker(w, DECODE, rank=r, tp=tp) for r in range(tp)]
    actors = {f"p{r}": t for r, t in enumerate(w.prefill)}
    actors |= {f"d{r}": t for r, t in enumerate(w.decode)}

    def pump():
        while w.bus["queue"]:
            name, frames = w.bus["queue"].pop(0)
            actors[name].on_message(frames)

    w.pump = pump
    return w


@pytest.mark.parametrize("tp", [4, 2, 1])
def test_a_dp_rank_s_full_and_window_pages_reach_every_decode_rank(tp):
    """With hybrid sliding-window memory each DP rank moves its request's
    full-attention pages and its window pages, as twin transfers at its own
    two controllers, to the decode ranks' heads."""
    dp = 2
    w = make_swa_world(dp, tp)
    src_full, src_swa = [10, 11, 12, 13, 14], [6, 4]
    served = [
        (room_of(r, 0), r, [20 + 6 * r + i for i in range(5)], [3 - 2 * r, 1 + 4 * r])
        for r in range(dp)
    ]
    for room, r, dst_full, dst_swa in served:
        for d in w.decode:
            d.register_decode(room, dst_full, dst_swa, None, info_of([w.prefill[r]]))
    w.pump()
    for room, r, _, _ in served:
        t = w.prefill[r]
        with t.manager._state_lock:
            t.manager._prefill.send_blocks[room] = list(src_full)
            t.manager._prefill.send_swa_blocks[room] = list(src_swa)
        assert t.finalize_send(room, None)
    w.pump()
    for room, *_ in served:
        for d in w.decode:
            assert d.maybe_start_pull(room)
    for x in (*w.prefill, *w.decode):
        harness.poll(x)

    for rank, d in enumerate(w.decode):
        landed = {p["tag"]: x for p, x in zip(d.pools, d.tensors)}
        landed |= {p["tag"]: x for p, x in zip(d.side.pools, d.side.tensors)}
        rows = swa.tp_rows(rank, tp)
        for tag, x in landed.items():
            expected = torch.zeros_like(x)
            for _, r, dst_full, dst_swa in served:
                p = w.prefill[r]
                src = {q["tag"]: y for q, y in zip(p.pools, p.tensors)}
                src |= {q["tag"]: y for q, y in zip(p.side.pools, p.side.tensors)}
                pairs = (
                    zip(src_swa, dst_swa)
                    if tag.startswith("swa.")
                    else zip(src_full, dst_full)
                )
                for s_page, d_page in pairs:
                    expected[d_page] = src[tag][s_page][rows]
            assert torch.equal(x, expected), (rank, tag)
        for room, *_ in served:
            assert str(room) in d.manager._completed_recv and not d.active(room)
    for room, r, _, _ in served:
        # Each half moved at the serving rank's own controller, and only there.
        for kind, domains in (("fa", w.fa), ("swa", w.swa)):
            req = str(room) if kind == "fa" else f"swa:{room}"
            for q, domain in enumerate(domains):
                moved = [k for k in domain.transfers if k["req_id"] == req]
                assert len(moved) == (q == r), (kind, room, q)
        assert str(room) in w.prefill[r].manager._completed_send
        assert room not in w.prefill[1 - r].replies
    assert not any(x.manager._failed for x in (*w.prefill, *w.decode))


def _support_checked(*, attn_dp_size, pp_size, attn_tp_size=1):
    t = object.__new__(pl.RaidenPoolTransfer)
    t.manager = SimpleNamespace(
        attn_cp_size=1,
        attn_tp_size=attn_tp_size,
        attn_dp_size=attn_dp_size,
        pp_size=pp_size,
    )
    t.producer = True
    support = SimpleNamespace(fields_by_name={"wire_pool_indices": None})
    t._check_support(
        SimpleNamespace(StartTransferRequest=SimpleNamespace(DESCRIPTOR=support))
    )


def test_a_prefill_of_attention_tp_1_is_a_producer():
    _support_checked(attn_dp_size=8, pp_size=1)
    _support_checked(attn_dp_size=1, pp_size=1)
    _support_checked(attn_dp_size=2, pp_size=1, attn_tp_size=4)


def test_a_pipeline_of_attention_dp_ranks_is_refused():
    with pytest.raises(NotImplementedError, match="attention DP"):
        _support_checked(attn_dp_size=8, pp_size=2)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))
