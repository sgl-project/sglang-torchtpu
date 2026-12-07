"""Unit tests for PP stages with 0 DSA full-attention layers (KDA state only).

GLM-5.3-Flash has 45 layers (34 KDA + 11 DSA). Under PP16, several stages hold
only KDA linear-attention layers and zero DSA full-attention layers. These
tests verify:
  1. HiCache: RaidenKVTransfer no-ops cleanly on 0-tensor KV pools while
     TpuDMAHostKVPool keeps host page bookkeeping in lockstep (including under
     --hicache-size PP sync), and KDA state offload still works.
  2. TpuSplitMLATokenToKVPool.transfer_ring_entries returns [] with 0 layers.
  3. Raiden PP -> TP pool transfer (with and without raw ring / split cache):
     state-only stages skip the full-attention engine and full-attention store
     while DSA stages register dense transfer_rank 0..K-1, all stages register
     0..PP-1 on the state store, and every decode rank receives exact bytes.
  4. Abort/expiry on a state-only stage cancels the state twin without calling
     the full-attention controller.
  5. _rendezvous assigns dense full_rank / full_workers across PP stages.
"""

import importlib.util
import pathlib
import sys
import threading
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import pytest
import torch

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu import kv_pool
from sglang_tpu.disaggregation.raiden import pool_ring_engine as pr
from sglang_tpu.disaggregation.raiden import pool_side_engine as ps
from sglang_tpu.disaggregation.raiden import pool_transfer as pl
from sglang_tpu.disaggregation.raiden.host_pool import StagingAdmission
from sglang_tpu.kv_pool import TpuSplitMLATokenToKVPool
from sglang_tpu.kv_pool_host import TpuDMAHostKVPool
from sglang_tpu.raiden_transfer import RaidenKVTransfer
from sglang_tpu.tpu_dma_hicache import NOOP_EVENT

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _load(name, file):
    spec = importlib.util.spec_from_file_location(
        name, pathlib.Path(__file__).with_name(file)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


pp_tp = _load(
    "raiden_pool_transfer_pp_tp_empty_dsa", "test_raiden_pool_transfer_pp_tp.py"
)
harness = pp_tp.harness
tp_test = pp_tp.tp_test
blocks_of = tp_test.blocks_of
PREFILL, DECODE = DisaggregationMode.PREFILL, DisaggregationMode.DECODE
ROOM = 123456789


def _empty_split_pool(size=256, page_size=64, start_layer=0, *, raw_ring=False):
    with patch.object(
        kv_pool, "kpool_raw_ring_pages", return_value=2 if raw_ring else 0
    ):
        return TpuSplitMLATokenToKVPool(
            size=size,
            page_size=page_size,
            dtype=torch.bfloat16,
            kv_lora_rank=512,
            qk_rope_head_dim=0,
            layer_num=0,
            device="cpu",
            enable_memory_saver=False,
            start_layer=start_layer,
            end_layer=start_layer,
            index_head_dim=128,
            index_key_layers=[],
            index_kpool=4,
        )


# --------------------------------------------------------------------------- #
# 1. HiCache & KV pool with 0 DSA full-attention layers
# --------------------------------------------------------------------------- #


def test_raiden_kv_transfer_noops_on_empty_dsa_stage():
    pool = _empty_split_pool()
    fake_tpu_sync = MagicMock()
    with patch.dict(
        sys.modules,
        {"tpu_sync.api.torch.kv_cache_manager": fake_tpu_sync},
    ):
        xfer = RaidenKVTransfer(pool, num_host_pages=16)

    assert xfer.layer_num == 0
    assert xfer._mgr is None
    fake_tpu_sync.KVCacheManager.assert_not_called()

    ev_b = xfer.backup([1, 2], [3, 4])
    ev_l = xfer.load([3, 4], [1, 2])
    assert ev_b is NOOP_EVENT and ev_b.query() is True
    assert ev_l is NOOP_EVENT and ev_l.query() is True
    ev_b.synchronize()
    ev_l.synchronize()

    with pytest.raises(RuntimeError, match="at least one registered tensor"):
        xfer.register_read("req-1", 1, [0])
    with pytest.raises(RuntimeError, match="at least one registered tensor"):
        xfer.start_read("req-1", 1, "127.0.0.1:9999", [0], [0])


def test_tpu_dma_host_kv_pool_sizes_and_syncs_on_empty_dsa_stage():
    pool = _empty_split_pool(size=256, page_size=64)
    fake_tpu_sync = MagicMock()

    # Ratio-based sizing (host_size=0, sync_fixed_size=False)
    with (
        patch.dict(sys.modules, {"tpu_sync.api.torch.kv_cache_manager": fake_tpu_sync}),
        patch(
            "sglang_tpu.kv_pool_host.host_memory_preflight", return_value=(0, 10**12)
        ),
    ):
        host_pool = TpuDMAHostKVPool(
            pool,
            host_to_device_ratio=2.0,
            host_size=0,
            page_size=64,
            layout="page_first",
        )
    assert host_pool.size_per_token == 0
    assert host_pool.size == (512 // 64 + 1) * 64
    assert host_pool.available_size() == host_pool.size
    alloc = host_pool.alloc(128)
    assert alloc is not None and len(alloc) == 128

    # Fixed --hicache-size sizing where _split_hicache_size yields host_size=0.0
    # on a 0-DSA stage: must still enter sync_fixed_hicache_size with sys.maxsize
    # so PP all_reduce(MIN) does not deadlock or divide by zero.
    seen = []

    def fake_sync(local_tokens, host_size_arg):
        seen.append((local_tokens, host_size_arg))
        return 1024  # capacity of the DSA-bearing PP stages

    with (
        patch.dict(sys.modules, {"tpu_sync.api.torch.kv_cache_manager": fake_tpu_sync}),
        patch(
            "sglang_tpu.kv_pool_host.host_memory_preflight", return_value=(0, 10**12)
        ),
        patch("sglang_tpu.kv_pool_host.sync_fixed_hicache_size", side_effect=fake_sync),
    ):
        synced_pool = TpuDMAHostKVPool(
            pool,
            host_to_device_ratio=2.0,
            host_size=0.0,
            page_size=64,
            layout="page_first",
            sync_fixed_size=True,
        )
    assert seen == [(sys.maxsize, 1)]
    assert synced_pool.size == (1024 // 64 + 1) * 64


def test_empty_split_pool_transfer_ring_entries_without_attach():
    pool = _empty_split_pool(raw_ring=True)
    assert pool.raw_ring_pages_cnt == 2
    assert pool.transfer_ring_entries() == []


# --------------------------------------------------------------------------- #
# 2. Raiden PP -> TP pool transfer with 0-DSA (state-only) stages
# --------------------------------------------------------------------------- #


def _make_empty_dsa_world(*, split: bool, ring: bool):
    """4-stage PP prefill -> TP4 decode where stages 0 and 2 have 0 DSA layers
    (KDA state only) and stages 1 and 3 have DSA + KDA (+ MTP draft on stage 3).

    Uses TpStore, which enforces tpu-sync's contiguous-from-zero transfer_rank
    and rejects empty pool manifests.
    """
    stages = [range(0, 2), range(2, 4), range(4, 6), range(6, 8)]
    dsa_layers = [3, 7]  # stages 0 and 2 have 0 DSA layers!
    tp = 4
    w = SimpleNamespace(
        bus={"queue": []},
        kv=pp_tp.TpStore(),
        state=pp_tp.TpStore(),
        ringkv=pp_tp.TpStore(),
    )
    pp_tp.TpStore.stores = w.stores = dict(
        pkv=w.kv, dkv=w.kv, pstate=w.state, dstate=w.state, dring=w.ringkv
    )
    w.client_type = lambda address: w.stores[address].client()

    full_stage_ranks = [
        r for r, st in enumerate(stages) if any(l in dsa_layers for l in st)
    ]  # [1, 3]

    def build_worker(mode, rank, name):
        producer = mode == PREFILL
        t = object.__new__(pl.RaidenPoolTransfer)
        if producer:
            mgr = harness.Manager(mode, rank, len(stages), w.bus, name)
            draft = rank == len(stages) - 1
            groups = pp_tp.pools(
                stages[rank], 1, draft=draft, seed=200 + rank, dsa_layers=dsa_layers
            )
        else:
            mgr = harness.Manager(mode, 0, 1, w.bus, name)
            mgr.attn_tp_size, mgr.attn_tp_rank = tp, rank
            groups = pp_tp.pools(
                range(8),
                tp,
                draft=True,
                shard_rank=rank if split else None,
                ring=ring,
                dsa_layers=dsa_layers,
            )
        mgr._prefill.send_state_rows = {}
        t.groups = groups
        t.manager, t.producer, t.lock = mgr, producer, threading.RLock()
        t.pools, state_pools = ps.split_manifest(
            pl.pool_manifest(t.groups, mgr.attn_tp_size)
        )
        t._check_pools(ps.family_of(state_pools))
        t.pools, t.tensors, ring_pools, ring_tensors = pr.split(
            t.pools, list(t.groups.full)
        )
        if ring_pools:
            pr.check_support(t, ring_pools, ps.family_of(state_pools))
        t.rank = mgr.pp_rank * mgr.attn_tp_size + mgr.attn_tp_rank
        t.workers = mgr.pp_size * mgr.attn_tp_size
        t.full_workers = len(full_stage_ranks) if producer else tp
        t.full_rank = (
            (full_stage_ranks.index(rank) if t.pools else None) if producer else rank
        )
        t.client_type = w.client_type
        t._init_overlap_state()
        t.executor = harness.SyncExecutor()
        t.hbm_mem_type = 2
        t.sent, t.replies, t.release_requests, t.receives = {}, {}, {}, {}
        t.cleared, t.done_send, t.done_recv, t.failed, t.retired = (
            set() for _ in range(5)
        )
        role = "p" if producer else "d"
        t.controller = f"{role}kv"

        def fields(replica, controller):
            return dict(
                job_name="sglang",
                job_replica_id=controller,
                data_name="prefill" if producer else "decode",
                data_replica_idx=replica,
            )

        t.unit_fields = fields(
            t.rank if t.full_rank is None else t.full_rank, t.controller
        )
        t.unit = SimpleNamespace(**t.unit_fields)
        t.client = w.client_type(t.controller)
        ranks = [t.rank] if producer else range(tp)
        t.dst_units = [SimpleNamespace(**fields(r, t.controller)) for r in ranks]
        t.max_blocks = pp_tp.PAGES
        t.admission = StagingAdmission(4 * pp_tp.PAGES, 4)
        t.engine = pp_tp.Engine(t.tensors) if t.pools else None

        link = ps.SideLink(
            family=ps.STATE,
            pools=state_pools,
            tensors=list(t.groups.state),
            controller=f"{role}state",
            unit_fields=fields(t.rank, f"{role}state"),
            dst_units=[SimpleNamespace(**fields(r, f"{role}state")) for r in ranks],
            max_blocks=1,
            slots=4,
            hold_undeclared=not producer,
        )
        link.engine = pp_tp.Engine(link.tensors)
        link.client = w.client_type(link.controller)
        link.executor = harness.SyncExecutor()
        t.side = link

        if t.engine is not None:
            w.kv.add(
                t.unit, dict(zip((p["tag"] for p in t.pools), t.tensors)), t.engine
            )
        if ring_pools:
            rlink = pr.RingLink(
                pools=ring_pools,
                tensors=ring_tensors,
                controller="dring",
                unit_fields=fields(t.rank, "dring"),
                dst_units=[SimpleNamespace(**fields(r, "dring")) for r in ranks],
                slots=4,
            )
            rlink.engine = pp_tp.Engine(rlink.tensors)
            rlink.client = w.client_type(rlink.controller)
            rlink.executor = harness.SyncExecutor()
            w.ringkv.add(rlink.unit, dict(zip(rlink.tags, ring_tensors)), rlink.engine)
            t.ring = rlink

        w.state.add(link.unit, dict(zip(link.tags, link.tensors)), link.engine)
        return t

    w.stages = [build_worker(PREFILL, r, f"p{r}") for r in range(len(stages))]
    w.decodes = [build_worker(DECODE, r, f"d{r}") for r in range(tp)]
    actors = {f"p{r}": t for r, t in enumerate(w.stages)}
    actors |= {f"d{r}": t for r, t in enumerate(w.decodes)}

    def pump():
        while w.bus["queue"]:
            name, frames = w.bus["queue"].pop(0)
            actors[name].on_message(frames)

    w.pump = pump
    w.infos = [
        dict(rank_ip=t.manager.local_ip, rank_port=t.manager.rank_port, pp_rank=r)
        for r, t in enumerate(w.stages)
    ]
    return w


@pytest.mark.parametrize(
    "split", [False, pytest.param(True, marks=pp_tp.needs_split_cache)]
)
@pytest.mark.parametrize("ring", [False, True])
def test_pp_with_empty_dsa_stages_transfers_exact_bytes(split, ring):
    w = _make_empty_dsa_world(split=split, ring=ring)
    assert w.stages[0].engine is None and w.stages[2].engine is None
    assert w.stages[1].engine is not None and w.stages[3].engine is not None
    assert (w.stages[1].full_rank, w.stages[3].full_rank) == (0, 1)

    src_pages = [5, 6, 7]
    dst_pages = [20, 11, 29]
    ring_page = 3 if ring else None

    for t in w.decodes:
        t.register_decode(ROOM, dst_pages, [3], None, w.infos, ring_page=ring_page)
    w.pump()
    for t in w.stages:
        with t.manager._state_lock:
            t.manager._prefill.send_blocks[ROOM] = list(src_pages)
            t.manager._prefill.send_state_rows[ROOM] = [2]
        assert t.finalize_send(ROOM, None)
    w.pump()
    for t in w.decodes:
        t.maybe_start_pull(ROOM)
    for t in (*w.stages, *w.decodes):
        harness.poll(t)

    # State-only stages (0, 2) never register on the full-attention store,
    # while DSA stages (1, 3) do (and register ring half when ring=True).
    assert set(w.kv.registered[str(ROOM)].keys()) == {("pkv", 0), ("pkv", 1)}
    if ring:
        assert set(w.kv.registered[f"ring:{ROOM}"].keys()) == {("pkv", 0), ("pkv", 1)}
    # All 4 stages register on the state store.
    assert set(w.state.registered[f"state:{ROOM}"].keys()) == {
        ("pstate", r) for r in range(4)
    }

    for t in w.stages:
        assert str(ROOM) in t.manager._completed_send
        assert not t.active(ROOM)
        assert not t.manager._failed
    for t in w.decodes:
        assert str(ROOM) in t.manager._completed_recv
        assert not t.active(ROOM)
        assert not t.manager._failed

    # Verify byte-for-byte DSA KV, draft KV, raw ring, and all 4 stages' KDA state.
    for rank, dec in enumerate(w.decodes):
        for stage in w.stages:
            # KDA state from every stage (including 0-DSA stages 0 and 2)
            for tag, s_tensor, shard in zip(
                stage.side.tags, stage.side.tensors, stage.groups.state_shards
            ):
                d_idx = dec.side.tags.index(tag)
                d_tensor = dec.side.tensors[d_idx]
                expected = pp_tp.shard_of(s_tensor[2], shard, rank, 4)
                assert torch.equal(
                    d_tensor[3].contiguous().view(torch.uint8),
                    expected.contiguous().view(torch.uint8),
                ), f"state mismatch {tag} rank {rank}"
            # DSA full-attention pages from stages 1 and 3
            for pool_spec, s_tensor in zip(stage.pools, stage.tensors):
                tag = pool_spec["tag"]
                if ring and pl.is_last_page_pool(tag):
                    r_idx = dec.ring.tags.index(tag)
                    assert torch.equal(
                        blocks_of(dec.ring.tensors[r_idx])[ring_page],
                        blocks_of(s_tensor)[src_pages[-1]],
                    )
                else:
                    d_idx = [p["tag"] for p in dec.pools].index(tag)
                    d_tensor = dec.tensors[d_idx]
                    d_shards = int(dec.pools[d_idx].get("shards", 1))
                    pages_to_check = (
                        [(src_pages[-1], dst_pages[-1])]
                        if pl.is_last_page_pool(tag)
                        else list(zip(src_pages, dst_pages))
                    )
                    for sp, dp in pages_to_check:
                        src_blk = blocks_of(s_tensor)[sp]
                        if d_shards > 1:
                            part = src_blk.shape[0] // d_shards
                            src_blk = src_blk[rank * part : (rank + 1) * part]
                        assert torch.equal(blocks_of(d_tensor)[dp], src_blk), (
                            f"kv mismatch {tag} rank {rank}"
                        )


def test_empty_dsa_stage_abort_cancels_state_twin_only():
    w = _make_empty_dsa_world(split=False, ring=True)
    for t in w.decodes:
        t.register_decode(ROOM, [20, 11, 29], [3], None, w.infos, ring_page=3)
    w.pump()

    state_only = w.stages[0]
    assert state_only.engine is None
    with state_only.manager._state_lock:
        state_only.manager._prefill.send_blocks[ROOM] = [5, 6, 7]
        state_only.manager._prefill.send_state_rows[ROOM] = [2]
    assert state_only.finalize_send(ROOM, None)
    assert f"state:{ROOM}" in w.state.registered
    assert str(ROOM) not in w.kv.registered

    # Expire before decode claims: cancels state twin without touching w.kv.
    state_only.sent[ROOM]["expires"] = 0.0
    harness.poll(state_only)
    assert f"state:{ROOM}" not in w.state.registered
    assert not state_only.side.registered
    assert not state_only.active(ROOM)
    assert state_only.manager._failed == {str(ROOM)}


def test_rendezvous_assigns_dense_full_ranks_across_pp_stages():
    class FakePPGroup:
        def __init__(self, has_full_list):
            self._has_full_list = has_full_list

        def broadcast_object(self, obj, src=0):
            return ("10.0.0.1:5000", "10.0.0.1:5001", "10.0.0.1:5002", "10.0.0.1:5003")

        def all_gather_object(self, obj):
            return list(self._has_full_list)

    has_full = [False, True, False, True]
    fake_parallel = SimpleNamespace(pp_group=FakePPGroup(has_full))
    fake_store_mod = MagicMock()
    fake_store_mod.ReshardStore.return_value = SimpleNamespace(
        reshard_service_port=5000, raiden_controller_address="10.0.0.1:5001"
    )

    results = []
    for pp_rank, present in enumerate(has_full):
        t = object.__new__(pl.RaidenPoolTransfer)
        t.rank = pp_rank
        t.workers = 4
        t.pools = [{"tag": "l0"}] if present else []
        t.manager = SimpleNamespace(
            pp_size=4,
            pp_rank=pp_rank,
            attn_tp_size=1,
            attn_tp_rank=0,
            local_ip="10.0.0.1",
            _control_port=31000,
        )
        with (
            patch.dict(
                sys.modules, {"tpu_sync.api.torch.reshard_store": fake_store_mod}
            ),
            patch(
                "sglang_tpu.disaggregation.raiden.pool_transfer.get_parallel",
                return_value=fake_parallel,
            ),
            patch.object(ps, "private_native_servers"),
        ):
            t._rendezvous(side=ps.STATE, ring=False)
        results.append((t.full_rank, t.full_workers))

    assert results == [(None, 2), (0, 2), (None, 2), (1, 2)]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-q"]))
