"""A pipeline-parallel prefill on the Raiden pool transfer (P: PP -> D: TP).

Each stage of a GLM-5.3-Flash prefill holds the split sparse-MLA pages of its
own DSA layers and the full-width state rows of its own KDA layers; the last
stage also holds the MTP draft's pool. Every attention-TP rank of the decode
holds every page whole, or with a split cache its share of each latent and
index-key page, and its heads' share of every state row, so each stage sends
each page or share to every decode rank and cuts each state row into the
ranks' shares. Of the indexer's raw rows only the last page moves, into the
request's last page or, on a decode with a raw ring, its ring page: the ring
is in a third engine of the decode with a store of its own, and the page moves
as a transfer of its own from the stage's full-attention engine. The pools are
the real ones, small; the workers exchange their real control messages through
the in-memory bus of test_raiden_pipeline_overlap.py, and a fake reshard store
per engine executes each coordinated transfer byte for byte from the registered
spans, into every destination rank. A fake engine refuses, as tpu-sync does,
tensors that differ in block count. No TPU or tpu-sync.

A stage may also be several attention-TP ranks (P: PP4 x TP2 or PP2 x TP4 ->
D: TP8). Each rank of a stage holds every page of the stage's layers whole and
its heads' share of the stage's state rows: rank 0 of the stage sends the
pages, the other ranks register none, and every rank cuts its share of a state
row into the shares of the decode ranks whose heads it holds.
"""

import importlib.util
import pathlib
import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.configs.mamba_utils import KimiLinearCacheParams, KimiLinearStateShape
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu import kv_pool
from sglang_tpu.disaggregation.raiden import pool_ring_engine as pr
from sglang_tpu.disaggregation.raiden import pool_side_engine as ps
from sglang_tpu.disaggregation.raiden import pool_transfer as pl
from sglang_tpu.disaggregation.raiden.common import get_raiden_kv_caches
from sglang_tpu.disaggregation.raiden.host_pool import StagingAdmission
from sglang_tpu.kv_pool import TpuSplitMLATokenToKVPool
from sglang_tpu.mamba_pool import TpuMambaPool

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _load(name, file):
    spec = importlib.util.spec_from_file_location(
        name, pathlib.Path(__file__).with_name(file)
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


harness = _load("raiden_pipeline_overlap_harness", "test_raiden_pipeline_overlap.py")
tp_test = _load("raiden_pool_transfer_tp_test", "test_raiden_pool_transfer_tp.py")
blocks_of, Store, HEADS = tp_test.blocks_of, tp_test.Store, tp_test.HEADS

ROOM = 987654321
TP = 4
# 64 tokens: four ranks' shares each hold whole indexer pools.
PAGE_TOKENS, PAGES = 64, 32
# Two stages of four layers, a DSA layer last in each, as in GLM-5.3-Flash.
STAGES = [range(0, 4), range(4, 8)]
DSA_LAYERS = [3, 7]
PREFILL, DECODE = DisaggregationMode.PREFILL, DisaggregationMode.DECODE
# A decode raw ring: request slots and ring pages per slot.
RING_SLOTS, RING_PAGES = 4, 2
# KV heads of a DFlash draft, of which each attention-TP rank holds its share.
DFLASH_HEADS = 8

# TODO(#2441): a decode cache split across its ranks arrives with decode context
# parallelism (DCP). The transfer already fans a page out to the ranks' shares
# (pool_spans.fanout_spans); the pool cannot split one yet, so the cases that
# build a split decode are off. Turn them back on with DCP: the "split-cache"
# worlds below, the split pools in the fingerprint test, and these tests.
needs_split_cache = pytest.mark.skip(
    reason="TODO(#2441): needs a decode cache split across ranks (DCP)"
)


def pools(
    layers,
    tp,
    *,
    draft,
    seed=None,
    shard_rank=None,
    ring=False,
    dsa_layers=None,
    page_tokens=PAGE_TOKENS,
    dflash=0,
):
    """What a worker registers for ``layers`` at attention TP ``tp``: their
    split pool, the MTP draft's with ``draft``, and their KDA state; with
    ``shard_rank``, the pools of that rank of a cache split ``tp`` ways, and
    with ``ring`` raw rows in a ring. ``dsa_layers`` are the model's DSA
    layers, DSA_LAYERS unless given. With ``dflash`` the draft is a DFlash
    draft's instead: the rank's heads of per-head KV, ``dflash`` of its pages
    per target page."""
    dsa_layers = DSA_LAYERS if dsa_layers is None else dsa_layers
    dsa = [layer for layer in layers if layer in dsa_layers]
    kda = [layer for layer in layers if layer not in dsa_layers]

    def split(count):
        with patch.object(
            kv_pool, "kpool_raw_ring_pages", return_value=RING_PAGES if ring else 0
        ):
            if shard_rank is None:
                made = unsplit(count)
            else:
                with (
                    patch.object(kv_pool, "mla_kv_shards", return_value=tp),
                    patch.object(kv_pool, "mla_kv_shard_role", return_value=shard_rank),
                    patch.object(kv_pool, "index_kv_shards", return_value=tp),
                ):
                    made = unsplit(count)
        made.attach_raw_ring(RING_SLOTS)
        return made

    def unsplit(count):
        return TpuSplitMLATokenToKVPool(
            size=PAGES * page_tokens,
            page_size=page_tokens,
            dtype=torch.float8_e4m3fn,
            kv_lora_rank=512,
            qk_rope_head_dim=0,
            layer_num=count,
            device="cpu",
            enable_memory_saver=False,
            index_head_dim=128,
            index_key_layers=[True] * count,
            index_kpool=4,
        )

    shape = KimiLinearStateShape.create(tp_world_size=tp, conv_kernel_size=4, **HEADS)
    pool = object.__new__(HybridLinearKVPool)
    pool.full_kv_pool = split(len(dsa))
    pool.mamba_pool = TpuMambaPool(
        size=4,
        spec_state_size=4,
        cache_params=KimiLinearCacheParams(shape=shape, layers=kda),
        mamba_layer_ids=kda,
        device="cpu",
    )
    pool.full_attention_layer_id_mapping = {layer: i for i, layer in enumerate(dsa)}
    pool.use_dsa = True
    draft_pool = split(1) if draft else None
    if dflash:
        blocks = int(pool.full_kv_pool.transfer_page_buffers()[0][1].shape[0])
        draft_pool = kv_pool.TpuFusedMHATokenToKVPool(
            size=(dflash * blocks - 1) * page_tokens,  # and a padding page
            page_size=page_tokens,
            dtype=torch.bfloat16,
            head_num=DFLASH_HEADS // tp,
            head_dim=128,
            layer_num=1,
            device="cpu",
            enable_memory_saver=False,
        )
    groups = get_raiden_kv_caches(pool, draft_pool)
    if seed is not None:
        generator = torch.Generator().manual_seed(seed)
        for tensor in (*groups.full, *groups.state):
            view = blocks_of(tensor)
            view.copy_(
                torch.randint(
                    0, 256, view.shape, dtype=torch.uint8, generator=generator
                )
            )
    return groups


class Engine(harness.Engine):
    """An engine over ``tensors`` that refuses, as tpu-sync's KVCacheManager
    does, tensors that differ in block count."""

    def __init__(self, tensors):
        super().__init__()
        majors = [int(tensor.shape[0]) for tensor in tensors]
        for layer, major in enumerate(majors):
            if major != majors[0]:
                raise RuntimeError(
                    f"Layer {layer} has major dimension {major} but layer 0 has "
                    f"{majors[0]}; every layer must hold the same number of blocks "
                    "because they share one block-id space"
                )


class TpStore(Store):
    """Store whose transfers land in every destination unit: a span reaches
    the unit its dst_unit_ordinal names, or every unit without one. The
    source units are this store's; the destination units are those of the
    store at the transfer's dst_controller_address (``stores``, by address).
    A transfer in ``fail`` moves nothing and settles as failed."""

    stores = None

    def __init__(self):
        super().__init__()
        self.fail = set()

    def client(self):
        store, client = self, super().client()
        client.cancel_request_blocks_if_unclaimed = lambda req_id, uuid: (
            store.registered.pop(req_id, None) is not None
        )
        return client

    def coordinate(self, **kw):
        req_id = kw["req_id"]
        tp_test.check_source_ranks(kw["src_units"])
        registered = self.registered.get(req_id, {})
        if any(tp_test.unit_key(unit) not in registered for unit in kw["src_units"]):
            raise RuntimeError(f"Missing producer block registration for {req_id}")
        assert self.stores[kw["src_controller_address"]] is self
        dst_store = self.stores[kw["dst_controller_address"]]
        if req_id in self.fail:
            for unit in (*kw["src_units"], *kw["dst_units"]):
                store = self if unit in kw["src_units"] else dst_store
                store.units[tp_test.unit_key(unit)][1].failed.append(req_id)
            return True
        for ordinal, dst_unit in enumerate(kw["dst_units"]):
            dst_tensors, dst_engine = dst_store.units[tp_test.unit_key(dst_unit)]
            cursor = 0
            for tag, count, skip in zip(
                kw["transfer_pool_tags"], kw["dst_block_counts"], kw["dst_skip_bytes"]
            ):
                assert skip == 0
                dst_ids = kw["dst_device_block_ids"][cursor : cursor + count]
                cursor += count
                dst = blocks_of(dst_tensors[tag])
                written = torch.zeros(count, dst.shape[1], dtype=torch.int32)
                for unit in kw["src_units"]:
                    src = blocks_of(self.units[tp_test.unit_key(unit)][0].get(tag, dst))
                    for entry in registered[tp_test.unit_key(unit)][1]:
                        if entry.tag != tag:
                            continue
                        assert entry.declared_bytes == sum(
                            span.size_bytes * span.count for span in entry.spans
                        )
                        for span in entry.spans:
                            target = getattr(span, "dst_unit_ordinal", None)
                            if target is not None and target != ordinal:
                                continue
                            for repeat in range(span.count):
                                at = (
                                    span.src_offset_bytes
                                    + repeat * span.src_stride_bytes
                                )
                                data = src[
                                    entry.block_ids[span.src_block_ordinal],
                                    at : at + span.size_bytes,
                                ]
                                to = (
                                    span.dst_offset_bytes
                                    + repeat * span.dst_stride_bytes
                                )
                                block = span.dst_block_index
                                if entry.dst_space_version == 1:
                                    block, to = divmod(to, dst.shape[1])
                                dst[dst_ids[block], to : to + span.size_bytes] = data
                                written[block, to : to + span.size_bytes] += 1
                                self.sources.setdefault(tag, {}).setdefault(
                                    block, set()
                                ).add(unit.data_replica_idx)
                assert (written == 1).all(), (req_id, tag, ordinal)
            assert cursor == len(kw["dst_device_block_ids"])
            dst_engine.received.append(req_id)
        for unit in kw["src_units"]:
            if any(entry.spans for entry in registered[tp_test.unit_key(unit)][1]):
                self.units[tp_test.unit_key(unit)][1].sent.append(req_id)
        return True


def stage_rank_pools(
    reference, layers, stage_tp, tp_rank, *, draft, dsa_layers, page_tokens
):
    """What attention-TP rank ``tp_rank`` of a stage of ``stage_tp`` ranks
    holds of the stage's full-width pools ``reference``: every page whole, and
    its heads' share of every state row."""
    groups = pools(
        layers, stage_tp, draft=draft, dsa_layers=dsa_layers, page_tokens=page_tokens
    )
    for mine, whole in zip(groups.full, reference.full, strict=True):
        blocks_of(mine).copy_(blocks_of(whole))
    for mine, whole, shard in zip(
        groups.state, reference.state, reference.state_shards, strict=True
    ):
        # A state tensor is [rows, *row]: the row's axes follow the row axis.
        rows = SimpleNamespace(
            axis=1 + shard.axis,
            groups=shard.groups,
        )
        mine.copy_(shard_of(whole, rows, tp_rank, stage_tp))
    return groups


def make(
    w,
    mode,
    rank,
    name,
    *,
    split=False,
    ring=False,
    stages=STAGES,
    stage_tp=1,
    tp_rank=0,
    tp=TP,
    dsa_layers=None,
    page_tokens=PAGE_TOKENS,
    replica="",
    tp_prefill=False,
    dflash=0,
):
    """A RaidenPoolTransfer with its state link: stage ``rank`` of the prefill,
    or attention-TP rank ``rank`` of the decode, with ``split`` on a split
    cache and ``ring`` with a raw ring, in a ring engine of its own. With
    ``stage_tp`` > 1 the prefill worker is attention-TP rank ``tp_rank`` of
    stage ``rank``; ``tp`` is the decode's attention TP. A prefill
    ``replica`` (an attention-DP rank) names its own controllers and holds
    its own bytes. With ``tp_prefill`` the prefill worker is attention-TP rank
    ``rank`` of a ``tp``-rank prefill without stages: every layer's pages
    whole, random per rank, and its heads' share of every state row.
    ``dflash`` as for pools()."""
    producer = mode == PREFILL
    t = object.__new__(pl.RaidenPoolTransfer)
    if producer and tp_prefill:
        mgr = harness.Manager(mode, 0, 1, w.bus, name)
        mgr.attn_tp_size, mgr.attn_tp_rank = tp, rank
        groups = pools(
            range(8),
            tp,
            draft=not dflash,
            seed=100 + rank,
            dsa_layers=dsa_layers,
            page_tokens=page_tokens,
            dflash=dflash,
        )
    elif producer:
        mgr = harness.Manager(mode, rank, len(stages), w.bus, name)
        draft = rank == len(stages) - 1
        groups = pools(
            stages[rank],
            1,
            draft=draft,
            seed=100 + rank + (1000 * (1 + int(replica)) if replica else 0),
            dsa_layers=dsa_layers,
            page_tokens=page_tokens,
        )
        if stage_tp > 1:
            # The stage's pools at full width, which its ranks hold shares of.
            t.reference = groups
            mgr.attn_tp_size, mgr.attn_tp_rank = stage_tp, tp_rank
            t.stage_tp = stage_tp
            groups = stage_rank_pools(
                groups,
                stages[rank],
                stage_tp,
                tp_rank,
                draft=draft,
                dsa_layers=dsa_layers,
                page_tokens=page_tokens,
            )
    else:
        mgr = harness.Manager(mode, 0, 1, w.bus, name)
        mgr.attn_tp_size, mgr.attn_tp_rank = tp, rank
        groups = pools(
            range(8),
            tp,
            draft=not dflash,
            shard_rank=rank if split else None,
            ring=ring,
            dsa_layers=dsa_layers,
            page_tokens=page_tokens,
            dflash=dflash,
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
    if producer and tp_prefill:
        t._split_among_ranks()
    t.client_type = w.client_type
    t._init_overlap_state()
    t.executor = harness.SyncExecutor()
    t.hbm_mem_type = 2
    t.sent, t.replies, t.release_requests, t.receives = {}, {}, {}, {}
    t.cleared, t.done_send, t.done_recv, t.failed, t.retired = (set() for _ in range(5))
    role = "p" if producer else "d"
    t.controller = f"{role}kv{replica}"

    def fields(replica, controller):
        return dict(
            job_name="sglang",
            job_replica_id=controller,
            data_name="prefill" if producer else "decode",
            data_replica_idx=replica,
        )

    t.unit_fields = fields(t.rank, t.controller)
    t.unit = SimpleNamespace(**t.unit_fields)
    t.client = w.client_type(t.controller)
    ranks = [t.rank] if producer else range(tp)
    t.dst_units = [SimpleNamespace(**fields(r, t.controller)) for r in ranks]
    t.max_blocks = PAGES
    t.admission = StagingAdmission(4 * PAGES, 4)
    t.engine = Engine(t.tensors)
    link = ps.SideLink(
        family=ps.STATE,
        pools=state_pools,
        tensors=list(t.groups.state),
        controller=f"{role}state{replica}",
        unit_fields=fields(t.rank, f"{role}state{replica}"),
        dst_units=[
            SimpleNamespace(**fields(r, f"{role}state{replica}")) for r in ranks
        ],
        max_blocks=1,
        slots=4,
        hold_undeclared=not producer,
    )
    link.client = w.client_type(link.controller)
    link.executor = None if producer else harness.SyncExecutor()
    link.engine = Engine(link.tensors)
    t.side = link
    w.kv.add(t.unit, dict(zip((p["tag"] for p in t.pools), t.tensors)), t.engine)
    w.state.add(link.unit, dict(zip(link.tags, link.tensors)), link.engine)
    if ring_pools:
        t.ring = pr.RingLink(
            pools=ring_pools,
            tensors=ring_tensors,
            controller="dring",
            unit_fields=fields(t.rank, "dring"),
            dst_units=[SimpleNamespace(**fields(r, "dring")) for r in ranks],
            slots=4,
            blocks=pr.staging_blocks(ring_pools, PAGES),
        )
        t.ring.executor = harness.SyncExecutor()
        t.ring.engine = Engine(ring_tensors)
        w.ringkv.add(t.ring.unit, dict(zip(t.ring.tags, ring_tensors)), t.ring.engine)
    return t


def paged(t):
    """A worker's page pools with their tensors, on either engine that holds
    pages: the full-attention one and a decode's ring engine."""
    ring = [] if t.ring is None else zip(t.ring.pools, t.ring.tensors, strict=True)
    return [*zip(t.pools, t.tensors, strict=True), *ring]


@pytest.fixture(
    # TODO(#2441): add (True, False) "split-cache" and (True, True)
    # "split-cache-raw-ring" once a DCP decode splits its cache.
    params=[(False, False), (False, True)],
    ids=["whole-pages", "whole-pages-raw-ring"],
)
def world(request):
    return make_world(*request.param)


def make_world(split, ring):
    w = SimpleNamespace(
        bus={"queue": []}, kv=TpStore(), state=TpStore(), ringkv=TpStore()
    )
    w.split, w.ring = split, ring
    # Each role's controllers by address; only a decode has a ring store.
    TpStore.stores = w.stores = dict(
        pkv=w.kv, dkv=w.kv, pstate=w.state, dstate=w.state, dring=w.ringkv
    )
    w.client_type = lambda address: w.stores[address].client()
    w.stages = [make(w, PREFILL, stage, f"p{stage}") for stage in range(len(STAGES))]
    w.decodes = [
        make(w, DECODE, rank, f"d{rank}", split=w.split, ring=w.ring)
        for rank in range(TP)
    ]
    actors = {f"p{s}": t for s, t in enumerate(w.stages)}
    actors |= {f"d{r}": t for r, t in enumerate(w.decodes)}

    def pump():
        while w.bus["queue"]:
            name, frames = w.bus["queue"].pop(0)
            actors[name].on_message(frames)

    w.pump = pump
    # As the bootstrap lists a pipeline prefill: one worker per stage.
    w.infos = [
        dict(pp_rank=s, rank_ip=t.manager.local_ip, rank_port=t.manager.rank_port)
        for s, t in enumerate(w.stages)
    ]
    return w


def shard_of(row, shard, rank, tp=TP):
    """Attention-TP rank ``rank``'s share, of ``tp``, of the full-width state
    ``row``."""
    axis = shard.axis
    if shard.groups is None:
        return row.chunk(tp, dim=axis)[rank]
    return torch.cat(
        [g.chunk(tp, dim=axis)[rank] for g in row.split(shard.groups, dim=axis)],
        dim=axis,
    )


def test_every_decode_rank_gets_each_stage_s_pages_and_its_state_shard(world):
    w = world
    src_pages, dst_pages = [5, 6, 7], [30, 21, 12]
    src_row, dst_row = 2, 3
    # Slot 1's ring page for the request's last token, its third page.
    ring_page = 1 * RING_PAGES + 2 % RING_PAGES
    for t in w.decodes:
        t.register_decode(
            ROOM,
            list(dst_pages),
            [dst_row],
            None,
            w.infos,
            ring_page=ring_page if w.ring else None,
        )
    w.pump()
    for t in w.stages:
        with t.manager._state_lock:
            t.manager._prefill.send_blocks[ROOM] = list(src_pages)
            t.manager._prefill.send_state_rows[ROOM] = [src_row]
        assert t.finalize_send(ROOM, None)
    w.pump()
    for t in w.decodes:
        assert t.maybe_start_pull(ROOM)
    for t in (*w.stages, *w.decodes):
        harness.poll(t)

    owner = {}
    for stage, t in enumerate(w.stages):
        for pool in t.pools:
            owner[pool["tag"]] = (stage, pool["tag"])
    for t in w.decodes:
        # Every page tag of the decode came from exactly one stage: the whole
        # page, or the rank's share of a split one, the slab of the page's
        # first axis the kernels read (mla_sparse/kv_shard.py).
        for pool, landed in paged(t):
            stage, tag = owner[pool["tag"]]
            src = w.kv.units[("pkv", stage)][0][tag]
            if pl.is_last_page_pool(tag):
                # Raw rows: only the last page, which holds the open pool, at
                # the request's last page or its ring page.
                assert bool(pool.get("ring_pages")) == w.ring, tag
                at = ring_page if w.ring else dst_pages[-1]
                expected = torch.zeros_like(landed)
                expected[at] = src[src_pages[-1]]
                assert torch.equal(blocks_of(landed), blocks_of(expected)), (
                    t.rank,
                    tag,
                )
                continue
            share = int(landed.shape[1])
            role = t.manager.attn_tp_rank % pool.get("shards", 1)
            expected = torch.zeros_like(landed)
            for s, d in zip(src_pages, dst_pages):
                expected[d] = src[s, role * share : (role + 1) * share]
            assert torch.equal(blocks_of(landed), blocks_of(expected)), (t.rank, tag)
            split = pl.pool_kind(tag).removeprefix("draft.") in ("mla.nope", "dsa.idx")
            assert (share < src.shape[1]) == (w.split and split), (t.rank, tag)
        # The ring of every DSA layer and of the draft is in the ring engine.
        rings = [] if t.ring is None else t.ring.tags
        assert not any(p.get("ring_pages") for p in t.pools)
        assert len(rings) == (len(DSA_LAYERS) + 1 if w.ring else 0), rings
        # Each state row is this rank's heads of the owning stage's row.
        for tag, landed, shard in zip(
            t.side.tags, t.groups.state, t.groups.state_shards, strict=True
        ):
            stage = next(s for s, p in enumerate(w.stages) if tag in p.side.tags)
            src = w.stages[stage].groups.state[w.stages[stage].side.tags.index(tag)]
            expected = torch.zeros_like(landed)
            expected[dst_row] = shard_of(src[src_row], shard, t.manager.attn_tp_rank)
            assert torch.equal(blocks_of(landed), blocks_of(expected)), (t.rank, tag)
    # Together the stages carry every pool of the decode, once.
    tags = [p["tag"] for t in w.stages for p in (*t.pools, *t.side.pools)]
    assert sorted(tags) == sorted(w.decodes[0]._pool_tags())
    # For a decode with a ring a stage registers its last page of raw rows as
    # the transfer's ring half, with its full-attention engine, and leaves it
    # out of the transfer itself; it completes both.
    ring_id = f"ring:{ROOM}"
    assert (ring_id in w.kv.registered) == w.ring
    for stage, t in enumerate(w.stages):
        last = [p["tag"] for p in t.pools if pl.is_last_page_pool(p["tag"])]
        _, entries = w.kv.registered[str(ROOM)][("pkv", stage)]
        own = [p["tag"] for p in t.pools if w.ring <= (p["tag"] not in last)]
        assert sorted(entry.tag for entry in entries) == sorted(own)
        if w.ring:
            block_ids, entries = w.kv.registered[ring_id][("pkv", stage)]
            assert block_ids == src_pages[-1:]
            assert sorted(entry.tag for entry in entries) == sorted(last)
            assert all(entry.block_ids == block_ids for entry in entries)
        assert ((ring_id, stage) in w.kv.completed) == w.ring
        assert not t.side.ring_registered
        assert str(ROOM) in t.manager._completed_send and not t.active(ROOM)
    for t in w.decodes:
        assert str(ROOM) in t.manager._completed_recv and not t.active(ROOM)
    assert not any(t.manager._failed for t in (*w.stages, *w.decodes))


def request(w, src_pages, dst_pages, ring_page=None, prefix_len=0):
    """One request up to the polls: the decode asks, every stage finishes its
    prefill, and the decode starts its transfers."""
    for t in w.decodes:
        t.register_decode(
            ROOM,
            list(dst_pages),
            [3],
            None,
            w.infos,
            ring_page=ring_page,
            prefix_len=prefix_len,
        )
    w.pump()
    for t in w.stages:
        with t.manager._state_lock:
            t.manager._prefill.send_blocks[ROOM] = list(src_pages)
            t.manager._prefill.send_state_rows[ROOM] = [2]
        assert t.finalize_send(ROOM, None)
    w.pump()
    for t in w.decodes:
        assert t.maybe_start_pull(ROOM)


def ring_pages_hold(w, src_page, ring_page):
    """Whether every decode rank's ring holds the stages' raw rows of
    ``src_page`` at ``ring_page``, and nothing else."""
    for d in w.decodes:
        for pool, landed in zip(d.ring.pools, d.ring.tensors, strict=True):
            stage = next(s for s in w.stages if pool["tag"] in s._pool_tags())
            src = stage.tensors[[p["tag"] for p in stage.pools].index(pool["tag"])]
            expected = torch.zeros_like(landed)
            expected[ring_page] = src[src_page]
            if not torch.equal(blocks_of(landed), blocks_of(expected)):
                return False
    return True


def test_a_decode_prefix_and_capped_transfers_still_fill_the_ring():
    """The decode holds the request's first two pages. Each stage moves the
    other three as a part of two pages and a closing transfer; the ring half
    goes with the closing transfer, which holds the request's last page."""
    w = make_world(False, True)
    src_pages, dst_pages, ring_page = [5, 6, 7, 8, 9], [12, 3, 17], 5
    for t in w.stages:
        t.max_transfer_pages = 2
    request(
        w,
        src_pages,
        dst_pages,
        ring_page=ring_page,
        prefix_len=2 * w.stages[0].manager.kv_args.page_size,
    )
    for _ in range(3):
        for t in (*w.stages, *w.decodes):
            harness.poll(t)
        w.pump()
        for t in w.decodes:
            t.maybe_start_pull(ROOM)
    for t in w.stages:
        assert [part["full"] for part in t.early[ROOM]["parts"]] == [src_pages[2:4]]
    assert {r for r in w.kv.registered if r.startswith("ring:")} == {f"ring:{ROOM}"}
    assert ring_pages_hold(w, src_pages[-1], ring_page)
    for t in w.stages:
        assert str(ROOM) in t.manager._completed_send and not t.side.ring_registered
    for t in w.decodes:
        assert str(ROOM) in t.manager._completed_recv and not t.active(ROOM)
    assert not any(t.manager._failed for t in (*w.stages, *w.decodes))


def test_a_failed_ring_half_fails_the_room():
    """The pages and the state land, the ring page does not: no worker reports
    the room as moved."""
    w = make_world(False, True)
    w.kv.fail.add(f"ring:{ROOM}")
    request(w, [5, 6, 7], [30, 21, 12], ring_page=3)
    for t in (*w.stages, *w.decodes):
        harness.poll(t)
    for t in w.decodes:
        assert all(not blocks_of(ring).any() for ring in t.ring.tensors)
    for t in (*w.stages, *w.decodes):
        assert t.manager._failed == {str(ROOM)}
        assert not t.manager._completed_send and not t.manager._completed_recv


def test_a_ring_half_that_has_not_landed_holds_the_room():
    """Rank 0 coordinates for every rank, so a rank's pages and state can land
    before its ring page: the room is not received until that lands too."""
    w = make_world(False, True)
    request(w, [5, 6, 7], [30, 21, 12], ring_page=3)
    late = w.decodes[1]
    held, late.ring.engine.received = late.ring.engine.received, []
    assert held == [f"ring:{ROOM}"]
    harness.poll(late)
    assert not late.manager._completed_recv and late.active(ROOM)
    late.ring.engine.received = held
    harness.poll(late)
    assert late.manager._completed_recv == {str(ROOM)} and not late.active(ROOM)


def test_an_unclaimed_ring_half_is_cancelled_with_its_transfer():
    """A room that expires before the decode claims it cancels the stage's
    transfer, its state twin and its ring half."""
    w = make_world(False, True)
    for t in w.decodes:
        t.register_decode(ROOM, [30, 21, 12], [3], None, w.infos, ring_page=3)
    w.pump()
    stage = w.stages[0]
    with stage.manager._state_lock:
        stage.manager._prefill.send_blocks[ROOM] = [5, 6, 7]
        stage.manager._prefill.send_state_rows[ROOM] = [2]
    assert stage.finalize_send(ROOM, None)
    assert stage.side.ring_registered == {str(ROOM)}
    assert {str(ROOM), f"ring:{ROOM}"} <= set(w.kv.registered)
    stage.sent[ROOM]["expires"] = 0.0
    harness.poll(stage)
    assert not {str(ROOM), f"ring:{ROOM}"} & set(w.kv.registered)
    assert f"state:{ROOM}" not in w.state.registered
    assert not stage.side.ring_registered and not stage.active(ROOM)
    assert stage.manager._failed == {str(ROOM)}


def test_a_decode_without_a_ring_gets_the_registrations_it_always_did():
    """Without a ring on the decode a stage registers every pool in the one
    transfer, the raw rows' last page among them, and nothing else; the
    decode's request says nothing of a ring."""
    w = make_world(False, False)
    src_pages = [5, 6, 7]
    request(w, src_pages, [30, 21, 12])
    assert set(w.kv.registered) == {str(ROOM)} and not w.ringkv.units
    for stage, t in enumerate(w.stages):
        assert all(
            set(consumer)
            == {
                "attn_tp_size",
                "attn_tp_rank",
                "page_shards",
                "prefix_len",
                "pool_count",
            }
            for consumer in t.replies[ROOM].values()
        )
        expected = pl.part_spans(
            t.pools,
            t.tensors,
            src_pages,
            [2],
            TP,
            t._total_kv_heads(),
            with_swa=True,
            page_shards=w.decodes[0]._page_shards(),
        )
        assert [entry.tag for entry in expected] != []
        assert any(pl.is_last_page_pool(entry.tag) for entry in expected)
        assert w.kv.registered[str(ROOM)][("pkv", stage)] == (src_pages, expected)
        assert not t.side.ring_registered


def test_a_ring_and_the_pages_do_not_share_an_engine():
    """What tpu-sync refuses at startup, and the fake engine with it: a ring
    of slots * ring pages blocks beside pools of one block per page."""
    groups = pools(range(8), TP, draft=True, ring=True)
    with pytest.raises(RuntimeError, match="has major dimension"):
        Engine(list(groups.full))
    kv, _ = ps.split_manifest(pl.pool_manifest(groups, TP))
    kv, tensors, ring_pools, ring_tensors = pr.split(kv, list(groups.full))
    Engine(tensors), Engine(ring_tensors)
    assert [pool["storage_index"] for pool in kv] == list(range(len(kv)))
    assert [(pool["tag"], pool["storage_index"]) for pool in ring_pools] == [
        *((f"dsa.raw.l{layer}", i) for i, layer in enumerate(DSA_LAYERS)),
        ("draft.dsa.raw.l0", len(DSA_LAYERS)),
    ]
    assert {int(ring.shape[0]) for ring in ring_tensors} == {RING_SLOTS * RING_PAGES}


def test_a_long_request_moves_as_capped_transfers():
    """Per-transfer page cap 2: five pages move as two
    parts of two pages and a closing transfer of the last one, which also
    carries the raw rows and the state."""
    # TODO(#2441): also with a split decode cache, make_world(True, False).
    w = make_world(False, False)
    src_pages, dst_pages = [5, 6, 7, 8, 9], [30, 21, 12, 3, 17]
    for t in w.stages:
        t.max_transfer_pages = 2
    for t in w.decodes:
        t.register_decode(ROOM, list(dst_pages), [3], None, w.infos)
    w.pump()
    for t in w.stages:
        with t.manager._state_lock:
            t.manager._prefill.send_blocks[ROOM] = list(src_pages)
            t.manager._prefill.send_state_rows[ROOM] = [2]
        assert t.finalize_send(ROOM, None)
        assert [part["start"] for part in t.early[ROOM]["parts"]] == [0, 2]
        assert t.sent[ROOM]["full"] == src_pages[4:]
    w.pump()
    # A decode starts what was announced, then what its landing unblocks.
    for _ in range(3):
        for t in w.decodes:
            t.maybe_start_pull(ROOM)
        for t in (*w.stages, *w.decodes):
            harness.poll(t)
        w.pump()
    for stage, t in enumerate(w.stages):
        for tag in (pool["tag"] for pool in t.pools):
            src = w.kv.units[("pkv", stage)][0][tag]
            for d in w.decodes:
                pool = next(p for p in d.pools if p["tag"] == tag)
                landed = d.tensors[d.pools.index(pool)]
                share = int(landed.shape[1])
                role = d.manager.attn_tp_rank % pool.get("shards", 1)
                moved = (
                    [(src_pages[-1], dst_pages[-1])]
                    if pl.is_last_page_pool(tag)
                    else zip(src_pages, dst_pages)
                )
                expected = torch.zeros_like(landed)
                for s, dst in moved:
                    expected[dst] = src[s, role * share : (role + 1) * share]
                assert torch.equal(blocks_of(landed), blocks_of(expected)), (
                    tag,
                    d.rank,
                )
    for t in w.decodes:
        assert str(ROOM) in t.manager._completed_recv
    assert not any(t.manager._failed for t in (*w.stages, *w.decodes))


@pytest.mark.parametrize("decode_asks_first", [True, False])
def test_a_decode_prefix_stays_and_the_rest_moves(decode_asks_first):
    """A decode that holds the request's first two pages (its radix cache)
    registers the other three, and each stage sends those: here as a part of
    two pages and a closing transfer of the last one, with the raw rows and
    the state. A stage may close before the decode's request reaches it."""
    # TODO(#2441): also with a split decode cache, make_world(True, False).
    w = make_world(False, False)
    src_pages, dst_pages = [5, 6, 7, 8, 9], [12, 3, 17]
    prefix_len = 2 * w.stages[0].manager.kv_args.page_size
    for t in w.stages:
        t.max_transfer_pages = 2

    def ask():
        for t in w.decodes:
            t.register_decode(
                ROOM, list(dst_pages), [3], None, w.infos, prefix_len=prefix_len
            )
        w.pump()

    def close():
        for t in w.stages:
            with t.manager._state_lock:
                t.manager._prefill.send_blocks[ROOM] = list(src_pages)
                t.manager._prefill.send_state_rows[ROOM] = [2]
            assert t.finalize_send(ROOM, None)
        w.pump()

    for step in (ask, close) if decode_asks_first else (close, ask):
        step()
    for t in w.stages:
        assert [(part["start"], part["full"]) for part in t.early[ROOM]["parts"]] == [
            (0, src_pages[2:4])
        ]
        assert (t.sent[ROOM]["start"], t.sent[ROOM]["full"]) == (2, src_pages[4:])
    for _ in range(3):
        for t in w.decodes:
            t.maybe_start_pull(ROOM)
        for t in (*w.stages, *w.decodes):
            harness.poll(t)
        w.pump()
    for stage, t in enumerate(w.stages):
        for tag in (pool["tag"] for pool in t.pools):
            src = w.kv.units[("pkv", stage)][0][tag]
            for d in w.decodes:
                pool = next(p for p in d.pools if p["tag"] == tag)
                landed = d.tensors[d.pools.index(pool)]
                share = int(landed.shape[1])
                role = d.manager.attn_tp_rank % pool.get("shards", 1)
                moved = (
                    [(src_pages[-1], dst_pages[-1])]
                    if pl.is_last_page_pool(tag)
                    else zip(src_pages[2:], dst_pages)
                )
                expected = torch.zeros_like(landed)
                for s, dst in moved:
                    expected[dst] = src[s, role * share : (role + 1) * share]
                assert torch.equal(blocks_of(landed), blocks_of(expected)), (
                    tag,
                    d.rank,
                )
    for t in w.decodes:
        assert str(ROOM) in t.manager._completed_recv
    assert not any(t.manager._failed for t in (*w.stages, *w.decodes))


@pytest.mark.parametrize("case", ["early parts", "half a page", "whole request"])
def test_a_decode_prefix_the_stages_cannot_leave_out_fails_the_room(case):
    # TODO(#2441): also with a split decode cache, make_world(True, False).
    w = make_world(False, False)
    page = w.stages[0].manager.kv_args.page_size
    prefix_len = {
        "early parts": page,
        "half a page": page // 2,
        "whole request": 2 * page,
    }[case]
    for t in w.stages:
        t.early_parts = case == "early parts"
    for t in w.decodes:
        t.register_decode(ROOM, [12], [3], None, w.infos, prefix_len=prefix_len)
    if case != "whole request":
        # Refused as the decode's request arrives; the manager fails the room.
        with pytest.raises(ValueError, match="prefix"):
            w.pump()
        return
    w.pump()
    for t in w.stages:
        with t.manager._state_lock:
            t.manager._prefill.send_blocks[ROOM] = [5, 6]
            t.manager._prefill.send_state_rows[ROOM] = [2]
        assert not t.finalize_send(ROOM, None)
        assert t.manager._failed


def test_stage_and_decode_fingerprints_agree():
    layout = tp_test.natural_layout
    prints = set()
    for groups, tp in (
        (pools(STAGES[0], 1, draft=False), 1),
        (pools(STAGES[1], 1, draft=True), 1),
        (pools(range(8), TP, draft=True), TP),
        # TODO(#2441): and a rank of a split decode cache, with and without
        # a raw ring: pools(range(8), TP, draft=True, shard_rank=1[, ring=True]).
    ):
        kv, state = ps.split_manifest(pl.pool_manifest(groups, tp))
        prints.add(
            tuple(
                pl.layout_fingerprint(pools_, tensors, layout, ships_pd_hidden=False)
                for pools_, tensors in ((kv, groups.full), (state, groups.state))
            )
        )
    assert len(prints) == 1


@needs_split_cache
def test_a_split_share_must_be_one_byte_range():
    groups = pools(range(8), TP, draft=True, shard_rank=1)
    kv, _ = ps.split_manifest(pl.pool_manifest(groups, TP))

    def tiled_tokens(tensor):  # a tile that reaches the page's token axis
        return tuple(reversed(range(tensor.dim()))), ((8, 4, 128),), None

    with pytest.raises(ValueError, match="one byte range"):
        pl.layout_fingerprint(kv, groups.full, tiled_tokens, ships_pd_hidden=False)


def test_a_decode_with_a_raw_ring_must_name_its_ring_page():
    w = make_world(False, True)
    with pytest.raises(ValueError, match="names no raw ring page"):
        w.decodes[0].register_decode(ROOM, [30], [3], None, w.infos)


def test_the_decode_names_the_ring_page_of_the_request_s_last_token():
    from sglang_tpu.disaggregation.raiden import raw_ring_hooks

    split = TpuSplitMLATokenToKVPool.__new__(TpuSplitMLATokenToKVPool)
    split.page_size, split.raw_ring_pages_cnt = PAGE_TOKENS, RING_PAGES
    queue = SimpleNamespace(token_to_kv_pool=split)
    decode_req = SimpleNamespace(
        kv_receiver=SimpleNamespace(raw_ring_page=None),
        req=SimpleNamespace(kv=SimpleNamespace(req_pool_idx=3)),
    )
    calls = []
    raw_ring_hooks._send_kv_metadata(
        lambda *a, **k: calls.append((a, k)),
        queue,
        decode_req,
        [1, 2, 3],
        PAGE_TOKENS,
        receive_rows=(0, 2 * PAGE_TOKENS + 5),
    )
    # Token 2 * PAGE_TOKENS + 4 is on the request's third page: ring page 0 of slot 3.
    assert decode_req.kv_receiver.raw_ring_page == 3 * RING_PAGES + 0
    assert len(calls) == 1 and calls[0][0][1] is decode_req


def test_only_a_pipeline_transfer_decode_keeps_a_raw_ring():
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.tpu_platform import _validate_kpool_raw_ring

    def cfg(mode):
        return SimpleNamespace(
            disaggregation_mode=mode,
            disaggregation_transfer_backend="raiden",
            enable_prefill_cp=False,
            chunked_prefill_size=4096,
        )

    with tpu_envs.SGLANG_TPU_DSA_KPOOL_RAW_RING.override(True):
        with tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.override(True):
            _validate_kpool_raw_ring(cfg("decode"))
            with pytest.raises(ValueError, match="--disaggregation-mode 'prefill'"):
                _validate_kpool_raw_ring(cfg("prefill"))
        with pytest.raises(ValueError, match="--disaggregation-mode 'decode'"):
            _validate_kpool_raw_ring(cfg("decode"))


@needs_split_cache
def test_a_split_prefill_is_refused():
    t = object.__new__(pl.RaidenPoolTransfer)
    t.manager = SimpleNamespace(attn_tp_size=TP)
    t.producer = True
    groups = pools(range(8), TP, draft=True, shard_rank=0)
    t.pools, _ = ps.split_manifest(pl.pool_manifest(groups, TP))
    t.pools = [p for p in t.pools if pl.is_replicated_pool(p["tag"])]
    with pytest.raises(NotImplementedError, match="split across ranks"):
        t._check_pools(None)


def test_state_family_destination_filters_only_tags():
    from sglang_tpu.disaggregation.raiden.pool_side_engine import STATE

    link = SimpleNamespace(
        pools=[
            {"tag": "mamba.conv.l0"},
            {"tag": "mamba.ssm.l0"},
            {"tag": "mamba.conv.l4"},
        ]
    )
    dst = STATE.destination(link, [7], 1, only_tags={"mamba.conv.l0", "mamba.ssm.l0"})
    assert dst["transfer_pool_tags"] == ["mamba.conv.l0", "mamba.ssm.l0"]
    assert dst["dst_device_block_ids"] == [7, 7]


def test_state_shard_spans_rejects_non_divisible_width():
    bad_pools = [
        {
            "tag": "mamba.ssm.l0",
            "shard": {"dim": 6, "unit_bytes": 4, "outer": 1, "groups": None},
        }
    ]
    with pytest.raises(ValueError, match="not divisible by decode attention TP"):
        ps.state_shard_spans(bad_pools, [0], rank=0, workers=1, dst_attn_tp=4)


def test_state_shard_spans_replicated_head_granularity_groups():
    from sglang_tpu.disaggregation.raiden.pool_spans import StateShard

    # Replicated Q/K head-granularity conv groups: 2 Q/K heads (width 8, head_dim 4)
    # and 8 V heads (width 32, head_dim 4) -> full_dim=48, TP=4 local_dim=4+4+8=16.
    groups = [(8, 4), (8, 4), (32, 4)]
    shard = StateShard(kind="conv", layer_id=0, axis=1, groups=groups)
    src_pools = pl.state_pools(
        SimpleNamespace(
            state=[torch.zeros(2, 3, 48, dtype=torch.bfloat16)],
            state_shards=[shard],
        ),
        attn_tp_size=1,
    )
    assert src_pools[0]["shard"]["groups"] == [[8, 4], [8, 4], [32, 4]]

    # Scatter PP TP=1 -> TP=4: pairs of decode ranks (0,1) and (2,3) receive the
    # same Q/K head slice while each rank receives its distinct V slice.
    entries = ps.state_shard_spans(src_pools, [0], rank=0, workers=1, dst_attn_tp=4)
    by_dst = {}
    for sp in entries[0].spans:
        by_dst.setdefault(sp.dst_unit_ordinal, []).append(
            (sp.src_offset_bytes, sp.dst_offset_bytes, sp.size_bytes)
        )
    assert by_dst[0] == [(0, 0, 8), (16, 8, 8), (32, 16, 16)]
    assert by_dst[1] == [(0, 0, 8), (16, 8, 8), (48, 16, 16)]
    assert by_dst[2] == [(8, 0, 8), (24, 8, 8), (64, 16, 16)]
    assert by_dst[3] == [(8, 0, 8), (24, 8, 8), (80, 16, 16)]

    # Aggregation TP=4 -> TP=1: only one rank per replicated Q/K pair writes Q/K.
    agg_pools = pl.state_pools(
        SimpleNamespace(
            state=[torch.zeros(2, 3, 16, dtype=torch.bfloat16)],
            state_shards=[shard],
        ),
        attn_tp_size=4,
    )
    agg_even = ps.state_shard_spans(agg_pools, [0], rank=0, workers=4, dst_attn_tp=1)
    agg_odd = ps.state_shard_spans(agg_pools, [0], rank=1, workers=4, dst_attn_tp=1)
    assert [
        (s.src_offset_bytes, s.dst_offset_bytes, s.size_bytes)
        for s in agg_even[0].spans
    ] == [(0, 0, 8), (8, 16, 8), (16, 32, 16)]
    assert [
        (s.src_offset_bytes, s.dst_offset_bytes, s.size_bytes) for s in agg_odd[0].spans
    ] == [(16, 48, 16)]


def test_decode_early_parts_rejected_with_decode_radix_cache():
    from unittest.mock import patch

    from sglang_tpu.envs import envs as tpu_envs

    t = object.__new__(pl.RaidenPoolTransfer)
    t.producer = False
    t.stripe = None
    with (
        tpu_envs.SGLANG_RAIDEN_PIPELINE_EARLY_PARTS.override(True),
        patch.object(
            pl,
            "get_disagg",
            return_value=SimpleNamespace(disaggregation_decode_enable_radix_cache=True),
        ),
        pytest.raises(ValueError, match="SGLANG_RAIDEN_PIPELINE_EARLY_PARTS"),
    ):
        t._init_overlap_state()


def test_producer_notifies_peer_on_prefix_error():
    import json

    from sglang_tpu.disaggregation.raiden.serde import MessageTag

    w = make_world(False, False)
    w.stages[0].early_parts = True
    failed = []
    w.stages[0].manager._reply_room_failed = lambda **kw: failed.append(kw)
    msg = [
        MessageTag.PIPELINE_REQ,
        str(ROOM).encode(),
        b"tcp://decode:1234",
        json.dumps({"prefix_len": PAGE_TOKENS}).encode(),
    ]
    with pytest.raises(ValueError, match="prefix"):
        w.stages[0].on_message(msg)
    assert len(failed) == 1
    assert failed[0]["room"] == ROOM
    assert failed[0]["endpoint"] == "tcp://decode:1234"
    assert "prefix" in failed[0]["reason"]


def test_pd_configs_pair_dp_prefill_with_tp_decode_and_scale_max_tokens(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[5]))
    from benchmark.tpu.recipe.configs.glm_5_3_flash import pd, pd_pp8_tp8

    # Attention TP differs, so both engines move the request as a pool transfer.
    prefill, decode = pd.roles(prefill_dp=True, decode_dp=False)
    assert prefill["server_args"]["enable_dp_attention"]
    assert "enable_dp_attention" not in decode["server_args"]
    for role in (prefill, decode):
        assert role["runtime_env"]["SGLANG_RAIDEN_PIPELINE_TRANSFER"] == "1"
    for cfg in (pd_pp8_tp8.PREFILL_CONFIG, pd_pp8_tp8.DECODE_CONFIG):
        assert (
            cfg["server_args"]["max_total_tokens"]
            >= cfg["server_args"]["context_length"]
        )


@pytest.mark.parametrize("decode_asks_first", [True, False])
def test_auto_split_caps_closing_transfer_at_copy_limit(monkeypatch, decode_asks_first):
    """Without any manual env var, closing transfers automatically split into
    parts that stay under _TPU_SYNC_MAX_TRANSFER_COPIES."""
    w = make_world(False, False)
    total_pools = len(w.decodes[0].pools)
    dst_tp = len(w.decodes)
    # Cap at exactly 2 pages per transfer part.
    monkeypatch.setattr(pl, "_TPU_SYNC_MAX_TRANSFER_COPIES", 2 * total_pools * dst_tp)
    src_pages = [5, 6, 7, 8, 9]
    dst_pages = [12, 3, 17, 1, 8]

    def ask():
        for t in w.decodes:
            t.register_decode(ROOM, list(dst_pages), [3], None, w.infos)
        w.pump()

    def close():
        for t in w.stages:
            with t.manager._state_lock:
                t.manager._prefill.send_blocks[ROOM] = list(src_pages)
                t.manager._prefill.send_state_rows[ROOM] = [2]
            assert t.finalize_send(ROOM, None)
        w.pump()

    (ask(), close()) if decode_asks_first else (close(), ask())
    for t in w.stages:
        assert [part["start"] for part in t.early[ROOM]["parts"]] == [0, 2]
        assert t.sent[ROOM]["full"] == src_pages[4:]


def test_full_decode_prefix_hit_allowed_without_state():
    """skip == len(full) is rejected for state models (moves_state=True) but
    allowed for non-state PP->TP models."""
    w = make_world(False, False)
    stage = w.stages[0]
    stage.side = None  # non-state PP->TP model
    assert not stage.moves_state
    page = stage.manager.kv_args.page_size
    stage.replies[ROOM] = {"tcp://d0:1": {"attn_tp_size": 2, "prefix_len": 2 * page}}
    with stage.manager._state_lock:
        stage._close(ROOM, [5, 6], [], b"")
    assert stage.sent[ROOM]["full"] == []
    with pytest.raises(ValueError, match="prefix"):
        with stage.manager._state_lock:
            stage._close(ROOM, [5], [], b"")


def test_later_decode_rank_prefix_disagreement_rejected():
    import json

    from sglang_tpu.disaggregation.raiden.serde import MessageTag

    w = make_world(False, False)
    stage = w.stages[0]
    failed = []
    stage.manager._reply_room_failed = lambda **kw: failed.append(kw)
    stage.on_message(
        [
            MessageTag.PIPELINE_REQ,
            str(ROOM).encode(),
            b"tcp://decode0:1234",
            json.dumps({"attn_tp_size": 2, "prefix_len": 0}).encode(),
        ]
    )
    with pytest.raises(ValueError, match="disagree on their prefix"):
        stage.on_message(
            [
                MessageTag.PIPELINE_REQ,
                str(ROOM).encode(),
                b"tcp://decode1:1234",
                json.dumps({"attn_tp_size": 2, "prefix_len": PAGE_TOKENS}).encode(),
            ]
        )


# ----- pipeline stages of several attention-TP ranks ----------------------

DECODE_TP = 8
# 128 tokens: eight ranks' shares each hold whole indexer pools.
TP_STAGE_PAGE_TOKENS = 128
# (stage layers, attention-TP ranks per stage, the model's DSA layers): every
# stage ends on a DSA layer, so each holds pages and state.
TP_STAGE_LAYOUTS = {
    "pp4-tp2": ([range(0, 2), range(2, 4), range(4, 6), range(6, 8)], 2, [1, 3, 5, 7]),
    "pp2-tp4": (STAGES, 4, DSA_LAYERS),
}


def make_tp_stage_world(layout, split, ring):
    """A prefill of tensor-parallel stages and a TP8 decode. ``w.stages`` are
    the prefill's workers by transfer rank, stage by stage."""
    stages, stage_tp, dsa_layers = TP_STAGE_LAYOUTS[layout]
    w = SimpleNamespace(
        bus={"queue": []}, kv=TpStore(), state=TpStore(), ringkv=TpStore()
    )
    w.split, w.ring, w.stage_tp, w.dsa_layers = split, ring, stage_tp, dsa_layers
    w.layers = stages
    TpStore.stores = w.stores = dict(
        pkv=w.kv, dkv=w.kv, pstate=w.state, dstate=w.state, dring=w.ringkv
    )
    w.client_type = lambda address: w.stores[address].client()
    w.stages = [
        make(
            w,
            PREFILL,
            stage,
            f"p{stage}.{tp_rank}",
            stages=stages,
            stage_tp=stage_tp,
            tp_rank=tp_rank,
            dsa_layers=dsa_layers,
            page_tokens=TP_STAGE_PAGE_TOKENS,
        )
        for stage in range(len(stages))
        for tp_rank in range(stage_tp)
    ]
    assert [t.rank for t in w.stages] == list(range(len(stages) * stage_tp))
    w.decodes = [
        make(
            w,
            DECODE,
            rank,
            f"d{rank}",
            split=split,
            ring=ring,
            tp=DECODE_TP,
            dsa_layers=dsa_layers,
            page_tokens=TP_STAGE_PAGE_TOKENS,
        )
        for rank in range(DECODE_TP)
    ]
    actors = {t.manager.bus[_endpoint(t)]: t for t in (*w.stages, *w.decodes)}

    def pump():
        while w.bus["queue"]:
            name, frames = w.bus["queue"].pop(0)
            actors[name].on_message(frames)

    w.pump = pump
    # As the bootstrap lists such a prefill for a pipeline-transfer decode
    # (RaidenKVManager._resolve_rank_mapping): every rank of every stage,
    # attention-TP rank by rank, the later stages first.
    w.infos = [
        dict(
            pp_rank=t.manager.pp_rank,
            rank_ip=t.manager.local_ip,
            rank_port=t.manager.rank_port,
        )
        for tp_rank in range(stage_tp)
        for t in reversed(w.stages)
        if t.manager.attn_tp_rank == tp_rank
    ]
    return w


def _endpoint(t):
    return f"tcp://{t.manager.local_ip}:{t.manager.rank_port}"


def bytes_of(tensor):
    return tensor.contiguous().view(torch.uint8)


def sends_pages(t):
    return t.manager.attn_tp_rank == 0


def tp_stage_request(w, src_pages, dst_pages, *, ring_page=None, prefix_len=0):
    """One request up to the polls, with each prefill rank's state in row 2
    and the decode's in row 3."""
    for t in w.decodes:
        t.register_decode(
            ROOM,
            list(dst_pages),
            [3],
            None,
            w.infos,
            ring_page=ring_page,
            prefix_len=prefix_len,
        )
    w.pump()
    for t in w.stages:
        with t.manager._state_lock:
            t.manager._prefill.send_blocks[ROOM] = list(src_pages)
            t.manager._prefill.send_state_rows[ROOM] = [2]
        assert t.finalize_send(ROOM, None)
    w.pump()
    for t in w.decodes:
        t.maybe_start_pull(ROOM)


def settle(w, rounds=3):
    for _ in range(rounds):
        for t in (*w.stages, *w.decodes):
            harness.poll(t)
        w.pump()
        for t in w.decodes:
            t.maybe_start_pull(ROOM)


def paged(t):
    """Every page pool of ``t`` with its backing tensor (plus any ring pool)."""
    return list(zip(t.pools, t.tensors))


def assert_decode_holds(w, moved, *, last, ring_page, src_row=2, dst_row=3):
    """Every decode rank holds, of every stage: the pages ``moved`` (source
    page, decode page) whole or its share of a split one, the raw rows of the
    source page ``last[0]`` at its ring page or at decode page ``last[1]``, and
    its own heads of the stage's full-width state row."""
    ratio = DECODE_TP // w.stage_tp
    for d in w.decodes:
        d_rank = d.manager.attn_tp_rank
        for pool, landed in paged(d):
            tag = pool["tag"]
            owners = [t for t in w.stages if tag in t._pool_tags()]
            # Every rank of the owning stage holds the pool; they hold the same.
            assert len(owners) == w.stage_tp, tag
            assert len({t.manager.pp_rank for t in owners}) == 1, tag
            src = owners[0].reference.full[
                [p["tag"] for p in pl.pool_manifest(owners[0].reference, 1)].index(tag)
            ]
            expected = torch.zeros_like(landed)
            if pl.is_last_page_pool(tag):
                assert bool(pool.get("ring_pages")) == w.ring, tag
                expected[ring_page if w.ring else last[1]] = src[last[0]]
            else:
                share = int(landed.shape[1])
                role = d_rank % pool.get("shards", 1)
                for s, dst in moved:
                    expected[dst] = src[s, role * share : (role + 1) * share]
            assert torch.equal(blocks_of(landed), blocks_of(expected)), (d_rank, tag)
        for tag, landed, shard in zip(
            d.side.tags, d.groups.state, d.groups.state_shards, strict=True
        ):
            owners = [t for t in w.stages if tag in t.side.tags]
            assert len(owners) == w.stage_tp, tag
            reference = owners[0].reference
            whole = reference.state[owners[0].side.tags.index(tag)]
            expected = torch.zeros_like(landed)
            # Byte for byte the rank's heads of the full-width row, which the
            # stage's ranks hold in shares.
            expected[dst_row] = shard_of(whole[src_row], shard, d_rank, DECODE_TP)
            assert torch.equal(blocks_of(landed), blocks_of(expected)), (d_rank, tag)
            # It came from the one stage rank that holds this rank's heads.
            holder = owners[d_rank // ratio]
            assert holder.manager.attn_tp_rank == d_rank // ratio
            row = holder.groups.state[holder.side.tags.index(tag)][src_row]
            local = SimpleNamespace(
                axis=shard.axis,
                groups=shard.groups and [g // w.stage_tp for g in shard.groups],
            )
            piece = shard_of(row, local, d_rank % ratio, ratio)
            assert torch.equal(bytes_of(landed[dst_row]), bytes_of(piece)), (
                d_rank,
                tag,
            )


@pytest.fixture(params=sorted(TP_STAGE_LAYOUTS))
def layout(request):
    return request.param


@pytest.mark.parametrize(
    "split,ring",
    [
        (False, False),
        (False, True),
        pytest.param(True, False, marks=needs_split_cache),
        pytest.param(True, True, marks=needs_split_cache),
    ],
    ids=[
        "whole-pages",
        "whole-pages-raw-ring",
        "split-cache",
        "split-cache-raw-ring",
    ],
)
def test_tensor_parallel_stages_feed_every_decode_rank(layout, split, ring):
    """P: PP4 x TP2 or PP2 x TP4 -> D: TP8. Rank 0 of each stage sends the
    stage's pages to all eight decode ranks and its last page of raw rows, to
    the ring if the decode has one; the stage's other ranks register nothing
    of them; every rank sends its heads' share of the stage's state rows to
    the decode ranks that hold those heads."""
    w = make_tp_stage_world(layout, split, ring)
    src_pages, dst_pages = [5, 6, 7], [30, 21, 12]
    ring_page = 1 * RING_PAGES + 2 % RING_PAGES
    tp_stage_request(w, src_pages, dst_pages, ring_page=ring_page if ring else None)
    for t in (*w.stages, *w.decodes):
        harness.poll(t)
    assert_decode_holds(
        w,
        list(zip(src_pages, dst_pages)),
        last=(src_pages[-1], dst_pages[-1]),
        ring_page=ring_page,
    )
    # The stages together carry every pool of the decode, each stage's ranks
    # the same pools.
    by_stage = {}
    for t in w.stages:
        by_stage.setdefault(t.manager.pp_rank, []).append(sorted(t._pool_tags()))
    assert all(len({tuple(tags) for tags in ranks}) == 1 for ranks in by_stage.values())
    assert sorted(tag for ranks in by_stage.values() for tag in ranks[0]) == sorted(
        w.decodes[0]._pool_tags()
    )
    senders = {t.rank for t in w.stages if sends_pages(t)}
    assert senders == set(range(0, len(w.stages), w.stage_tp))
    # Every byte of every page came from a stage's rank 0, and every stage
    # rank sent state.
    page_sources = set().union(
        *(ranks for blocks in w.kv.sources.values() for ranks in blocks.values())
    )
    assert page_sources == senders
    state_sources = set().union(
        *(ranks for blocks in w.state.sources.values() for ranks in blocks.values())
    )
    assert state_sources == {t.rank for t in w.stages}
    ring_id = f"ring:{ROOM}"
    for t in w.stages:
        block_ids, entries = w.kv.registered[str(ROOM)][("pkv", t.rank)]
        if sends_pages(t):
            last = [p["tag"] for p in t.pools if pl.is_last_page_pool(p["tag"])]
            own = [p["tag"] for p in t.pools if ring <= (p["tag"] not in last)]
            assert block_ids == src_pages
            assert sorted(entry.tag for entry in entries) == sorted(own)
        else:
            # Named as a source of the transfer, with nothing to send.
            assert (block_ids, entries) == ([], [])
            # An empty registration is left to the controller.
            assert (str(ROOM), t.rank) not in w.kv.completed
        # Every rank is a source of the ring half; only a stage's rank 0 has
        # the last page of raw rows to send, the others register no block.
        assert (("pkv", t.rank) in w.kv.registered.get(ring_id, {})) == ring
        if ring:
            block_ids, entries = w.kv.registered[ring_id][("pkv", t.rank)]
            if sends_pages(t):
                assert block_ids == src_pages[-1:]
                assert sorted(e.tag for e in entries) == sorted(last)
            else:
                assert (block_ids, entries) == ([], [])
        assert ((ring_id, t.rank) in w.kv.completed) == (ring and sends_pages(t))
        # Each rank registered its own share of the state rows, and completed it.
        rows, entries = w.state.registered[f"state:{ROOM}"][("pstate", t.rank)]
        assert rows == [2] and sorted(e.tag for e in entries) == sorted(t.side.tags)
        ratio = DECODE_TP // w.stage_tp
        first = t.manager.attn_tp_rank * ratio
        assert {
            span.dst_unit_ordinal for entry in entries for span in entry.spans
        } == set(range(first, first + ratio))
        assert (f"state:{ROOM}", t.rank) in w.state.completed
        assert not t.side.ring_registered and not t.side.registered
        assert not t.side.ring_empty
        assert str(ROOM) in t.manager._completed_send and not t.active(ROOM)
    for t in w.decodes:
        assert str(ROOM) in t.manager._completed_recv and not t.active(ROOM)
    assert not any(t.manager._failed for t in (*w.stages, *w.decodes))


def test_a_ring_half_from_some_of_the_workers_is_refused(layout):
    """What tpu-sync refused on TPU: a ring half whose sources are only the
    ranks that send pages (transfer ranks 0, 2, 4, 6 of PP4 x TP2)."""
    w = make_tp_stage_world(layout, False, True)
    senders = lambda metas, tags: [
        m for m in metas if int(m["rank"]) % int(m["stage_tp"]) == 0
    ]
    with patch.object(pr, "_sources", senders):
        tp_stage_request(w, [5, 6, 7], [30, 21, 12], ring_page=3)
        for t in (*w.stages, *w.decodes):
            harness.poll(t)
    # Rank 0 coordinates for every rank: it fails the room, and no rank
    # reports the room as received.
    assert w.decodes[0].manager._failed == {str(ROOM)}
    assert not any(t.manager._completed_recv for t in w.decodes)
    assert all(not blocks_of(ring).any() for t in w.decodes for ring in t.ring.tensors)


def test_an_unclaimed_empty_ring_half_is_cancelled_with_its_transfer(layout):
    """A room that expires before the decode claims it: a rank that sends no
    page cancels its empty transfer, its state twin and its empty ring half."""
    w = make_tp_stage_world(layout, False, True)
    for t in w.decodes:
        t.register_decode(ROOM, [30, 21, 12], [3], None, w.infos, ring_page=3)
    w.pump()
    idle = next(t for t in w.stages if not sends_pages(t))
    with idle.manager._state_lock:
        idle.manager._prefill.send_blocks[ROOM] = [5, 6, 7]
        idle.manager._prefill.send_state_rows[ROOM] = [2]
    assert idle.finalize_send(ROOM, None)
    assert idle.side.ring_registered == idle.side.ring_empty == {str(ROOM)}
    assert w.kv.registered[f"ring:{ROOM}"] == {("pkv", idle.rank): ([], [])}
    idle.sent[ROOM]["expires"] = 0.0
    harness.poll(idle)
    assert not {str(ROOM), f"ring:{ROOM}"} & set(w.kv.registered)
    assert f"state:{ROOM}" not in w.state.registered
    assert not idle.side.ring_registered and not idle.side.ring_empty
    assert not idle.active(ROOM) and idle.manager._failed == {str(ROOM)}


def test_tensor_parallel_stages_announce_their_stage_width(layout):
    """A stage rank's READY says how many ranks its stage holds; the decode
    names every rank as a source of the transfer, of its state twin and of
    its ring half: tpu-sync takes source transfer ranks contiguous from zero
    only (TpStore.coordinate refuses others, as it does)."""
    w = make_tp_stage_world(layout, False, True)
    calls = []
    for store in (w.kv, w.state):
        inner = store.coordinate

        def coordinate(inner=inner, **kw):
            calls.append((kw["req_id"], [u.data_replica_idx for u in kw["src_units"]]))
            return inner(**kw)

        store.coordinate = coordinate
    tp_stage_request(w, [5, 6, 7], [30, 21, 12], ring_page=3)
    workers = list(range(len(w.stages)))
    assert dict(calls) == {
        str(ROOM): workers,
        f"state:{ROOM}": workers,
        f"ring:{ROOM}": workers,
    }
    for d in w.decodes:
        assert sorted(d.receives[ROOM].sources) == workers
        assert {m["stage_tp"] for m in d.receives[ROOM].sources.values()} == {
            w.stage_tp
        }
        assert {m["workers"] for m in d.receives[ROOM].sources.values()} == {
            len(workers)
        }


def test_tensor_parallel_stages_move_a_capped_request_past_a_decode_prefix(layout):
    """The decode holds the request's first two pages; each stage moves the
    other three as a part of two pages and a closing transfer with the raw
    rows' ring page and the state. A rank that sends no page settles its part
    and its closing transfer itself."""
    # TODO(#2441): also test split=True, ring=True once unified DCP + raw ring land.
    w = make_tp_stage_world(layout, False, False)
    src_pages, dst_pages = [5, 6, 7, 8, 9], [12, 3, 17]
    for t in w.stages:
        t.max_transfer_pages = 2
    tp_stage_request(
        w,
        src_pages,
        dst_pages,
        prefix_len=2 * w.stages[0].manager.kv_args.page_size,
    )
    settle(w)
    for t in w.stages:
        assert [part["full"] for part in t.early[ROOM]["parts"]] == [src_pages[2:4]]
        assert all(part["done"] for part in t.early[ROOM]["parts"])
    assert_decode_holds(
        w,
        list(zip(src_pages[2:], dst_pages)),
        last=(src_pages[-1], dst_pages[-1]),
        ring_page=None,
    )
    for t in w.stages:
        assert str(ROOM) in t.manager._completed_send and not t.active(ROOM)
    for t in w.decodes:
        assert str(ROOM) in t.manager._completed_recv and not t.active(ROOM)
    assert not any(t.manager._failed for t in (*w.stages, *w.decodes))


def test_a_stage_rank_without_pages_waits_for_its_state_to_land(layout):
    """A rank that sends no page reports the room as sent only once its share
    of the state landed."""
    w = make_tp_stage_world(layout, False, False)
    tp_stage_request(w, [5, 6, 7], [30, 21, 12])
    idle = next(t for t in w.stages if not sends_pages(t))
    held, idle.side.engine.sent = idle.side.engine.sent, []
    assert held == [f"state:{ROOM}"] and not idle.engine.sent
    harness.poll(idle)
    assert not idle.manager._completed_send and idle.active(ROOM)
    idle.side.engine.sent = held
    harness.poll(idle)
    assert idle.manager._completed_send == {str(ROOM)} and not idle.active(ROOM)


def test_tensor_parallel_stage_and_decode_fingerprints_agree(layout):
    stages, stage_tp, dsa_layers = TP_STAGE_LAYOUTS[layout]
    natural = tp_test.natural_layout
    prints = set()

    def stage_pools(layers, tp, **kwargs):
        return pools(
            layers,
            tp,
            dsa_layers=dsa_layers,
            page_tokens=TP_STAGE_PAGE_TOKENS,
            **kwargs,
        )

    for groups, tp in (
        (stage_pools(stages[0], stage_tp, draft=False), stage_tp),
        (stage_pools(stages[-1], stage_tp, draft=True), stage_tp),
        # TODO(#2441): also check shard_rank=1, ring=True once unified DCP + raw ring land.
        (stage_pools(range(8), DECODE_TP, draft=True), DECODE_TP),
    ):
        kv, state = ps.split_manifest(pl.pool_manifest(groups, tp))
        prints.add(
            tuple(
                pl.layout_fingerprint(pools_, tensors, natural, ships_pd_hidden=False)
                for pools_, tensors in ((kv, groups.full), (state, groups.state))
            )
        )
    assert len(prints) == 1


def test_state_shares_reach_only_a_multiple_of_the_stage_width():
    groups = pools(STAGES[0], 4, draft=False)
    _, state = ps.split_manifest(pl.pool_manifest(groups, 4))
    for rank in range(4):
        entries = pl.pool_side_engine.state_shard_spans(
            state, [2], rank=rank, workers=4, dst_attn_tp=8
        )
        assert {s.dst_unit_ordinal for e in entries for s in e.spans} == {
            2 * rank,
            2 * rank + 1,
        }
    with pytest.raises(ValueError, match="multiple of the producer's"):
        pl.pool_side_engine.state_shard_spans(
            state, [2], rank=0, workers=4, dst_attn_tp=6
        )
    # Sixteen ranks would split the eight key heads of a conv row.
    with pytest.raises(ValueError, match="does not shard evenly"):
        pl.pool_side_engine.state_shard_spans(
            state, [2], rank=0, workers=4, dst_attn_tp=32
        )


def _support_checked(mode, *, pp_size, attn_tp_size, attn_dp_size=1):
    t = object.__new__(pl.RaidenPoolTransfer)
    t.manager = SimpleNamespace(
        attn_cp_size=1,
        attn_tp_size=attn_tp_size,
        attn_dp_size=attn_dp_size,
        pp_size=pp_size,
    )
    t.producer = mode == PREFILL
    fields = SimpleNamespace(fields_by_name={"wire_pool_indices": None})
    t._check_support(
        SimpleNamespace(StartTransferRequest=SimpleNamespace(DESCRIPTOR=fields))
    )


def test_only_a_prefill_has_tensor_parallel_stages():
    _support_checked(PREFILL, pp_size=4, attn_tp_size=2)
    _support_checked(PREFILL, pp_size=2, attn_tp_size=4)
    with pytest.raises(ValueError, match="on the prefill only"):
        _support_checked(DECODE, pp_size=4, attn_tp_size=2)


def test_tensor_parallel_stages_refuse_overlapped_transfers_and_other_cargo():
    from sglang_tpu.envs import envs as tpu_envs

    w = make_tp_stage_world("pp4-tp2", False, False)
    t = w.stages[1]
    for switch in (
        tpu_envs.SGLANG_RAIDEN_PIPELINE_EARLY_PARTS,
        tpu_envs.SGLANG_RAIDEN_PIPELINE_STAGE_PARTS,
    ):
        with switch.override(True):
            with pytest.raises(NotImplementedError, match="one attention-TP rank"):
                t._init_overlap_state()
    t._init_overlap_state()
    with pytest.raises(NotImplementedError, match="sliding-window KV"):
        t._check_pools(ps.SWA)
    t._check_pools(ps.STATE)


def test_a_pipeline_decode_hears_every_rank_of_every_tensor_parallel_stage():
    """The bootstrap mapping of a decode on the pipeline transfer: the common
    mapping names the attention-TP ranks whose heads a decode rank holds; of a
    tensor-parallel prefill or a pipeline of tensor-parallel stages the decode
    needs them all."""
    from sglang.srt.disaggregation.common.conn import CommonKVManager
    from sglang_tpu.disaggregation.raiden.conn import RaidenKVManager

    def common(self, info):
        info.target_tp_ranks = [0]

    def mapped(*, mode=DECODE, pipeline=True, pp_size=1, src_pp=4, src_tp=2, src_cp=1):
        mgr = object.__new__(RaidenKVManager)
        mgr._pipeline_enabled, mgr.disaggregation_mode = pipeline, mode
        mgr.pp_size = pp_size
        info = SimpleNamespace(pp_size=src_pp, attn_tp_size=src_tp, attn_cp_size=src_cp)
        with patch.object(CommonKVManager, "_resolve_rank_mapping", common):
            mgr._resolve_rank_mapping(info)
        return info.target_tp_ranks

    assert mapped() == [0, 1]
    assert mapped(src_pp=2, src_tp=4) == [0, 1, 2, 3]
    assert mapped(src_pp=1, src_tp=8) == list(range(8))
    # Everything else keeps the common mapping.
    assert mapped(pipeline=False) == [0]
    assert mapped(src_pp=8, src_tp=1) == [0]
    assert mapped(pp_size=4) == [0]
    assert mapped(mode=PREFILL) == [0]
    assert mapped(src_cp=2) == [0]


def _make_dcp_sharded_world(*, ring: bool, tp: int = TP):
    """PP2 prefill (dcp=1) -> TP+DCP decode with TpuDcpSplitMLATokenToKVPool and
    SGLANG_TPU_DCP_SHARDED_INDEX=1."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kv_pool import TpuDcpSplitMLATokenToKVPool

    w = SimpleNamespace(
        bus={"queue": []}, kv=TpStore(), state=TpStore(), ringkv=TpStore()
    )
    w.split, w.ring = False, ring
    TpStore.stores = w.stores = dict(
        pkv=w.kv, dkv=w.kv, pstate=w.state, dstate=w.state, dring=w.ringkv
    )
    w.client_type = lambda address: w.stores[address].client()
    w.stages = [
        make(w, PREFILL, stage, f"p{stage}", tp=tp) for stage in range(len(STAGES))
    ]
    parallel_ctx = SimpleNamespace(attn_dcp_size=tp)
    with (
        tpu_envs.SGLANG_TPU_DCP_SHARDED_INDEX.override(True),
        patch("sglang.srt.runtime_context.get_parallel", return_value=parallel_ctx),
        patch(f"{__name__}.TpuSplitMLATokenToKVPool", TpuDcpSplitMLATokenToKVPool),
    ):
        w.decodes = [
            make(w, DECODE, rank, f"d{rank}", split=False, ring=ring, tp=tp)
            for rank in range(tp)
        ]
    actors = {f"p{s}": t for s, t in enumerate(w.stages)}
    actors |= {f"d{r}": t for r, t in enumerate(w.decodes)}

    def pump():
        while w.bus["queue"]:
            name, frames = w.bus["queue"].pop(0)
            actors[name].on_message(frames)

    w.pump = pump
    w.infos = [
        dict(pp_rank=s, rank_ip=t.manager.local_ip, rank_port=t.manager.rank_port)
        for s, t in enumerate(w.stages)
    ]
    return w


@pytest.mark.parametrize("ring", [False, True])
@pytest.mark.parametrize("num_pages", [8, 9, 3])
def test_dcp_sharded_index_page_striped_transfer(ring, num_pages):
    """PP2 prefill -> TP4+DCP4 decode with SGLANG_TPU_DCP_SHARDED_INDEX=1:
    global page g lands whole on rank g % 4 at stripe page g // 4, including
    partial tail stripes (num_pages=9) and short requests (num_pages=3 < DCP)."""
    w = _make_dcp_sharded_world(ring=ring)
    src_pages = list(range(2, 2 + num_pages))
    num_stripes = (num_pages + TP - 1) // TP
    dst_stripes = [20 - i for i in range(num_stripes)]
    ring_page = 3 if ring else None
    request(w, src_pages, dst_stripes, ring_page=ring_page)

    for t in (*w.stages, *w.decodes):
        harness.poll(t)
    w.pump()
    for t in (*w.stages, *w.decodes):
        harness.poll(t)
    assert all(ROOM in t.done_send for t in w.stages)
    assert all(ROOM in d.done_recv for d in w.decodes)

    # Check every striped KV & sharded-index page landed on its owner rank.
    for stage in w.stages:
        src_by_tag = {
            p["tag"]: blocks_of(x) for p, x in zip(stage.pools, stage.tensors)
        }
        for tag, src in src_by_tag.items():
            if pl.is_last_page_pool(tag):
                owner = (num_pages - 1) % TP
                dst_rank = w.decodes[owner]
                if ring:
                    dst_by_tag = {
                        p["tag"]: blocks_of(x)
                        for p, x in zip(dst_rank.ring.pools, dst_rank.ring.tensors)
                    }
                    assert torch.equal(dst_by_tag[tag][ring_page], src[src_pages[-1]])
                else:
                    dst_by_tag = {
                        p["tag"]: blocks_of(x)
                        for p, x in zip(dst_rank.pools, dst_rank.tensors)
                    }
                    assert torch.equal(
                        dst_by_tag[tag][dst_stripes[-1]], src[src_pages[-1]]
                    )
            else:
                for g, src_id in enumerate(src_pages):
                    owner = g % TP
                    stripe_id = dst_stripes[g // TP]
                    dst_rank = w.decodes[owner]
                    dst_by_tag = {
                        p["tag"]: blocks_of(x)
                        for p, x in zip(dst_rank.pools, dst_rank.tensors)
                    }
                    assert torch.equal(dst_by_tag[tag][stripe_id], src[src_id]), (
                        tag,
                        g,
                        owner,
                        stripe_id,
                    )


def test_dcp_sharded_index_capped_transfer_and_prefix_cache():
    """Capped multi-part transfers align to DCP stripes and still land the raw
    ring; decode prefix cache skips whole DCP stripes and rejects unaligned ones."""
    w = _make_dcp_sharded_world(ring=True)
    # Cap of 5 aligns down to 4 (DCP=4): 10 pages -> 2 parts of 4 + closing 2.
    for stage in w.stages:
        stage.max_transfer_pages = 5
    src_pages = list(range(1, 11))
    dst_stripes = [15, 16, 17]
    request(w, src_pages, dst_stripes, ring_page=5)
    for t in (*w.stages, *w.decodes):
        harness.poll(t)
    w.pump()
    for t in (*w.stages, *w.decodes):
        harness.poll(t)
    assert all(ROOM in t.done_send for t in w.stages)
    assert all(ROOM in d.done_recv for d in w.decodes)
    for stage in w.stages:
        assert len(stage.early[ROOM]["parts"]) == 2
        src_by_tag = {
            p["tag"]: blocks_of(x) for p, x in zip(stage.pools, stage.tensors)
        }
        for tag, src in src_by_tag.items():
            if pl.is_last_page_pool(tag):
                owner = (len(src_pages) - 1) % TP
                rlink = w.decodes[owner].ring
                dst_by_tag = {
                    p["tag"]: blocks_of(x) for p, x in zip(rlink.pools, rlink.tensors)
                }
                assert torch.equal(dst_by_tag[tag][5], src[src_pages[-1]])
            else:
                for g, src_id in enumerate(src_pages):
                    dst_rank = w.decodes[g % TP]
                    dst_by_tag = {
                        p["tag"]: blocks_of(x)
                        for p, x in zip(dst_rank.pools, dst_rank.tensors)
                    }
                    assert torch.equal(
                        dst_by_tag[tag][dst_stripes[g // TP]], src[src_id]
                    )

    # Decode prefix cache: 1 stripe (4 prefill pages) already cached on decode.
    w2 = _make_dcp_sharded_world(ring=True)
    for stage in w2.stages:
        stage.manager.kv_args.page_size = PAGE_TOKENS
    prefix_pages = 4  # 1 DCP stripe
    src_pages2 = list(range(1, 10))  # 9 pages total -> 5 pages transferred -> 2 stripes
    dst_stripes2 = [25, 26]
    request(
        w2,
        src_pages2,
        dst_stripes2,
        ring_page=6,
        prefix_len=prefix_pages * PAGE_TOKENS,
    )
    for t in (*w2.stages, *w2.decodes):
        harness.poll(t)
    w2.pump()
    for t in (*w2.stages, *w2.decodes):
        harness.poll(t)
    assert all(ROOM in t.done_send for t in w2.stages)
    assert all(ROOM in d.done_recv for d in w2.decodes)
    for stage in w2.stages:
        src_by_tag = {
            p["tag"]: blocks_of(x) for p, x in zip(stage.pools, stage.tensors)
        }
        for tag, src in src_by_tag.items():
            if pl.is_last_page_pool(tag):
                continue
            for rel_g, src_id in enumerate(src_pages2[prefix_pages:]):
                dst_rank = w2.decodes[rel_g % TP]
                dst_by_tag = {
                    p["tag"]: blocks_of(x)
                    for p, x in zip(dst_rank.pools, dst_rank.tensors)
                }
                assert torch.equal(
                    dst_by_tag[tag][dst_stripes2[rel_g // TP]], src[src_id]
                )

    # Unaligned prefix (2 prefill pages != multiple of DCP=4) is rejected.
    w3 = _make_dcp_sharded_world(ring=True)
    for stage in w3.stages:
        stage.manager.kv_args.page_size = PAGE_TOKENS
    with pytest.raises(ValueError, match="does not end on a page of"):
        request(
            w3,
            src_pages2,
            dst_stripes2,
            ring_page=6,
            prefix_len=2 * PAGE_TOKENS,
        )


def _make_tp_prefill_world(*, dcp: bool, tp: int = TP, dflash: bool = False):
    """A tensor-parallel prefill without stages (dcp=1) -> a decode of the same
    attention TP: with ``dcp`` TP+DCP with TpuDcpSplitMLATokenToKVPool and
    SGLANG_TPU_DCP_SHARDED_INDEX=1, as Kimi-K3.1 serves P/D with a DCP decode.
    ``w.stages`` are the prefill's attention-TP ranks. With ``dflash`` both
    serve a DFlash draft, paged at page_size beside a DCP decode's target."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kv_pool import TpuDcpSplitMLATokenToKVPool

    w = SimpleNamespace(
        bus={"queue": []}, kv=TpStore(), state=TpStore(), ringkv=TpStore()
    )
    w.split, w.ring = False, False
    TpStore.stores = w.stores = dict(
        pkv=w.kv, dkv=w.kv, pstate=w.state, dstate=w.state, dring=w.ringkv
    )
    w.client_type = lambda address: w.stores[address].client()
    w.stages = [
        make(w, PREFILL, rank, f"p{rank}", tp=tp, tp_prefill=True, dflash=int(dflash))
        for rank in range(tp)
    ]
    parallel_ctx = SimpleNamespace(attn_dcp_size=tp)
    with (
        tpu_envs.SGLANG_TPU_DCP_SHARDED_INDEX.override(dcp),
        patch("sglang.srt.runtime_context.get_parallel", return_value=parallel_ctx),
        patch(
            f"{__name__}.TpuSplitMLATokenToKVPool",
            TpuDcpSplitMLATokenToKVPool if dcp else TpuSplitMLATokenToKVPool,
        ),
    ):
        scale = (tp if dcp else 1) if dflash else 0
        w.decodes = [
            make(w, DECODE, rank, f"d{rank}", tp=tp, dflash=scale) for rank in range(tp)
        ]
    actors = {f"p{r}": t for r, t in enumerate(w.stages)}
    actors |= {f"d{r}": t for r, t in enumerate(w.decodes)}

    def pump():
        while w.bus["queue"]:
            name, frames = w.bus["queue"].pop(0)
            actors[name].on_message(frames)

    w.pump = pump
    # As the bootstrap lists a tensor-parallel prefill: every rank, pp_rank 0.
    w.infos = [
        dict(pp_rank=0, rank_ip=t.manager.local_ip, rank_port=t.manager.rank_port)
        for t in w.stages
    ]
    return w


@pytest.mark.parametrize("num_pages", [11, 4, 3])
@pytest.mark.parametrize("dcp", [True, False], ids=["dcp-decode", "tp-decode"])
def test_tensor_parallel_prefill_feeds_a_tensor_parallel_decode(dcp, num_pages):
    """P: TP4 -> D: TP4 + DCP4, or TP4. Every prefill rank holds every page
    whole and page g moves from prefill rank g % 4: to the decode rank holding
    its stripe (rank g % 4, stripe page g // 4), a partial tail stripe (11
    pages) or a request shorter than the DCP group (3 pages) filled from the
    last page; or to every decode rank. The owner of the last page sends its
    raw rows to every decode rank, and each prefill rank sends its heads' share
    of the state rows to the decode rank holding those heads."""
    w = _make_tp_prefill_world(dcp=dcp)
    stripes = TP if dcp else 1
    src_pages = list(range(2, 2 + num_pages))
    dst_stripes = [20 - i for i in range((num_pages + stripes - 1) // stripes)]
    request(w, src_pages, dst_stripes)
    for t in (*w.stages, *w.decodes):
        harness.poll(t)
    w.pump()
    for t in (*w.stages, *w.decodes):
        harness.poll(t)
    assert not any(t.manager._failed for t in (*w.stages, *w.decodes))
    assert all(str(ROOM) in t.manager._completed_send for t in w.stages)
    assert all(str(ROOM) in d.manager._completed_recv for d in w.decodes)

    last = num_pages - 1
    for d in w.decodes:
        d_rank = d.manager.attn_tp_rank
        for pool, landed in zip(d.pools, d.tensors, strict=True):
            tag = pool["tag"]
            assert int(pool.get("stripes", 1)) == stripes, tag
            expected = torch.zeros_like(blocks_of(landed))
            if pl.is_last_page_pool(tag):
                owner = w.stages[last % TP]
                src = blocks_of(owner.tensors[owner._pool_tags().index(tag)])
                expected[dst_stripes[-1]] = src[src_pages[last]]
            else:
                for s, dst in enumerate(dst_stripes):
                    g = min(s * stripes + d_rank % stripes, last)
                    owner = w.stages[g % TP]
                    src = blocks_of(owner.tensors[owner._pool_tags().index(tag)])
                    expected[dst] = src[src_pages[g]]
            assert torch.equal(blocks_of(landed), expected), (d_rank, tag)
        # The state row is the same width on both ends: the rank's own heads,
        # from the prefill rank that holds them.
        holder = w.stages[d_rank]
        for tag, landed in zip(d.side.tags, d.groups.state, strict=True):
            row = holder.groups.state[holder.side.tags.index(tag)][2]
            assert torch.equal(bytes_of(landed[3]), bytes_of(row)), (d_rank, tag)
    owners = set(range(min(TP, num_pages)))
    for t in w.stages:
        block_ids, entries = w.kv.registered[str(ROOM)][("pkv", t.rank)]
        if t.rank in owners:
            assert block_ids == src_pages
            assert {span.dst_unit_ordinal for e in entries for span in e.spans} <= set(
                range(TP)
            )
        else:
            assert (block_ids, entries) == ([], [])
        rows, entries = w.state.registered[f"state:{ROOM}"][("pstate", t.rank)]
        assert rows == [2]
        assert {span.dst_unit_ordinal for e in entries for span in e.spans} == {t.rank}
    page_sources = set().union(
        *(ranks for blocks in w.kv.sources.values() for ranks in blocks.values())
    )
    assert page_sources == owners


def test_a_striping_prefill_moves_per_head_kv_by_rank():
    """A producer whose ranks stripe whole pages sends its rank's heads of
    every per-head page whole to the consumer rank of its index, so only to a
    consumer of its attention TP."""
    pools_ = [dict(tag="draft.fa.l0", block_stride_bytes=8)]
    tensors = [torch.zeros((4, 4, 2, 2, 8))]
    (entry,) = pl.part_spans(
        pools_, tensors, [1, 2], [], 4, 4, with_swa=False, stripe=(3, 4)
    )
    assert entry.block_ids == [1, 2]
    assert [(s.src_block_ordinal, s.dst_offset_bytes) for s in entry.spans] == [
        (0, 0),
        (1, 8),
    ]
    assert {s.dst_unit_ordinal for s in entry.spans} == {3}
    with pytest.raises(ValueError, match="only to a consumer of its attention TP"):
        pl.part_spans(pools_, tensors, [1, 2], [], 2, 4, with_swa=False, stripe=(0, 4))


def settle_tp(w):
    for t in (*w.stages, *w.decodes):
        harness.poll(t)
    w.pump()
    for t in (*w.stages, *w.decodes):
        harness.poll(t)
    assert not any(t.manager._failed for t in (*w.stages, *w.decodes))
    assert all(str(ROOM) in t.manager._completed_send for t in w.stages)
    assert all(str(ROOM) in d.manager._completed_recv for d in w.decodes)


@pytest.mark.parametrize("num_pages", [11, 3])
@pytest.mark.parametrize("dcp", [True, False], ids=["dcp-decode", "tp-decode"])
def test_a_tensor_parallel_prefill_moves_a_dflash_draft(dcp, num_pages):
    """P: TP4 -> D: TP4 + DCP4, or TP4, both serving a DFlash draft: per-head
    KV of which prefill rank r holds the heads of decode rank r. A DCP decode
    keeps the draft whole on every rank, paged at page_size (four of its pages
    per widened target page), in its third engine: the ring half of the
    closing transfer lands page g of each prefill rank on its decode rank at
    draft page dst[g // 4] * 4 + g % 4, and the transfer itself carries none
    of it. A TP decode takes the draft in the transfer, rank to rank. The
    target's pages land as they do beside an MTP draft, the state rows as
    always."""
    stripes = TP if dcp else 1
    src_pages = list(range(2, 2 + num_pages))
    dst = [20 - i for i in range((num_pages + stripes - 1) // stripes)]
    # One world at a time: the stores resolve controllers through TpStore.stores.
    w = _make_tp_prefill_world(dcp=dcp, dflash=True)
    request(w, src_pages, dst)
    settle_tp(w)
    plain = _make_tp_prefill_world(dcp=dcp)
    request(plain, src_pages, dst)
    settle_tp(plain)
    tag = "draft.fa.l0"
    for d, p in zip(w.decodes, plain.decodes, strict=True):
        d_rank = d.manager.attn_tp_rank
        holder = w.stages[d_rank]
        src = blocks_of(holder.tensors[[q["tag"] for q in holder.pools].index(tag)])
        if dcp:
            assert d.ring.draft and tag not in [q["tag"] for q in d.pools]
            landed = blocks_of(d.ring.tensors[d.ring.tags.index(tag)])
            pages = [dst[g // TP] * TP + g % TP for g in range(num_pages)]
        else:
            assert d.ring is None
            landed = blocks_of(d.tensors[[q["tag"] for q in d.pools].index(tag)])
            pages = dst
        expected = torch.zeros_like(landed)
        for g, page in enumerate(pages):
            expected[page] = src[src_pages[g]]
        assert torch.equal(landed, expected), d_rank
        for pool, tensor in zip(d.pools, d.tensors, strict=True):
            if pool["tag"] != tag:
                twin = p.tensors[[q["tag"] for q in p.pools].index(pool["tag"])]
                assert torch.equal(blocks_of(tensor), blocks_of(twin)), pool["tag"]
        for state_tag, landed_row in zip(d.side.tags, d.groups.state, strict=True):
            row = holder.groups.state[holder.side.tags.index(state_tag)][2]
            assert torch.equal(bytes_of(landed_row[3]), bytes_of(row)), state_tag
    for t in w.stages:
        _, entries = w.kv.registered[str(ROOM)][("pkv", t.rank)]
        draft_spans = [s for e in entries if e.tag == tag for s in e.spans]
        ring = w.kv.registered.get(pr.ring_req_id(str(ROOM)), {}).get(("pkv", t.rank))
        if dcp:
            assert not draft_spans
            block_ids, ring_entries = ring
            assert block_ids == src_pages and {e.tag for e in ring_entries} == {tag}
            draft_spans = [s for e in ring_entries for s in e.spans]
        else:
            assert ring is None
        assert {s.dst_unit_ordinal for s in draft_spans} == {t.rank}
        assert len(draft_spans) == num_pages


def test_a_dcp_decode_s_draft_takes_the_raw_ring_s_engine():
    """A DCP decode keeps its draft paged at page_size in the third engine,
    which a raw ring would also take."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kv_pool import TpuDcpSplitMLATokenToKVPool

    w = _make_tp_prefill_world(dcp=True)
    with (
        tpu_envs.SGLANG_TPU_DCP_SHARDED_INDEX.override(True),
        patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(attn_dcp_size=TP),
        ),
        patch(f"{__name__}.TpuSplitMLATokenToKVPool", TpuDcpSplitMLATokenToKVPool),
    ):
        decode = make(w, DECODE, 0, "dx", dflash=TP)
        assert pr.consumer_fields(decode) == dict(draft_half=True)
        assert decode.ring.blocks == TP * PAGES
        with pytest.raises(NotImplementedError, match="engine a raw ring takes"):
            make(w, DECODE, 0, "dy", dflash=TP, ring=True)


def test_dcp_raw_ring_page_and_platform_validation():
    """TpuDcpSplitMLATokenToKVPool.raw_ring_page strides by page_size * dcp_size,
    and _validate_decode_context_parallel allows decode P/D only with sharded index."""
    from sglang.srt.environ import envs as srt_envs
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kv_pool import TpuDcpSplitMLATokenToKVPool
    from sglang_tpu.tpu_platform import _validate_decode_context_parallel

    pool = object.__new__(TpuDcpSplitMLATokenToKVPool)
    pool.page_size = 128
    pool.raw_ring_pages_cnt = 4
    with patch(
        "sglang.srt.runtime_context.get_parallel",
        return_value=SimpleNamespace(attn_dcp_size=8),
    ):
        # page_stride = 128 * 8 = 1024; token 1023 -> stripe 0, token 1024 -> stripe 1.
        assert pool.raw_ring_page(2, 1023) == 2 * 4 + 0
        assert pool.raw_ring_page(2, 1024) == 2 * 4 + 1
        assert pool.raw_ring_page(2, 4 * 1024) == 2 * 4 + 0

    def cfg(
        mode: str,
        backend: str = "pallas_tpu_mla_sparse",
        transfer: str = "raiden",
        spec=None,
    ):
        return SimpleNamespace(
            dcp_size=8,
            attn_dcp_size=8,
            tp_size=8,
            pp_size=1,
            attn_tp_size=8,
            attn_dp_size=1,
            ep_size=1,
            enable_dp_attention=False,
            dp_size=1,
            attention_backend=backend,
            speculative_algorithm=spec,
            attn_cp_size=1,
            enable_prefill_cp=False,
            disaggregation_mode=mode,
            disaggregation_transfer_backend=transfer,
            enable_hierarchical_cache=False,
            dcp_comm_backend="ag_rs",
            enable_torch_compile=True,
            tpu_compile_tracer="dynamo",
            kv_cache_dtype="fp8_e4m3",
            enable_mixed_chunk=False,
            chunked_prefill_size=4096,
            page_size=128,
        )

    with (
        tpu_envs.SGLANG_TPU_DCP_SHARDED_INDEX.override(True),
        tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.override(True),
        srt_envs.SGLANG_TPU_REQ_TO_TOKEN_ON_HOST.override(True),
    ):
        # The TPU resolution turns the deprecated 'raiden' into tpu-sync.
        for transfer in ("tpu-sync", "raiden"):
            _validate_decode_context_parallel(cfg("decode", transfer=transfer))
        with pytest.raises(ValueError, match="requires --disaggregation-mode decode"):
            _validate_decode_context_parallel(cfg("prefill"))

    with (
        tpu_envs.SGLANG_TPU_DCP_SHARDED_INDEX.override(False),
        tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.override(True),
        srt_envs.SGLANG_TPU_REQ_TO_TOKEN_ON_HOST.override(True),
    ):
        with pytest.raises(ValueError, match="SGLANG_TPU_DCP_SHARDED_INDEX=1"):
            _validate_decode_context_parallel(cfg("decode"))

    with (
        tpu_envs.SGLANG_TPU_DCP_SHARDED_INDEX.override(True),
        tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER.override(True),
        tpu_envs.SGLANG_TPU_DCP_SPEC_VERIFY.override(True),
        tpu_envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(True),
        tpu_envs.SGLANG_TPU_DCP_SHARD_DRAFT.override(False),
        srt_envs.SGLANG_TPU_REQ_TO_TOKEN_ON_HOST.override(True),
    ):
        # A DFLASH draft lands on pages of its own (pool_ring_engine); an MTP
        # draft must share the target's widened block layout.
        _validate_decode_context_parallel(cfg("decode", spec="DFLASH"))
        with pytest.raises(ValueError, match="SGLANG_TPU_DCP_SHARD_DRAFT=1"):
            _validate_decode_context_parallel(cfg("decode", spec="NEXTN"))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-q"]))
