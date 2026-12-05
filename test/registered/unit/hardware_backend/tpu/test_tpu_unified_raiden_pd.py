"""CPU unit tests for TPU unified KV pool P/D disaggregation via Raiden."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import types
import unittest
from collections import defaultdict
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVPoll, KVTransferMetric, StateType
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu.disaggregation.raiden.common import get_raiden_kv_caches
from sglang_tpu.disaggregation.raiden.sender import RaidenKVSender
from sglang_tpu.disaggregation.raiden.serde import (
    PER_LAYER_KV_LAYOUT,
    UNIFIED_SWA_KV_LAYOUT,
    ReshardBlocks,
    ReshardChunk,
)
from sglang_tpu.unified_kv_pool import AttnLayerSpec, TpuUnifiedSWAKVPool

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_spec = importlib.util.spec_from_file_location(
    "_disagg_raiden_transfer_harness",
    pathlib.Path(__file__).resolve().parents[3]
    / "tpu"
    / "unit"
    / "test_disagg_raiden_transfer.py",
)
_harness = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = _harness
_spec.loader.exec_module(_harness)
RaidenRendezvousTestCase = _harness.RaidenRendezvousTestCase
_fake_tpu_sync = _harness._fake_tpu_sync
_FakeRaidenEngine = _harness._FakeRaidenEngine


def _pool(swa_layers=(1, 2, 4, 5, 6), *, head_num=2, dtype=torch.bfloat16):
    return TpuUnifiedSWAKVPool(
        size=64,
        page_size=4,
        dtype=dtype,
        full=AttnLayerSpec(head_num=head_num, head_dim=128, layer_ids=(0, 3)),
        swa=AttnLayerSpec(head_num=head_num, head_dim=128, layer_ids=swa_layers),
        device="cpu",
    )


def _fake_pb2_modules(engine_cls=None) -> dict[str, types.ModuleType]:
    class _Entries(list):
        def add(self):
            e = SimpleNamespace()
            self.append(e)
            return e

    pb2 = types.ModuleType("tpu_sync.rpc.raiden_service_pb2")
    pb2.MEMORY_TYPE_DRAM, pb2.MEMORY_TYPE_HBM = 1, 2
    pb2.StartTransferRequest = lambda: SimpleNamespace(
        shard_push_schedules=defaultdict(lambda: SimpleNamespace(entries=_Entries()))
    )
    mods = _fake_tpu_sync(engine_cls or _FakeRaidenEngine)
    mods["tpu_sync"].rpc = rpc = types.ModuleType("tpu_sync.rpc")
    rpc.raiden_service_pb2 = pb2
    mods["tpu_sync.rpc"] = rpc
    mods["tpu_sync.rpc.raiden_service_pb2"] = pb2
    return mods


class TestUnifiedRaidenPD(RaidenRendezvousTestCase):
    def _unified(self, mgr, pool: TpuUnifiedSWAKVPool, *, chunked: bool = False):
        mgr._unified_swa_pool, mgr.kv_layout = pool, UNIFIED_SWA_KV_LAYOUT
        mgr._kv_caches = pool.kv_pool.page_buffers()
        mgr._deferred_ack_targets, mgr._staging_outstanding = {}, {}
        mgr._deferred_ack_poisoned_rooms, mgr.deferred_bootstrap = set(), None
        mgr.chunked_transfer = chunked
        mgr._listener_start_read = False
        mgr._engine.transfer_address = mgr.raiden_endpoint
        mgr._engine.plan_host_blocks = lambda uuid, blks: list(range(len(blks)))
        mgr._engine.d2h = lambda *_: SimpleNamespace(
            is_ready=lambda: True, ok=lambda: True, error_message=str
        )
        if hasattr(mgr, "_push_executor"):
            mgr._push_executor.shutdown(wait=True)
            mgr._push_executor = SimpleNamespace(
                submit=lambda fn, *a, **k: fn(*a, **k), shutdown=lambda **_: None
            )
        return mgr

    def _pump(self, *mgrs):
        progressed = True
        while progressed:
            progressed = False
            for m in mgrs:
                frames = self.inboxes[m.endpoint].frames
                while frames:
                    m._dispatch(frames.pop(0))
                    progressed = True

    def test_single_engine_sizing_metrics_and_validation(self):
        for dtype, swa_ids in (
            (torch.bfloat16, (1, 2, 4, 5, 6)),
            (torch.bfloat16, (1, 2)),
            (torch.float8_e4m3fn, (1, 2, 4, 5, 6)),
        ):
            with self.subTest(dtype=dtype, swa_ids=swa_ids):
                pool = _pool(swa_ids, dtype=dtype)
                m = self._prefill()
                m._engine = None
                m.kv_args.state_types = [StateType.SWA]
                m.kv_args.kv_item_lens = pool.kv_pool.get_contiguous_buf_infos()[2]
                m.kv_item_lens_sum = sum(m.kv_args.kv_item_lens)
                m._max_request_blocks, m._swa_max_request_blocks = lambda: 8, lambda: 2
                m._size_host_staging = lambda engines, layers: [(6, n) for n in layers]
                built = []
                groups = get_raiden_kv_caches(pool)
                self.assertEqual(groups.swa, [])
                with patch.dict(
                    sys.modules, _fake_tpu_sync(lambda **kw: built.append(kw) or kw)
                ):
                    m.set_kv_caches(groups)
                m_swa = pool.layout.num_swa_groups
                self.assertEqual(len(built), 1)
                self.assertIsNone(m._swa_engine)
                self.assertEqual(m.kv_layout, UNIFIED_SWA_KV_LAYOUT)
                self.assertEqual(built[0]["max_blocks"], 8 + 2 * m_swa)
                self.assertEqual(m.state_item_lens_sum, m_swa * m.kv_item_lens_sum)

                sender = object.__new__(RaidenKVSender)
                sender.kv_mgr = m
                sender._transfer_metric = KVTransferMetric()
                sender._transfer_num_kv_indices = sender._transfer_num_state_indices = 0
                m.get_kv_replica_factor = lambda: 1
                sender._record_transfer_indices(np.array([1, 2, 3]), [np.array([4, 5])])
                self.assertEqual(
                    sender.get_transfer_metric().transfer_total_bytes,
                    (3 + 2 * m_swa) * m.kv_item_lens_sum,
                )

        pool = _pool()
        m = self._prefill()
        m.kv_args.state_types = [StateType.SWA]
        m._pipeline_enabled = True
        with self.assertRaisesRegex(NotImplementedError, "enable-unified-memory"):
            m.set_kv_caches(get_raiden_kv_caches(pool))
        m._unified_swa_pool = pool
        for bad in (None, [], [None]):
            with self.assertRaisesRegex(RuntimeError, "missing its page indices"):
                m._swa_blocks_from_state_indices(bad)

    def test_pull_block_pairing_prefix_hits_and_layout_mismatch(self):
        pool = _pool()  # M_swa = 3
        p_swa, d_swa = pool.expand_swa_pages([5, 6, 7]), pool.expand_swa_pages([8, 9])

        # 1) Chunked pull (normal 2+2 Full + SWA, and cover_all_full where missing == [])
        for cover_all in (False, True):
            with self.subTest(chunked=True, cover_all=cover_all):
                pre = self._unified(self._prefill(), pool, chunked=True)
                dec = self._unified(self._decode(), pool, chunked=True)
                room, n_full = 8100 + int(cover_all), 2 if cover_all else 4
                dec.register_decode_request(
                    room,
                    list(range(20, 20 + n_full)),
                    d_swa,
                    None,
                    self._bootstrap_info(pre),
                )
                self._pump(pre, dec)
                pre.append_send_blocks(
                    room, [1, 2], swa_block_ids=p_swa[-6:] if cover_all else None
                )
                pre._announce_chunk(room, 0, [1, 2], total_pages=n_full)
                if not cover_all:
                    pre.append_send_blocks(room, [3, 4], swa_block_ids=p_swa[-6:])
                pre.finalize_send(room, aux_index=None)
                self._pump(pre, dec)

                self.assertTrue(dec.maybe_start_pull(room))
                dec._engine._stats = ([], [f"{room}#0"], [])
                dec._drain_engine()
                self.assertTrue(dec.maybe_start_pull(room))
                dec._engine._stats = ([], [str(room)], [])
                pre._engine._stats = ([str(room)], [], [])
                dec._drain_engine()
                pre._drain_engine()
                self.assertTrue(pre.is_send_done(room) and dec.is_recv_done(room))
                expected_tail = p_swa[-6:] if cover_all else [3, 4] + p_swa[-6:]
                expected_local = d_swa if cover_all else [22, 23] + d_swa
                self.assertEqual(
                    [(a[0], a[3], a[4]) for a, _ in dec._engine.started],
                    [
                        (f"{room}#0", [1, 2], [20, 21]),
                        (str(room), expected_tail, expected_local),
                    ],
                )

        # 2) Whole pull partial prefix hit (4->2 Full tail, 9->6 SWA tail), 100% hit, SWA-only
        for d_full, d_s, exp_r in (
            ([20, 21], d_swa, [([3, 4] + p_swa[-6:], [20, 21] + d_swa)]),
            ([], d_swa, [(p_swa[-6:], d_swa)]),
            ([], [], []),
        ):
            with self.subTest(d_full=d_full, swa=bool(d_s)):
                pre = self._unified(self._prefill(), pool, chunked=False)
                dec = self._unified(self._decode(), pool, chunked=False)
                room = 8110 + len(d_full) + len(d_s)
                dec.register_decode_request(
                    room, d_full, d_s, None, self._bootstrap_info(pre)
                )
                self._pump(pre, dec)
                pre.append_send_blocks(room, [1, 2, 3, 4], swa_block_ids=p_swa)
                pre.finalize_send(room, aux_index=None)
                self._pump(pre, dec)
                self.assertTrue(dec.maybe_start_pull(room))
                if exp_r:
                    dec._engine._stats = ([], [str(room)], [])
                    pre._engine._stats = ([str(room)], [], [])
                    dec._drain_engine()
                    pre._drain_engine()
                self.assertTrue(pre.is_send_done(room) and dec.is_recv_done(room))
                self.assertEqual([(a[3], a[4]) for a, _ in dec._engine.started], exp_r)

        # 3) Layout mismatch on CHUNK and BLOCKS
        for via_chunk in (False, True):
            pre = self._unified(self._prefill(), pool, chunked=via_chunk)
            dec = self._unified(self._decode(), pool, chunked=via_chunk)
            pre.kv_layout = PER_LAYER_KV_LAYOUT
            room = 8130 + int(via_chunk)
            dec.request_status[room] = KVPoll.WaitingForInput
            dec.register_decode_request(
                room, [1, 2], d_swa, None, self._bootstrap_info(pre)
            )
            self._pump(pre, dec)
            pre.append_send_blocks(room, [1, 2], swa_block_ids=p_swa[-6:])
            if via_chunk:
                pre._announce_chunk(room, 0, [1], total_pages=2)
            else:
                pre.finalize_send(room, aux_index=None)
            self._pump(pre, dec)
            self.assertEqual(dec.request_status[room], KVPoll.Failed)

    def test_reshard_push_block_pairing_swa_only_and_layout_mismatch(self):
        p_pool, d_pool = _pool(head_num=1), _pool(head_num=2)
        p_swa, d_swa = p_pool.expand_swa_pages([5, 6]), d_pool.expand_swa_pages([8, 9])

        def _trio(chunked: bool):
            ps = [
                self._unified(
                    self._prefill(attn_tp_rank=r, attn_tp_size=4),
                    p_pool,
                    chunked=chunked,
                )
                for r in (0, 1)
            ]
            dec = self._unified(
                self._decode(attn_tp_rank=0, attn_tp_size=2), d_pool, chunked=chunked
            )
            return ps, dec

        with patch.dict(sys.modules, _fake_pb2_modules()):
            for idx, (chunked, cover_all, swa_only) in enumerate(
                (
                    (True, False, False),
                    (True, True, False),
                    (False, False, False),
                    (False, False, True),  # regression: decode_blocks == []
                    (True, False, True),
                )
            ):
                with self.subTest(
                    chunked=chunked, cover_all=cover_all, swa_only=swa_only
                ):
                    ps, dec = _trio(chunked)
                    room = 8200 + idx
                    dec.register_decode_request(
                        room,
                        [] if swa_only else [20, 21],
                        d_swa,
                        None,
                        [
                            {"rank_ip": "127.0.0.1", "rank_port": p.rank_port}
                            for p in ps
                        ],
                    )
                    self._pump(*ps, dec)
                    for p in ps:
                        if chunked and not swa_only:
                            nc = 2 if cover_all else 1
                            p.append_send_blocks(
                                room,
                                [1, 2][:nc],
                                swa_block_ids=p_swa if cover_all else None,
                            )
                            p._announce_reshard_chunk(
                                room, 0, [1, 2][:nc], total_pages=2
                            )
                    self._pump(*ps, dec)
                    for p in ps:
                        if chunked and not swa_only and not cover_all:
                            p.append_send_blocks(room, [2], swa_block_ids=p_swa)
                        elif not (chunked and not swa_only):
                            p.append_send_blocks(room, [1, 2], swa_block_ids=p_swa)
                        p.finalize_send(room, aux_index=None)
                    self._pump(*ps, dec)

                    # Verify sender pushed exact paired Full + SWA blocks on layer 0
                    l0_pushes = [
                        (a[2], a[3]) for a, _ in ps[0]._engine.pushes if a[4] == 0
                    ]
                    if swa_only:
                        self.assertEqual(l0_pushes, [(p_swa, d_swa)])
                    elif chunked and cover_all:
                        self.assertEqual(
                            l0_pushes, [([1, 2], [20, 21]), (p_swa, d_swa)]
                        )
                    elif chunked:
                        self.assertEqual(
                            l0_pushes, [([1], [20]), ([2] + p_swa, [21] + d_swa)]
                        )
                    else:
                        self.assertEqual(
                            l0_pushes, [([1, 2] + p_swa, [20, 21] + d_swa)]
                        )

            for via_chunk in (False, True):
                ps, dec = _trio(via_chunk)
                room = 8250 + int(via_chunk)
                dec.register_decode_request(
                    room,
                    [20],
                    d_swa,
                    None,
                    [{"rank_ip": "127.0.0.1", "rank_port": p.rank_port} for p in ps],
                )
                self._pump(*ps, dec)
                bad = (
                    ReshardChunk(room, 0, 0, 1, [1], 0, kv_layout=PER_LAYER_KV_LAYOUT)
                    if via_chunk
                    else ReshardBlocks(
                        room, [1], 0, b"", p_swa, kv_layout=PER_LAYER_KV_LAYOUT
                    )
                )
                dec._dispatch(bad.to_frames())
                self.assertEqual(dec.request_status[room], KVPoll.Failed)

            for via_chunk in (False, True):
                with self.subTest(seq_along_lane_reshard=True, via_chunk=via_chunk):
                    ps, dec = _trio(via_chunk)
                    dec._seq_along_lane = True
                    room = 8260 + int(via_chunk)
                    dec.register_decode_request(
                        room,
                        [20],
                        d_swa,
                        None,
                        [
                            {"rank_ip": "127.0.0.1", "rank_port": p.rank_port}
                            for p in ps
                        ],
                    )
                    self._pump(*ps, dec)
                    for p in ps:
                        p.append_send_blocks(room, [1], swa_block_ids=p_swa)
                        if via_chunk:
                            p._announce_reshard_chunk(room, 0, [1], total_pages=1)
                        p.finalize_send(room, aux_index=None)
                    self._pump(*ps, dec)
                    self.assertTrue(dec.is_failed(room))
                    self.assertIn("5D token-major", dec.failure_records[room])
                    self.assertEqual(ps[0]._engine.pushes, [])

    def test_w46_quest_k_summary_raiden_transfer(self):
        """Verify get_raiden_kv_caches and RaidenKVManager ship Quest k_summary
        for uncached full-attention pages alongside KV transfers."""
        pool_off = _pool()
        self.assertEqual(get_raiden_kv_caches(pool_off).quest_k_summary, [])

        p_pool = _pool()
        d_pool = _pool()
        p_ksum = {
            0: torch.zeros((64, 1, 256), dtype=torch.float8_e4m3fn),
            3: torch.zeros((64, 1, 256), dtype=torch.float8_e4m3fn),
        }
        d_ksum = {
            0: torch.zeros((64, 1, 256), dtype=torch.float8_e4m3fn),
            3: torch.zeros((64, 1, 256), dtype=torch.float8_e4m3fn),
        }
        p_pool.get_quest_k_summary = lambda lid: p_ksum.get(lid)
        d_pool.get_quest_k_summary = lambda lid: d_ksum.get(lid)

        p_groups = get_raiden_kv_caches(p_pool)
        d_groups = get_raiden_kv_caches(d_pool)
        self.assertEqual(len(p_groups.quest_k_summary), 2)
        self.assertIs(p_groups.quest_k_summary[0], p_ksum[0])
        self.assertIs(p_groups.quest_k_summary[1], p_ksum[3])

        class _RecordingEngine(_FakeRaidenEngine):
            def __init__(self, **kw):
                super().__init__()
                self.init_kw = kw

        for chunked in (False, True):
            with self.subTest(chunked=chunked):
                with patch.dict(sys.modules, _fake_tpu_sync(_RecordingEngine)):
                    pre = self._prefill()
                    dec = self._decode()
                    for mgr, grp, pool in ((pre, p_groups, p_pool), (dec, d_groups, d_pool)):
                        mgr._engine = None
                        mgr.server_args.nnodes = 1
                        mgr._slot_ceiling = lambda: 4
                        mgr.kv_args.state_types = [StateType.SWA]
                        mgr.kv_args.kv_item_lens = pool.kv_pool.get_contiguous_buf_infos()[2]
                        mgr.kv_item_lens_sum = sum(mgr.kv_args.kv_item_lens)
                        mgr._staging_layers_total = 1
                        mgr._max_request_blocks = lambda: 8
                        mgr._swa_max_request_blocks = lambda: 2
                        mgr.set_kv_caches(grp)
                        mgr.chunked_transfer = chunked
                        mgr._quest_engine.transfer_address = (
                            f"quest://{mgr._control_port + 8}"
                        )
                    self.assertIsNotNone(pre._quest_engine)
                    self.assertIsNotNone(dec._quest_engine)
                    self.assertEqual(
                        pre._quest_engine.init_kw["local_control_port"],
                        pre._control_port + 8,
                    )
                    self.assertEqual(
                        pre._engine.init_kw["num_staging_layers"], 1
                    )
                    self.assertEqual(
                        pre._quest_engine.init_kw["num_staging_layers"], 2
                    )
                    self.assertEqual(
                        pre._quest_engine.init_kw["num_slots"],
                        pre._engine.init_kw["num_slots"],
                    )

                    room = 9100 + int(chunked)
                    bootstrap = [
                        {"rank_ip": "127.0.0.1", "rank_port": pre.rank_port}
                    ]
                    dec.register_decode_request(
                        room, [20, 21], [5], None, bootstrap
                    )
                    self._pump(pre, dec)
                    pre.append_send_blocks(room, [1, 2, 3], swa_block_ids=[9])
                    pre.finalize_send(room, aux_index=None)
                    self._pump(pre, dec)
                    if not chunked:
                        dec._start_whole_pull(room)

                    # Prefill registers only uncached suffix full blocks [2, 3].
                    self.assertEqual(
                        pre._quest_engine.reads[-1],
                        (f"quest:{room}", room, [2, 3]),
                    )
                    # Decode reads only full pages [2, 3] -> [20, 21] (not SWA).
                    s_args, s_kw = dec._quest_engine.started[-1]
                    self.assertEqual(
                        (s_args[:3] if s_args else (
                            s_kw["req_id"], s_kw["uuid"], s_kw["remote_addr"]
                        )),
                        (f"quest:{room}", room, pre.quest_raiden_endpoint),
                    )
                    self.assertEqual(
                        s_args[3] if len(s_args) > 3 else s_kw["remote_block_ids"],
                        [2, 3],
                    )
                    self.assertEqual(
                        s_args[4] if len(s_args) > 4 else s_kw["local_block_ids"],
                        [20, 21],
                    )
                    self.assertTrue(dec.room_has_active_io(room))

                    # Complete primary engine first; room stays active until quest settles.
                    self.assertGreater(dec._pulling.quest_pages(), 0)
                    dec._engine._stats = ([], [str(room)], [])
                    dec._drain_engine()
                    self.assertTrue(dec.room_has_active_io(room))
                    self.assertFalse(dec._side_reads_done(room, dec._completed_recv))

                    dec._quest_engine._stats = ([], [f"quest:{room}"], [])
                    dec._drain_engine()
                    self.assertFalse(dec.room_has_active_io(room))
                    self.assertTrue(dec._side_reads_done(room, dec._completed_recv))
                    self.assertEqual(dec._pulling.quest_pages(), 0)

                    # Full prefix hit (local_blocks=[]): settles without a quest read.
                    hit_room = 9200 + int(chunked)
                    dec.register_decode_request(
                        hit_room, [], [], None, bootstrap
                    )
                    self._pump(pre, dec)
                    pre.append_send_blocks(hit_room, [1, 2], swa_block_ids=[])
                    pre.finalize_send(hit_room, aux_index=None)
                    self._pump(pre, dec)
                    if not chunked:
                        dec._start_whole_pull(hit_room)
                    self.assertIn(f"quest:{hit_room}", dec._completed_recv)
                    self.assertTrue(
                        dec._side_reads_done(hit_room, dec._completed_recv)
                    )

        # #13048: empty-closing chunk on non-unified chunked transfer + quest_capacity backpressure.
        with patch.dict(sys.modules, _fake_tpu_sync(_RecordingEngine)):
            pre = self._prefill()
            dec = self._decode()
            for mgr, grp, pool in ((pre, p_groups, p_pool), (dec, d_groups, d_pool)):
                mgr._engine = None
                mgr.server_args.nnodes = 1
                mgr._slot_ceiling = lambda: 2
                mgr.kv_args.state_types = [StateType.SWA]
                mgr.kv_args.kv_item_lens = pool.kv_pool.get_contiguous_buf_infos()[2]
                mgr.kv_item_lens_sum = sum(mgr.kv_args.kv_item_lens)
                mgr._staging_layers_total = 1
                mgr._max_request_blocks = lambda: 8
                mgr._swa_max_request_blocks = lambda: 2
                mgr.set_kv_caches(grp)
                mgr.chunked_transfer = True
                mgr._quest_engine.transfer_address = f"quest://{mgr._control_port + 8}"
            # Simulate SWAKVPool (no unified_swa_pool) where chunk #0 covered all local pages.
            dec._unified_swa_pool = None
            room = 9300
            bootstrap = [{"rank_ip": "127.0.0.1", "rank_port": pre.rank_port}]
            dec.register_decode_request(room, [20, 21], [], None, bootstrap)
            self._pump(pre, dec)
            pre.append_send_blocks(room, [1, 2], swa_block_ids=[])
            pre._announce_chunk(room, 0, [1, 2], total_pages=2)
            self._pump(pre, dec)
            dec._engine._stats = ([], [f"{room}#0"], [])
            dec._drain_engine()
            pre.finalize_send(room, aux_index=None)
            self._pump(pre, dec)
            # Empty closing chunk still issues quest:<room> instead of skipping.
            self.assertEqual(
                dec._quest_engine.started[-1][0][:3],
                (f"quest:{room}", room, pre.quest_raiden_endpoint),
            )
            self.assertGreater(dec._pulling.quest_pages(), 0)
            # Oversubscribing quest_capacity blocks admission until released.
            self.assertFalse(
                dec._pulling.admit(
                    "blocked", 1, quest_pages=dec._pulling.quest_capacity
                )
            )
            dec._engine._stats = ([], [str(room)], [])
            dec._quest_engine._stats = ([], [f"quest:{room}"], [])
            dec._drain_engine()
            self.assertEqual(dec._pulling.quest_pages(), 0)
            self.assertTrue(dec._side_reads_done(room, dec._completed_recv))

        # #13345 §2: PP>1 RaidenPoolTransfer rejects Quest k_summary instead of dropping it silently.
        import dataclasses

        pp_mgr = self._prefill()
        pp_mgr._pipeline_enabled = True
        pp_groups = dataclasses.replace(
            get_raiden_kv_caches(p_pool), unified_swa_pool=None
        )
        with self.assertRaisesRegex(NotImplementedError, "Quest k_summary"):
            pp_mgr.set_kv_caches(pp_groups)

    def test_w49_layer_major_raiden_pd_transfer_and_guards(self):
        """Verify Raiden LayerMajor KV transfer (full + SWA + Quest, N_pre != N_dec,
        chunked & whole-pull, prefix hits, layout mismatch, and PP>1 / reshard guards)."""
        import dataclasses

        from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
        from sglang_tpu import tpu_platform
        from sglang_tpu.disaggregation.raiden.receiver import RaidenKVReceiver
        from sglang_tpu.disaggregation.raiden.sender import RaidenKVSender
        from sglang_tpu.disaggregation.raiden.serde import LAYER_MAJOR_KV_LAYOUT
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.kv_pool import TpuLayerMajorMHATokenToKVPool

        def _make_lm_swa(size_full: int, size_swa: int) -> SWAKVPool:
            with patch.object(
                tpu_envs.SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K, "get", return_value=48
            ):
                full_p = TpuLayerMajorMHATokenToKVPool(
                    size=size_full,
                    page_size=4,
                    dtype=torch.bfloat16,
                    head_num=2,
                    head_dim=128,
                    layer_num=2,
                    device="cpu",
                    enable_memory_saver=False,
                )
            with patch.object(
                tpu_envs.SGLANG_TPU_MUSE_DECODE_QUEST_TOP_K, "get", return_value=0
            ):
                swa_p = TpuLayerMajorMHATokenToKVPool(
                    size=size_swa,
                    page_size=4,
                    dtype=torch.bfloat16,
                    head_num=2,
                    head_dim=128,
                    layer_num=3,
                    device="cpu",
                    enable_memory_saver=False,
                )
            swa = object.__new__(SWAKVPool)
            swa.full_kv_pool = full_p
            swa.swa_kv_pool = swa_p
            swa.layers_mapping = {
                0: (0, False),
                1: (0, True),
                2: (1, True),
                3: (1, False),
                4: (2, True),
            }
            return swa

        # Deliberately use DIFFERENT num_blocks on prefill vs decode (N_pre != N_dec).
        p_swa = _make_lm_swa(size_full=32, size_swa=24)  # N_full=9, N_swa=7
        d_swa = _make_lm_swa(size_full=64, size_swa=48)  # N_full=17, N_swa=13
        p_groups = get_raiden_kv_caches(p_swa)
        d_groups = get_raiden_kv_caches(d_swa)

        # Root-buffer invariant: every registered tensor must have _is_view() == False.
        for grp in (p_groups, d_groups):
            self.assertEqual(len(grp.full), 1)
            self.assertEqual(len(grp.swa), 1)
            self.assertEqual(len(grp.quest_k_summary), 1)
            self.assertFalse(grp.full[0]._is_view())
            self.assertFalse(grp.swa[0]._is_view())
            self.assertFalse(grp.quest_k_summary[0]._is_view())

        class _RecordingEngine(_FakeRaidenEngine):
            def __init__(self, **kw):
                super().__init__()
                self.init_kw = kw

        for chunked in (False, True):
            with self.subTest(chunked=chunked):
                with patch.dict(sys.modules, _fake_tpu_sync(_RecordingEngine)):
                    pre = self._prefill()
                    dec = self._decode()
                    for mgr, grp, swa in ((pre, p_groups, p_swa), (dec, d_groups, d_swa)):
                        mgr._engine = None
                        mgr._deferred_ack_targets = {}
                        mgr._deferred_ack_poisoned_rooms = set()
                        mgr._staging_outstanding = {}
                        mgr._send_records = {}
                        mgr.deferred_bootstrap = None
                        mgr.is_dummy_cp_rank = False
                        mgr.server_args.nnodes = 1
                        mgr._slot_ceiling = lambda: 4
                        mgr.kv_args.page_size = 4
                        mgr.kv_args.state_types = [StateType.SWA]
                        mgr.kv_args.kv_item_lens = swa.full_kv_pool.get_contiguous_buf_infos()[2]
                        mgr.kv_item_lens_sum = sum(mgr.kv_args.kv_item_lens)
                        mgr.state_item_lens_sum = sum(swa.swa_kv_pool.get_contiguous_buf_infos()[2])
                        mgr._staging_layers_total = 0
                        mgr._max_request_blocks = lambda: 8
                        mgr._swa_max_request_blocks = lambda: 2
                        mgr.set_kv_caches(grp)
                        mgr.chunked_transfer = chunked
                        mgr._engine.transfer_address = f"full://{mgr._control_port}"
                        mgr._swa_engine.transfer_address = f"swa://{mgr._control_port + 2}"
                        mgr._quest_engine.transfer_address = f"quest://{mgr._control_port + 8}"
                        self.assertEqual(mgr.kv_layout, LAYER_MAJOR_KV_LAYOUT)
                        self.assertEqual(mgr._full_engine_max_blocks, 8 * 2)
                        self.assertEqual(mgr._swa_engine_max_blocks, 2 * 3)
                        self.assertEqual(mgr._quest_engine_max_blocks, 8 * 2)

                    # Exercise RaidenKVSender + RaidenKVReceiver with partial prefix hit:
                    # Prefill computes 4 full pages [1, 2, 3, 4] & 2 SWA pages [1, 2];
                    # Decode has 1-page prefix hit so only requests 3 full pages [10, 11, 12] & 2 SWA [5, 6].
                    room = 9400 + int(chunked)
                    bootstrap = [{"rank_ip": "127.0.0.1", "rank_port": pre.rank_port}]
                    recv = object.__new__(RaidenKVReceiver)
                    recv.kv_mgr = dec
                    recv.bootstrap_room = room
                    recv.bootstrap_infos = bootstrap
                    recv.conclude_state = None
                    recv.send_metadata(
                        np.array([10, 11, 12], dtype=np.int32),
                        aux_index=None,
                        state_indices=[np.array([5, 6], dtype=np.int32)],
                    )
                    self._pump(pre, dec)

                    sender = object.__new__(RaidenKVSender)
                    sender.kv_mgr = pre
                    sender.bootstrap_room = room
                    sender.aux_index = None
                    sender.num_kv_indices = 4
                    sender._started = False
                    sender._transfer_start_time = None
                    sender._transfer_metric = KVTransferMetric()
                    sender._transfer_num_kv_indices = sender._transfer_num_state_indices = 0
                    pre.get_kv_replica_factor = lambda: 1
                    pre._prefill.announce_pages = 2 * 2  # 2 logical pages * 2 full layers
                    if chunked:
                        sender._last_chunk = False
                        sender.send(np.array([1, 2], dtype=np.int32), state_indices=None)
                        self._pump(pre, dec)
                        dec._engine._stats = ([], [f"{room}#0"], [])
                        dec._drain_engine()
                        sender._last_chunk = True
                        sender.send(
                            np.array([3, 4], dtype=np.int32),
                            state_indices=[np.array([1, 2], dtype=np.int32)],
                        )
                    else:
                        sender._last_chunk = True
                        sender.send(
                            np.array([1, 2, 3, 4], dtype=np.int32),
                            state_indices=[np.array([1, 2], dtype=np.int32)],
                        )
                    self._pump(pre, dec)
                    if chunked:
                        dec.maybe_start_pull(room)
                    else:
                        dec._start_whole_pull(room)

                    # Verify exact flat block pairing across N_pre != N_dec!
                    # Full suffix: pre [2, 3, 4] (N_pre=9, L=2) -> dec [10, 11, 12] (N_dec=17, L=2)
                    exp_full_pairs = [
                        (l * 9 + p, l * 17 + d)
                        for p, d in zip((2, 3, 4), (10, 11, 12))
                        for l in range(2)
                    ]
                    got_full_pairs = [
                        (r, l)
                        for call_args, _ in dec._engine.started
                        for r, l in zip(call_args[3], call_args[4])
                    ]
                    self.assertEqual(got_full_pairs, exp_full_pairs)

                    # SWA: pre [1, 2] (N_pre=7, L=3) -> dec [5, 6] (N_dec=13, L=3)
                    exp_swa_pairs = [
                        (l * 7 + p, l * 13 + d)
                        for p, d in zip((1, 2), (5, 6))
                        for l in range(3)
                    ]
                    got_swa_pairs = [
                        (r, l)
                        for call_args, _ in dec._swa_engine.started
                        for r, l in zip(call_args[3], call_args[4])
                    ]
                    self.assertEqual(got_swa_pairs, exp_swa_pairs)

                    # Quest: shares exact same flat (L=2, N_pre=9 -> N_dec=17) index space!
                    got_quest_pairs = [
                        (r, l)
                        for call_args, _ in dec._quest_engine.started
                        for r, l in zip(call_args[3], call_args[4])
                    ]
                    self.assertEqual(got_quest_pairs, exp_full_pairs)

        # Guards: PP>1 pipeline transfer and asymmetric TP resharding raise NotImplementedError.
        pp_mgr = self._prefill()
        pp_mgr._pipeline_enabled = True
        with self.assertRaisesRegex(NotImplementedError, "layer-major"):
            pp_mgr.set_kv_caches(
                dataclasses.replace(p_groups, quest_k_summary=[])
            )
        asym_dec = self._decode()
        asym_dec._full_layer_major_pool = d_swa.full_kv_pool
        with self.assertRaisesRegex(NotImplementedError, "layer-major"):
            asym_dec.register_decode_request(
                9500, [1], [], None, [{"rank_ip": "127.0.0.1", "rank_port": 1}, {"rank_ip": "127.0.0.1", "rank_port": 2}]
            )

        # Platform gate: allows Raiden PP=1 disaggregation; rejects non-raiden & PP>1.
        ok_cfg = SimpleNamespace(
            disaggregation_mode="decode",
            disaggregation_transfer_backend="raiden",
            pp_size=1,
            attention_backend="pallas_tpu_rpa_v3",
            speculative_algorithm=None,
            enable_hierarchical_cache=False,
            enable_unified_memory=False,
        )
        with (
            patch("sglang.srt.arg_groups.overrides.resolving_view", return_value=ok_cfg),
            patch("sglang.srt.arg_groups.overrides.attention_backends_of", return_value=()),
            patch("sglang.srt.arg_groups.overrides.model_config_of", return_value=SimpleNamespace()),
            patch("sglang.srt.configs.hybrid_arch.mambaish_config", return_value=None),
            patch.object(tpu_envs.SGLANG_TPU_USE_BLOCK_MAJOR_KV, "get", return_value=False),
            patch.object(tpu_envs.SGLANG_RAIDEN_PIPELINE_TRANSFER, "get", return_value=False),
        ):
            tpu_platform._check_layer_major_supported(ok_cfg)
            bad_pp = SimpleNamespace(**{**ok_cfg.__dict__, "pp_size": 2})
            with patch("sglang.srt.arg_groups.overrides.resolving_view", return_value=bad_pp):
                with self.assertRaisesRegex(ValueError, "pipeline-parallel"):
                    tpu_platform._check_layer_major_supported(bad_pp)


if __name__ == "__main__":
    unittest.main()
