# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for TPU unified KV pool speculative draft HiCache sidecars."""

from __future__ import annotations

import importlib.util
import pathlib
import sys
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

from sglang.srt.managers.cache_controller import BatchDoneCounter, CacheOperation
from sglang.srt.mem_cache import hicache_auto_size
from sglang.srt.mem_cache.hicache_storage import PoolName as PN
from sglang.srt.mem_cache.hicache_storage import PoolTransfer as PT
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler as hpa
from sglang.srt.mem_cache.pool_host.group import HostPoolGroup
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import base_spec_worker as bsw
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm as SA
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu import kv_pool_host as kph
from sglang_tpu import unified_kv_pool as ukp
from sglang_tpu.hooks import draft_kv_pool as dkp_hooks
from sglang_tpu.kv_pool import TpuBlockMajorMHATokenToKVPool, TpuFusedMHATokenToKVPool
from sglang_tpu.tpu_dma_hicache import page_major_tensors as pm_tensors
from sglang_tpu.tpu_dma_hybrid_cache_controller import TpuDMAHybridCacheController

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _load(rel: str):
    p = pathlib.Path(__file__).resolve().parent / rel
    spec = importlib.util.spec_from_file_location(p.stem, p)
    mod = importlib.util.module_from_spec(spec)
    sys.modules[p.stem] = mod
    spec.loader.exec_module(mod)
    return mod


_draft_ut = _load("test_tpu_unified_spec_draft.py")


class _InMemoryDMA:
    def __init__(self, io_backend: str, device_pool, page_num: int, *, draft_pools=()):
        self.dev = [t for p in (device_pool, *draft_pools) for t in pm_tensors(p)]
        self.host = [
            torch.zeros((page_num, *t.shape[1:]), dtype=t.dtype) for t in self.dev
        ]

    def backup(self, dp, hp):
        for d, h in zip(self.dev, self.host, strict=True):
            h[list(hp)] = d[list(dp)]
        return kph.NOOP_EVENT

    def load(self, hp, dp):
        for d, h in zip(self.dev, self.host, strict=True):
            d[list(dp)] = h[list(hp)]
        return kph.NOOP_EVENT

    destroy = lambda self: None


def make_target(size=64, full_ids=(0, 3), swa_ids=(1, 2, 4, 5, 6)):
    sp = ukp.AttnLayerSpec
    kw = {"size": size, "page_size": 4, "dtype": torch.bfloat16, "device": "cpu"}
    pool = ukp.TpuUnifiedSWAKVPool(
        full=sp(2, 128, full_ids), swa=sp(2, 128, swa_ids), **kw
    )
    alloc = ukp.TpuUnifiedSWATokenToKVPoolAllocator(
        kvcache=pool, need_sort=False, sliding_window_size=8, **kw
    )
    return pool, alloc


def attach_draft(
    alloc, full_layers=(), swa_layers=(), head_dim=64, pool_cls=TpuFusedMHATokenToKVPool
):
    fl, sl = list(full_layers), list(swa_layers)
    ft, ds = alloc.size_full, max(32, alloc.size_full // 3 // 32 * 32)
    kw = {
        "page_size": 4,
        "dtype": torch.bfloat16,
        "head_num": 4,
        "head_dim": head_dim,
        "device": "cpu",
        "enable_memory_saver": False,
    }
    pool = (
        SWAKVPool(
            size=ft,
            size_swa=ds,
            swa_attention_layer_ids=sl,
            full_attention_layer_ids=fl,
            token_to_kv_pool_class=pool_cls,
            **kw,
        )
        if sl
        else pool_cls(size=ft, layer_num=len(fl), **kw)
    )
    kvc = NS(
        is_hybrid_swa=bool(sl),
        sliding_window_size=8 if sl else None,
        model_config=NS(sliding_window_size=None),
        layer_info=NS(full_attention_layer_ids=fl, swa_attention_layer_ids=sl),
    )
    alloc.attach_draft_kv_pool(kvc, pool)
    return pool


def _fill(bufs, pages: list[int]) -> list[torch.Tensor]:
    out = []
    for b in bufs:
        v = torch.randn((len(pages), *b.shape[1:]), dtype=b.dtype)
        b[pages] = v
        out.append(v.clone())
    return out


def _pair(pool, host_size: float = 0.0):
    return kph.TpuDMAUnifiedHostKVPool.build_pair(
        pool,
        io_backend="tpu-sync",
        host_to_device_ratio=2.0,
        host_size=host_size,
        page_size=4,
    )


def _entry(nm, hp, dp, lm, mx=7, **kw):
    return hpa.build_pool_entry(
        name=nm,
        host_pool=hp,
        device_pool=dp,
        layer_mapping=lm,
        transfer_layer_id_max=mx,
        **kw,
    )


class TestUnifiedSpecHiCacheSidecars(unittest.TestCase):
    def setUp(self) -> None:
        reset_context()
        publish(ServerArgs(model_path="dummy"), role="scheduler")
        self.addCleanup(reset_context)
        kph.register_unified_hicache_strategy()
        op, os_fn, od_fn = (
            bsw.BaseSpecWorker._build_hicache_draft_plan,
            hpa.build_swa_draft_pools,
            hicache_auto_size._draft_bytes,
        )
        mem = NS(
            hicache_io_backend="tpu-sync",
            hicache_mem_layout="page_first",
            hicache_ratio=2.0,
            hicache_size=0.0,
        )
        wrap_plan = lambda w: dkp_hooks.build_unified_hicache_draft_plan(op, w)
        wrap_swa = lambda *a, **kw: dkp_hooks.bind_unified_swa_draft_host_pool(
            os_fn(*a, **kw), *a, **kw
        )
        wrap_draft_bytes = lambda t, d: dkp_hooks.price_unified_hicache_draft_bytes(
            od_fn, t, d
        )
        host_cls = lambda *_, **__: kph.tpu_dma_host_kv_pool_cls("tpu-sync")
        for p in (
            patch.object(bsw.BaseSpecWorker, "_build_hicache_draft_plan", wrap_plan),
            patch.object(hpa, "build_swa_draft_pools", wrap_swa),
            patch.object(hicache_auto_size, "_draft_bytes", wrap_draft_bytes),
            patch.object(kph, "create_tpu_dma_kv_transfer", side_effect=_InMemoryDMA),
            patch.object(
                kph,
                "host_memory_preflight",
                side_effect=lambda lengths, **_: (sum(lengths), 1 << 40),
            ),
            patch(
                "sglang.srt.platforms.current_platform.get_mha_kv_pool_host_cls",
                side_effect=host_cls,
            ),
            patch(
                "sglang.srt.platforms.current_platform.get_device_pool_kv_host_cls",
                side_effect=host_cls,
            ),
            patch.object(hpa, "get_memory", return_value=mem),
        ):
            p.start()
            self.addCleanup(p.stop)

    def _roundtrip(self, d_full, d_swa, swa_ids=(1, 2, 4, 5, 6)) -> None:
        tp, ta = make_target(size=128, swa_ids=swa_ids)
        dp = attach_draft(ta, d_full, d_swa)
        kv_h, swa_h = _pair(tp)
        fm, sm = kph._unified_swa_layer_mappings(tp)
        mx, sa = max(fm.keys() | sm.keys()) + 1, ta.swa_attn_allocator
        grp = HostPoolGroup(
            [
                _entry(PN.KV, kv_h, tp, fm, mx, is_anchor=True),
                _entry(
                    PN.SWA,
                    swa_h,
                    tp,
                    sm,
                    mx,
                    device_alloc_fn=sa.alloc,
                    device_free_fn=sa.free,
                ),
            ]
        )
        ctrl = object.__new__(TpuDMAHybridCacheController)
        ctrl.mem_pool_device_allocator, ctrl.mem_pool_host = ta, grp
        ctrl.page_size, ctrl.io_backend, ctrl.device = 4, "tpu-sync", "cpu"
        ctrl.write_queue, ctrl.load_queue, ctrl.ack_write_queue, ctrl.ack_load_queue = (
            [],
            [],
            [],
            [],
        )
        ctrl.layer_done_counter = BatchDoneCounter()
        ctrl.transfer_layer_id_max = mx
        specs, entries = hpa.build_hicache_draft_sidecars(
            draft_device_pools=(dp,),
            tree_cache=NS(
                cache_controller=ctrl,
                token_to_kv_pool_allocator=ta,
                req_to_token_pool=None,
            ),
        )
        for e in entries:
            grp.add_entry(e)

        df, ds = ta.full_attn_allocator.alloc(8), sa.alloc(8)
        ta.set_full_to_swa_mapping(df, ds)
        fp, sp = (df[::4] // 4).tolist(), (ds[::4] // 4).tolist()
        t_bufs, d_sub, sc = (
            tp.kv_pool.page_buffers(),
            (dp.swa_kv_pool if d_swa else dp),
            ta.draft_swa_sidecar,
        )
        exp_tf, exp_ts = _fill(t_bufs, fp), _fill(t_bufs, tp.expand_swa_pages(sp))
        exp_d = _fill(
            pm_tensors(d_sub),
            sc.translate_pages(torch.tensor(sp)).tolist() if d_swa else fp,
        )

        hf = grp.alloc(8, pool=PN.KV)
        xfers = [PT(name=PN.SWA, device_indices=ds)] + [
            PT(name=s.pool_name, indices_from_pool=s.indices_from_pool) for s in specs
        ]
        res = grp.resolve_host_transfers(
            xfers, primary_device_indices=df, primary_host_indices=hf
        )
        hs = next(t.host_indices for t in res if t.name == PN.SWA)
        ctrl.write_queue.append(CacheOperation(hf, df, node_id=1, pool_transfers=res))
        ctrl.start_writing()
        for b in (*t_bufs, *pm_tensors(d_sub)):
            b.zero_()

        nf, ns = ta.full_attn_allocator.alloc(8), sa.alloc(8)
        ta.set_full_to_swa_mapping(nf, ns)
        r_xf = [PT(name=PN.SWA, host_indices=hs, device_indices=ns)] + [
            PT(
                name=s.pool_name,
                indices_from_pool=s.indices_from_pool,
                host_indices=hf if s.indices_from_pool == PN.KV else hs,
                device_indices=nf if s.indices_from_pool == PN.KV else ns,
            )
            for s in specs
        ]
        ctrl.load_queue.append(CacheOperation(hf, nf, node_id=2, pool_transfers=r_xf))
        ctrl.start_loading()

        nfp, nsp = (nf[::4] // 4).tolist(), (ns[::4] // 4).tolist()
        self.assertNotEqual(nfp, fp)
        ndp = sc.translate_pages(torch.tensor(nsp)).tolist() if d_swa else nfp
        for bufs, idx, exps in (
            (t_bufs, nfp, exp_tf),
            (t_bufs, tp.expand_swa_pages(nsp), exp_ts),
            (pm_tensors(d_sub), ndp, exp_d),
        ):
            for b, e in zip(bufs, exps):
                self.assertTrue(torch.equal(b[idx], e))

        st = swa_h._state
        grp.release_transfers(res)
        grp.free(hf, pool=PN.KV)
        self.assertEqual(
            (len(st._compact_swa_free), st._host_to_compact_swa),
            (st.page_num // st.num_swa_groups, {}),
        )

    def test_backup_evict_reload_and_host_free(self):
        self._roundtrip((0, 1), ())
        self._roundtrip((), (0, 1))
        self._roundtrip((), (0, 1), swa_ids=(1, 2))  # M_T == 1 compact device sidecar

    def test_copricing_plan_and_gates(self):
        with patch.object(kph, "sync_fixed_hicache_size", side_effect=lambda t, _: t):
            kv0, _ = _pair(make_target(size=192)[0], host_size=0.01)
            for fl, sl in (((), (0, 1, 2, 3)), ((0, 1), ())):
                p, a = make_target(size=192)
                d = attach_draft(a, fl, sl, head_dim=128)
                if sl:
                    # Shrink device SWA working set below target SWA logical capacity
                    # (192 // 3 = 64 tokens) to verify host auto-size scales to 64.
                    d = SWAKVPool(
                        size=p.size,
                        size_swa=32,
                        page_size=4,
                        dtype=torch.bfloat16,
                        head_num=4,
                        head_dim=128,
                        swa_attention_layer_ids=list(sl),
                        full_attention_layer_ids=[],
                        device="cpu",
                        enable_memory_saver=False,
                        token_to_kv_pool_class=TpuFusedMHATokenToKVPool,
                    )
                # Draft host sidecars stay outside --hicache-size (matching separate).
                self.assertEqual(_pair(p, host_size=0.01)[0].page_num, kv0.page_num)
                target_cap = (
                    ((p.size // p.page_size) // p.layout.num_swa_groups) * p.page_size
                    if sl
                    else p.size
                )
                sub = d.swa_kv_pool if sl else d
                exp = hicache_auto_size._pool_bytes(sub) * target_cap // sub.size
                self.assertEqual(hicache_auto_size._draft_bytes(p, d), exp)

        tp, ta = make_target()
        self.assertFalse(tp.supports_packed_hicache_draft)
        dp = attach_draft(ta, (0,))
        r1 = NS(
            token_to_kv_pool=dp,
            runner_ids=NS(is_fused_draft=False),
            model_config=NS(
                num_nextn_predict_layers=1,
                hf_config=NS(architectures=["EagleLlamaForCausalLM"]),
            ),
        )
        w = object.__new__(bsw.BaseSpecWorker)
        w._target_worker = NS(
            model_runner=NS(
                token_to_kv_pool=tp, mtp_draft_device_pools=(), spec_algorithm=SA.EAGLE
            )
        )
        w._draft_worker = NS(draft_runners=[r1])
        mem_on = NS(
            enable_hierarchical_cache=True, enable_unified_cache_external_linker=False
        )
        with patch.object(bsw, "get_memory", return_value=mem_on):
            plan = w._build_hicache_draft_plan()
            self.assertEqual(
                (plan.mode, plan.device_pools), (bsw.HiCacheDraftMode.SIDECAR, (dp,))
            )
            w._draft_worker = NS(draft_runners=[r1, r1])
            with self.assertRaisesRegex(NotImplementedError, "Multi-runner MTP"):
                w._build_hicache_draft_plan()

        _, swa_h_chk = _pair(make_target()[0])
        with self.assertRaisesRegex(TypeError, "TpuDMAHostKVPool"):
            swa_h_chk.bind_draft_swa_sidecar(NS())
        bm = attach_draft(
            make_target()[1], (), (0, 1), pool_cls=TpuBlockMajorMHATokenToKVPool
        )
        self.assertEqual(bm.get_contiguous_buf_infos(), ([], [], []))

        ctx = _draft_ut.TestDraftCoPricingAndValidation()._ctx
        t_mc = _draft_ut._mc([0, 1], [2, 3, 4, 5, 6, 7])
        kvc_swa = _draft_ut._kvc(t_mc, draft_mc=_draft_ut._mc([], [0, 1], window=64))
        with ctx(max_running_requests=2, page_size=16):
            dev_only = ukp.TpuUnifiedSWAPoolConfigurator(kvc_swa).calculate_pool_sizes(
                64 << 20, page_size=16
            )
        with ctx(
            enable_hierarchical_cache=True,
            hicache_io_backend="tpu-sync",
            max_running_requests=2,
            page_size=16,
        ):
            with_hc = ukp.TpuUnifiedSWAPoolConfigurator(kvc_swa).calculate_pool_sizes(
                64 << 20, page_size=16
            )
            self.assertGreater(
                with_hc.full_max_total_num_tokens, dev_only.full_max_total_num_tokens
            )
        kvc = _draft_ut._kvc(
            _draft_ut._mc([0, 1], [2, 3]), draft_mc=_draft_ut._mc([0], [])
        )
        with ctx(enable_hierarchical_cache=True, hicache_io_backend="tpu-sync"):
            self.assertTrue(ukp.unified_kv_pool_enabled(kvc))

    def test_write_back_swa_copy_ahead_and_host_alloc_extend_no_d2h(self):
        from sglang.srt.mem_cache.allocator import swa
        from sglang.srt.mem_cache.cache_init_params import CacheInitParams
        from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
        from sglang.srt.mem_cache.unified_cache.components import ComponentType as CT
        from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
        from sglang.test.tree_slots import tree_slots_of
        from sglang_tpu.allocator_tpu import TpuPagedTokenToKVPoolAllocator
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.hicache_write_back_copy_ahead import attach_copy_ahead

        # 1. Unified write_back defaults SWA copy-ahead to 131072 without shrinking Full.
        tp, ta = make_target(size=128)
        rp = ReqToTokenPool(
            size=4, max_context_len=64, device="cpu", enable_memory_saver=False
        )
        cache = UnifiedRadixCache(
            CacheInitParams(
                disable=False,
                req_to_token_pool=rp,
                token_to_kv_pool_allocator=ta,
                page_size=4,
                sliding_window_size=8,
                tree_slots=tree_slots_of((CT.FULL, CT.SWA), window=8),
                tree_core_backend="python",
            )
        )
        ctrl = object.__new__(TpuDMAHybridCacheController)
        ctrl.write_policy = "write_back"
        cache.cache_controller = ctrl
        cache.tree_core.has_swa_host_pool = True

        with (
            tpu_envs.SGLANG_TPU_HICACHE_WRITE_BACK_COPY_AHEAD_TOKENS.override(None),
            tpu_envs.SGLANG_TPU_HICACHE_WRITE_BACK_SWA_COPY_AHEAD_TOKENS.override(None),
        ):
            attach_copy_ahead(cache=cache, chunked_prefill_size=4096)
            ca = cache._write_back_copy_ahead
            self.assertEqual(
                (ca.copy_ahead_tokens, ca.swa_copy_ahead_tokens), (16384, 131072)
            )
            with (
                patch.object(ca, "_cover_full") as cf,
                patch.object(ca, "_cover_swa") as cs,
            ):
                ca.refill()
                self.assertEqual(cf.call_args.kwargs["budget"], 16384)
                self.assertEqual(cs.call_args.kwargs["budget"], 131072)

        with tpu_envs.SGLANG_TPU_HICACHE_WRITE_BACK_SWA_COPY_AHEAD_TOKENS.override(500):
            attach_copy_ahead(cache=cache, chunked_prefill_size=4096)
            self.assertEqual(cache._write_back_copy_ahead.swa_copy_ahead_tokens, 500)

        # 2. alloc_extend updates full_to_swa_index_mapping + draft SWA sidecar from host
        #    buffers without reading back from device ("meta" raises on any D2H copy).
        with (
            patch.object(swa, "_is_tpu", True),
            patch.object(
                swa,
                "TpuPagedTokenToKVPoolAllocator",
                TpuPagedTokenToKVPoolAllocator,
                create=True,
            ),
        ):
            _, ta_meta = make_target(size=64)
            dp_meta = attach_draft(ta_meta, (), (0, 1))
            ta_meta.full_attn_allocator.device = "meta"
            ta_meta.swa_attn_allocator.device = "meta"
            z0, neg1, s8 = torch.tensor([0]), torch.tensor([-1]), torch.tensor([8])
            out_cpu1 = torch.empty((8,), dtype=torch.int32)
            out_dev = ta_meta.alloc_extend(
                z0, z0, s8, s8, neg1, 8, out_indices_cpu=out_cpu1
            )
            self.assertEqual(out_dev.device.type, "meta")

            out_cpu = torch.empty((8,), dtype=torch.int32)
            s16 = torch.tensor([16])
            last = out_cpu1[-1:].long()
            out_dev2 = ta_meta.alloc_extend(
                s8, s8, s16, s16, last, 8, out_indices_cpu=out_cpu
            )
            self.assertEqual(out_dev2.device.type, "meta")
            self.assertTrue(
                torch.all(ta_meta.full_to_swa_index_mapping[out_cpu.long()] > 0)
            )
            self.assertTrue(
                torch.all(dp_meta.full_to_swa_index_mapping[out_cpu.long()] > 0)
            )

    def test_hicache_draft_swa_window_sizing_and_multiplier_env(self):
        from contextlib import nullcontext

        from sglang.srt.runtime_context import get_context, get_parallel
        from sglang_tpu.envs import envs as tpu_envs

        self.assertEqual(
            tpu_envs.SGLANG_TPU_SPEC_DRAFT_SWA_WINDOW_MULTIPLIER.get(), 4.0
        )
        for mult, expected in ((None, 192), (6.0, 272), (2.5, 136)):
            env_ctx = (
                nullcontext()
                if mult is None
                else tpu_envs.SGLANG_TPU_SPEC_DRAFT_SWA_WINDOW_MULTIPLIER.override(mult)
            )
            with (
                env_ctx,
                get_context().override_server_args(
                    enable_hierarchical_cache=True,
                    max_running_requests=4,
                    speculative_num_draft_tokens=8,
                    chunked_prefill_size=4096,
                    page_size=256,
                ),
                get_parallel().override(attn_dp_size=1),
            ):
                pages = ukp._compute_draft_swa_pages(
                    10000,
                    page_size=256,
                    num_swa_groups=3,
                    sliding_window_size=2048,
                )
                self.assertEqual(pages, expected)
                if mult is None:
                    self.assertEqual(
                        ukp._compute_draft_swa_pages(
                            400,
                            page_size=256,
                            num_swa_groups=3,
                            sliding_window_size=2048,
                        ),
                        96,
                    )

        with tpu_envs.SGLANG_TPU_SPEC_DRAFT_SWA_WINDOW_MULTIPLIER.override(0.0):
            with self.assertRaisesRegex(
                ValueError, "SGLANG_TPU_SPEC_DRAFT_SWA_WINDOW_MULTIPLIER"
            ):
                ukp._compute_draft_swa_pages(
                    1000, page_size=256, num_swa_groups=3, sliding_window_size=2048
                )

    def test_multi_runner_precheck_and_dflash_hicache_roundtrip(self):
        from sglang_tpu.dflash_draft_kv_write import _scatter_layer_kv

        ctx = _draft_ut.TestDraftCoPricingAndValidation()._ctx
        t_mc = _draft_ut._mc([0, 1], [2, 3, 4, 5, 6, 7])

        # Multi-runner MTP + HiCache fails fast in _unsupported_reason before load.
        kvc_mr = _draft_ut._kvc(
            t_mc, algo=SA.EAGLE, draft_mc=_draft_ut._mc([0], []), runners=2
        )
        with ctx(
            enable_hierarchical_cache=True,
            hicache_io_backend="tpu-sync",
            enable_multi_layer_eagle=True,
            speculative_num_steps=2,
            speculative_num_draft_tokens=3,
        ):
            with self.assertRaisesRegex(ValueError, "multi-runner MTP"):
                ukp.unified_kv_pool_enabled(kvc_mr)

        # DFLASH & DSPARK pass unified HiCache gates, build SIDECAR plans via
        # BaseSpecWorker._draft_model_runners(), and survive DFLASH KV scatter +
        # DMA backup -> clear -> reload.
        mem_on = NS(
            enable_hierarchical_cache=True, enable_unified_cache_external_linker=False
        )
        for algo in (SA.DFLASH, SA.DSPARK):
            kvc_df = _draft_ut._kvc(
                t_mc, algo=algo, draft_mc=_draft_ut._mc([], [0, 1], window=64)
            )
            with ctx(
                exp_spec=True,
                speculative_algorithm=algo.name,
                enable_hierarchical_cache=True,
                hicache_io_backend="tpu-sync",
            ):
                self.assertTrue(ukp.unified_kv_pool_enabled(kvc_df))

            tp, ta = make_target(size=64)
            dp = attach_draft(ta, (), (0, 1))
            r_df = NS(
                token_to_kv_pool=dp,
                runner_ids=NS(is_fused_draft=False),
                model_config=NS(
                    num_nextn_predict_layers=None,
                    hf_config=NS(architectures=["DFlash2DraftModel"]),
                ),
            )
            w = object.__new__(bsw.BaseSpecWorker)
            w._target_worker = NS(
                model_runner=NS(
                    token_to_kv_pool=tp, mtp_draft_device_pools=(), spec_algorithm=algo
                )
            )
            w._draft_worker = NS(model_runner=r_df)
            with patch.object(bsw, "get_memory", return_value=mem_on):
                plan = w._build_hicache_draft_plan()
                self.assertEqual(
                    (plan.mode, plan.device_pools),
                    (bsw.HiCacheDraftMode.SIDECAR, (dp,)),
                )

        # End-to-end DFLASH _scatter_layer_kv + unified HiCache backup & reload.
        tp, ta = make_target(size=64)
        dp = attach_draft(ta, (), (0,))
        kv_h, swa_h = _pair(tp)
        fm, sm = kph._unified_swa_layer_mappings(tp)
        mx, sa = max(fm.keys() | sm.keys()) + 1, ta.swa_attn_allocator
        grp = HostPoolGroup(
            [
                _entry(PN.KV, kv_h, tp, fm, mx, is_anchor=True),
                _entry(
                    PN.SWA,
                    swa_h,
                    tp,
                    sm,
                    mx,
                    device_alloc_fn=sa.alloc,
                    device_free_fn=sa.free,
                ),
            ]
        )
        ctrl = object.__new__(TpuDMAHybridCacheController)
        ctrl.mem_pool_device_allocator, ctrl.mem_pool_host = ta, grp
        ctrl.page_size, ctrl.io_backend, ctrl.device = 4, "tpu-sync", "cpu"
        ctrl.write_queue, ctrl.load_queue, ctrl.ack_write_queue, ctrl.ack_load_queue = (
            [],
            [],
            [],
            [],
        )
        ctrl.layer_done_counter = BatchDoneCounter()
        ctrl.transfer_layer_id_max = mx
        specs, entries = hpa.build_hicache_draft_sidecars(
            draft_device_pools=(dp,),
            tree_cache=NS(
                cache_controller=ctrl,
                token_to_kv_pool_allocator=ta,
                req_to_token_pool=None,
            ),
        )
        for e in entries:
            grp.add_entry(e)
        df, ds = ta.full_attn_allocator.alloc(8), sa.alloc(8)
        ta.set_full_to_swa_mapping(df, ds)
        locs = dp.translate_loc_from_full_to_swa(df)
        k_tok = torch.randn((8, 4, 64), dtype=torch.bfloat16)
        v_tok = torch.randn((8, 4, 64), dtype=torch.bfloat16)
        _scatter_layer_kv(
            kv_pool=dp.swa_kv_pool, layer_idx=0, loc=locs, k=k_tok, v=v_tok
        )

        hf = grp.alloc(8, pool=PN.KV)
        xfers = [PT(name=PN.SWA, device_indices=ds)] + [
            PT(name=s.pool_name, indices_from_pool=s.indices_from_pool) for s in specs
        ]
        res = grp.resolve_host_transfers(
            xfers, primary_device_indices=df, primary_host_indices=hf
        )
        hs = next(t.host_indices for t in res if t.name == PN.SWA)
        ctrl.write_queue.append(CacheOperation(hf, df, node_id=1, pool_transfers=res))
        ctrl.start_writing()
        for b in pm_tensors(dp.swa_kv_pool):
            b.zero_()

        nf, ns = ta.full_attn_allocator.alloc(8), sa.alloc(8)
        ta.set_full_to_swa_mapping(nf, ns)
        r_xf = [PT(name=PN.SWA, host_indices=hs, device_indices=ns)] + [
            PT(
                name=s.pool_name,
                indices_from_pool=s.indices_from_pool,
                host_indices=hs,
                device_indices=ns,
            )
            for s in specs
        ]
        ctrl.load_queue.append(CacheOperation(hf, nf, node_id=2, pool_transfers=r_xf))
        ctrl.start_loading()
        new_locs = dp.translate_loc_from_full_to_swa(nf)
        flat = dp.swa_kv_pool.get_fused_kv_buffer(0).flatten(0, 1)
        self.assertTrue(torch.equal(flat[new_locs, :4, 0, :64], k_tok))
        self.assertTrue(torch.equal(flat[new_locs, :4, 1, :64], v_tok))

    def test_full_only_host_pool_group_skips_swa_draft_sidecar(self):
        # P/D decode with pd_decode_swa_hicache builds a HostPoolGroup with
        # only PoolName.KV (no PoolName.SWA) for both separate SWAKVPool and
        # unified TpuUnifiedSWAKVPool targets; SWA drafts (e.g. Muse DFlash)
        # keep SWA KV on device and must return no DRAFT_SWA sidecar.
        sep_target = SWAKVPool(
            size=64,
            size_swa=32,
            page_size=4,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=128,
            swa_attention_layer_ids=[1, 2],
            full_attention_layer_ids=[0, 3],
            device="cpu",
            enable_memory_saver=False,
            token_to_kv_pool_class=TpuFusedMHATokenToKVPool,
        )
        sep_kv_host = hpa.build_kv_host_pool(
            kv_pool=sep_target.full_kv_pool,
            page_size=4,
            pool_label="full",
        )
        sep_grp = HostPoolGroup(
            [
                _entry(
                    PN.KV,
                    sep_kv_host,
                    sep_target.full_kv_pool,
                    {0: 0, 3: 1},
                    4,
                    is_anchor=True,
                )
            ]
        )
        sep_draft = SWAKVPool(
            size=64,
            size_swa=32,
            page_size=4,
            dtype=torch.bfloat16,
            head_num=4,
            head_dim=64,
            swa_attention_layer_ids=[0, 1],
            full_attention_layer_ids=[],
            device="cpu",
            enable_memory_saver=False,
            token_to_kv_pool_class=TpuFusedMHATokenToKVPool,
        )
        sep_tc = NS(cache_controller=NS(mem_pool_host=sep_grp, page_size=4))
        # The static SWA pools back their window up to host pool ``swa``.
        with patch.object(hpa, "target_window_host_pool", return_value=PN.SWA):
            self.assertEqual(
                hpa.build_hicache_draft_sidecars(
                    draft_device_pools=(sep_draft,), tree_cache=sep_tc
                ),
                ([], []),
            )
        self.assertEqual(list(sep_grp.entry_map), [PN.KV])

        tp, ta = make_target(size=64)
        kv_h, _ = _pair(tp)
        fm, sm = kph._unified_swa_layer_mappings(tp)
        mx = max(fm.keys() | sm.keys()) + 1
        uni_grp = HostPoolGroup([_entry(PN.KV, kv_h, tp, fm, mx, is_anchor=True)])
        uni_tc = NS(
            cache_controller=NS(
                mem_pool_host=uni_grp, page_size=4, transfer_layer_id_max=mx
            ),
            token_to_kv_pool_allocator=ta,
            req_to_token_pool=None,
        )
        uni_swa_draft = attach_draft(ta, (), (0, 1))
        self.assertEqual(
            hpa.build_hicache_draft_sidecars(
                draft_device_pools=(uni_swa_draft,), tree_cache=uni_tc
            ),
            ([], []),
        )
        self.assertEqual(list(uni_grp.entry_map), [PN.KV])

        # Full-attention drafts (e.g. EAGLE3) still attach PoolName.DRAFT to KV.
        _, ta_full = make_target(size=64)
        uni_full_draft = attach_draft(ta_full, (0, 1), ())
        specs, entries = hpa.build_hicache_draft_sidecars(
            draft_device_pools=(uni_full_draft,), tree_cache=uni_tc
        )
        self.assertEqual([s.pool_name for s in specs], [PN.DRAFT])
        self.assertEqual([e.name for e in entries], [PN.DRAFT])


if __name__ == "__main__":
    unittest.main()
