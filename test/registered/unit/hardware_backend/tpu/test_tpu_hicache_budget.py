"""Unit tests for aggregate-conserving per-rank TPU HiCache RAM preflight."""

from __future__ import annotations

import threading
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist

from sglang.srt.mem_cache.pool_host import base as pool_host_base
from sglang.srt.mem_cache.pool_host.base import host_memory_preflight
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.speculative.base_spec_worker import HiCacheDraftMode, HiCacheDraftPlan
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu import hicache_budget
from sglang_tpu.platform import TpuOOTPlatform

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

GiB = 1024**3


class _InProcessGroup:
    """Thread-synchronized in-process stand-in for a CPU torch.distributed group."""

    def __init__(self, world_size: int):
        self.world_size = world_size
        self._barrier = threading.Barrier(world_size)
        self._lock = threading.Lock()
        self._tensors: list[torch.Tensor] = []
        self._result: torch.Tensor | None = None

    def all_reduce(self, tensor: torch.Tensor, op) -> None:
        assert tensor.device.type == "cpu", f"Expected CPU tensor, got {tensor.device}"
        with self._lock:
            self._tensors.append(tensor.clone())
        idx = self._barrier.wait()
        if idx == 0:
            stacked = torch.stack(self._tensors, dim=0)
            if op == dist.ReduceOp.MIN:
                self._result = stacked.min(dim=0).values
            elif op == dist.ReduceOp.SUM:
                self._result = stacked.sum(dim=0)
            elif op == dist.ReduceOp.MAX:
                self._result = stacked.max(dim=0).values
            else:
                raise AssertionError(f"Unsupported ReduceOp: {op}")
            self._tensors.clear()
        self._barrier.wait()
        tensor.copy_(self._result)
        self._barrier.wait()


def _run_group(world_size: int, fn):
    """Run ``fn(rank, group)`` concurrently across ``world_size`` threads."""
    group = _InProcessGroup(world_size)
    results = [None] * world_size
    errors: list[BaseException] = []

    def _worker(rank: int) -> None:
        try:
            results[rank] = fn(rank, group)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def _fake_all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
        assert not async_op
        group.all_reduce(tensor, op)

    with (
        patch.object(dist, "is_available", return_value=True),
        patch.object(dist, "is_initialized", return_value=True),
        patch.object(dist, "get_world_size", side_effect=lambda g=None: g.world_size),
        patch.object(dist, "all_reduce", side_effect=_fake_all_reduce),
    ):
        threads = [
            threading.Thread(target=_worker, args=(r,), daemon=True)
            for r in range(world_size)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive(), "Collective deadlocked in test_tpu_hicache_budget"

    if errors:
        raise errors[0]
    return results


class _FakeLayerPool:
    """Minimal device sub-pool whose page_major_tensors match exact bytes/tok."""

    def __init__(
        self, *, layer_num: int, bpt_per_layer: int, size: int, page_size: int
    ):
        self.layer_num = layer_num
        self.size = size
        self.page_size = page_size
        self.host_capacity_bytes = size * layer_num * bpt_per_layer
        # 2 pages of uint8 with exact per-page byte count so
        # page_major_tensors -> sum(prod(shape[1:]) * 1) // page_size == bpt.
        self._tensors = [
            torch.empty((2, page_size * bpt_per_layer), dtype=torch.uint8)
            for _ in range(layer_num)
        ]

    def get_kv_size_bytes(self):
        return (
            self.size * self.layer_num * (self._tensors[0].shape[1] // self.page_size),
            0,
        )


class _FakeSWAKVPool(SWAKVPool):
    """Lightweight SWAKVPool subclass with real byte geometry and no TPU init."""

    def __init__(
        self,
        *,
        full_layers: int,
        swa_layers: int,
        bpt_per_layer: int = 2048,
        full_size: int = 1024,
        swa_size: int = 1024,
        page_size: int = 256,
    ):
        self.full_kv_pool = _FakeLayerPool(
            layer_num=full_layers,
            bpt_per_layer=bpt_per_layer,
            size=full_size,
            page_size=page_size,
        )
        self.swa_kv_pool = _FakeLayerPool(
            layer_num=swa_layers,
            bpt_per_layer=bpt_per_layer,
            size=swa_size,
            page_size=page_size,
        )


def _fake_page_major_tensors(pool):
    return getattr(pool, "_tensors", [])


@pytest.mark.parametrize(
    "name,weights,per_rank_plains,per_rank_pools",
    [
        (
            "muse_p0_92_014",
            # PP0, PP1..6, PP7 exact bytes (~89.9, 92.0 x6, 111.3 GB)
            [89_860_000_000] + [92_000_000_000] * 6 + [111_340_000_000],
            # Slightly staggered startup headroom across ranks (767..782 GiB - 10) // 8
            [
                (773 * GiB - 10 * GiB) // 8,
                (767 * GiB - 10 * GiB) // 8,
                (767 * GiB - 10 * GiB) // 8,
                (782 * GiB - 10 * GiB) // 8,
                (779 * GiB - 10 * GiB) // 8,
                (767 * GiB - 10 * GiB) // 8,
                (780 * GiB - 10 * GiB) // 8,
                (773 * GiB - 10 * GiB) // 8,
            ],
            [0] * 8,
        ),
        (
            "muse_decode_108_028",
            [87_800_000_000] + [89_800_000_000] * 6 + [108_000_000_000],
            [(790 * GiB - 10 * GiB) // 8] * 8,
            [4 * GiB] * 8,
        ),
        (
            "extreme_skew_odd_budget",
            [1, 1, 1, 1, 1, 1, 1, 10],
            [1_000_000_003] * 8,
            [500_000_007] * 8,
        ),
        (
            "subhost_dp2_tp4",
            [10, 12, 12, 20],
            [95 * GiB] * 4,
            [0] * 4,
        ),
    ],
)
def test_redistribute_conserves_aggregate_and_lifts_heavy_rank(
    name, weights, per_rank_plains, per_rank_pools
):
    del name
    n = len(weights)
    with (
        get_parallel().override(nnodes=1, launch_world_size=max(8, n)),
        patch.object(hicache_budget, "ranks_per_host", return_value=max(8, n)),
    ):
        out = _run_group(
            n,
            lambda r, g: hicache_budget.redistribute_host_memory_budget(
                per_rank_plains[r], per_rank_pools[r], weights[r], group=g
            ),
        )

    plains = [p for p, _ in out]
    pools = [h for _, h in out]
    min_plain = min(per_rank_plains)
    min_pool = min(per_rank_pools)

    # Strict aggregate conservation against the tightest rank's sampled headroom.
    assert sum(plains) <= min_plain * n
    assert sum(pools) <= min_pool * n
    # At most n - 1 bytes lost to floor division.
    assert sum(plains) >= min_plain * n - (n - 1)
    # Heavy rank receives strictly more than the equal share.
    assert plains[-1] > min_plain
    # Lighter ranks give up budget to fund the heavy rank.
    assert plains[0] < min_plain


def test_redistribute_homogeneous_is_bit_exact_unchanged():
    plain = 95 * GiB + 12345
    pool = 2 * GiB + 67
    with (
        get_parallel().override(nnodes=1, launch_world_size=8),
        patch.object(hicache_budget, "ranks_per_host", return_value=8),
    ):
        out = _run_group(
            8,
            lambda _r, g: hicache_budget.redistribute_host_memory_budget(
                plain, pool, 80_000_000_000, group=g
            ),
        )
    assert out == [(plain, pool)] * 8


@pytest.mark.parametrize(
    "overshoot_bytes,expect_all_admitted",
    [
        (0, True),
        (1, False),
        (8 * GiB, False),
    ],
)
def test_redistribute_exact_boundary_admission_and_oom_rejection(
    overshoot_bytes, expect_all_admitted
):
    weights = [90 * GiB] + [92 * GiB] * 6 + [110 * GiB]
    total_w = sum(weights)
    # Choose group budget = total_w - overshoot_bytes (divisible by 8 via +0..-7).
    group_budget = total_w - overshoot_bytes
    per_rank_plain = group_budget // 8
    # Adjust weights[0] by any remainder so total_w - overshoot_bytes == per_rank_plain * 8
    rem = group_budget - per_rank_plain * 8
    weights[0] -= rem

    with (
        get_parallel().override(nnodes=1, launch_world_size=8),
        patch.object(hicache_budget, "ranks_per_host", return_value=8),
    ):
        out = _run_group(
            8,
            lambda r, g: hicache_budget.redistribute_host_memory_budget(
                per_rank_plain, 0, weights[r], group=g
            ),
        )

    admitted = [plain >= w for (plain, _), w in zip(out, weights)]
    if expect_all_admitted:
        assert all(admitted)
    else:
        assert not any(admitted)


@pytest.mark.parametrize(
    "nnodes,local_ranks,weights",
    [
        (2, 8, [90] * 7 + [120]),  # multi-node: never borrow across hosts
        (1, 4, [90] * 7 + [120]),  # group wider than local host ranks
        (1, 8, [0] + [90] * 6 + [120]),  # zero weight on one rank -> safe fallback
    ],
)
def test_redistribute_guardrails_fall_back_unchanged(nnodes, local_ranks, weights):
    per_rank = 95 * GiB
    with (
        get_parallel().override(nnodes=nnodes, launch_world_size=local_ranks * nnodes),
        patch.object(hicache_budget, "ranks_per_host", return_value=local_ranks),
    ):
        out = _run_group(
            len(weights),
            lambda r, g: hicache_budget.redistribute_host_memory_budget(
                per_rank, 1024, weights[r], group=g
            ),
        )
    assert out == [(per_rank, 1024)] * len(weights)


def test_redistribute_negative_headroom_stays_negative():
    with (
        get_parallel().override(nnodes=1, launch_world_size=8),
        patch.object(hicache_budget, "ranks_per_host", return_value=8),
    ):
        out = _run_group(
            8,
            lambda r, g: hicache_budget.redistribute_host_memory_budget(
                -5 * GiB if r == 0 else 10 * GiB,
                0,
                90 * GiB if r < 7 else 110 * GiB,
                group=g,
            ),
        )
    assert all(plain == -5 * GiB for plain, _ in out)


class TestMuseSparkExplicitPreflightEndToEnd(CustomTestCase):
    """End-to-end Muse Spark PP8 prefill & opaque TP8 decode preflight tests."""

    def test_p0_pp8_92_014_admits_pp7_and_rejects_oom_102_014(self):
        # Muse Spark balanced partition: 7,8,8,8,8,8,8,7 (2 Full + 5/6 SWA, PP7 +5 BF16 draft SWA).
        swa_layers_per_stage = [5, 6, 6, 6, 6, 6, 6, 5]
        page_size = 256
        # Live v12.14 P0 startup headroom: min rank saw 767.2 GiB -> 757.2 GiB after 10 GiB reserve.
        cgroup_avail_bytes = int(767.2 * GiB)
        platform = TpuOOTPlatform()

        def _run_case(hicache_size: int, swa_fraction: float):
            def _worker(rank: int, group):
                kv_pool = _FakeSWAKVPool(
                    full_layers=2,
                    swa_layers=swa_layers_per_stage[rank],
                    bpt_per_layer=2048,
                    page_size=page_size,
                )
                draft_pool = (
                    _FakeLayerPool(
                        layer_num=5, bpt_per_layer=4096, size=1024, page_size=page_size
                    )
                    if rank == 7
                    else None
                )
                if draft_pool is not None:
                    draft_pool.follows_target_swa_ids = True
                draft_plan = (
                    HiCacheDraftPlan(
                        mode=HiCacheDraftMode.SIDECAR, device_pools=(draft_pool,)
                    )
                    if draft_pool is not None
                    else HiCacheDraftPlan()
                )
                tp_worker = SimpleNamespace(
                    model_runner=SimpleNamespace(
                        token_to_kv_pool=kv_pool,
                        mtp_draft_device_pools=(),
                    )
                )
                with (
                    hicache_budget.pp_hicache_budget_weight_context(
                        enable_hierarchical_cache=True,
                        tp_worker=tp_worker,
                        page_size=page_size,
                        hicache_draft_plan=draft_plan,
                    ),
                    platform.get_hicache_explicit_size_context(),
                ):
                    # Exact pool sizes TpuDMAHostKVPool requests for full, swa, draft_swa.
                    full_gb = hicache_size * (1.0 - swa_fraction)
                    swa_gb = hicache_size * swa_fraction
                    full_tok = (int(full_gb * 1e9 // 4096) // page_size + 1) * page_size
                    swa_tok = (int(swa_gb * 1e9 // 12288) // page_size + 1) * page_size
                    draft_tok = (swa_tok // page_size + 1) * page_size

                    reqs = [
                        full_tok * 4096,
                        swa_tok * (swa_layers_per_stage[rank] * 2048),
                    ]
                    if rank == 7:
                        reqs.append(draft_tok * 20480)
                    for req in reqs:
                        alloc, avail = host_memory_preflight([req])
                        if alloc > avail:
                            return False
                    return True

            group = _InProcessGroup(8)
            pp_wrapper = SimpleNamespace(cpu_group=group, world_size=8)
            results = [None] * 8
            errors: list[BaseException] = []

            def _run_rank(rank: int) -> None:
                try:
                    results[rank] = _worker(rank, group)
                except Exception as exc:  # noqa: BLE001
                    errors.append(exc)

            def _fake_all_reduce(
                tensor, op=dist.ReduceOp.SUM, group=None, async_op=False
            ):
                assert not async_op
                group.all_reduce(tensor, op)

            with (
                get_context().override_server_args(
                    hicache_io_backend="raiden",
                    hicache_size=hicache_size,
                    hicache_ratio=4.6,
                    hicache_swa_fraction=swa_fraction,
                    hicache_host_memory_fraction=None,
                ),
                get_parallel().override(
                    nnodes=1,
                    launch_world_size=8,
                    pp_size=8,
                    pp_group=pp_wrapper,
                    dcp_enabled=False,
                ),
                patch.object(dist, "is_available", return_value=True),
                patch.object(dist, "is_initialized", return_value=True),
                patch.object(
                    dist, "get_world_size", side_effect=lambda g=None: g.world_size
                ),
                patch.object(dist, "all_reduce", side_effect=_fake_all_reduce),
                patch.object(
                    hicache_budget,
                    "page_major_tensors",
                    side_effect=_fake_page_major_tensors,
                ),
                patch.object(
                    pool_host_base,
                    "available_host_memory_bytes",
                    return_value=cgroup_avail_bytes,
                ),
                patch.object(pool_host_base, "ranks_per_host", return_value=8),
                patch.object(hicache_budget, "ranks_per_host", return_value=8),
            ):
                threads = [
                    threading.Thread(target=_run_rank, args=(r,), daemon=True)
                    for r in range(8)
                ]
                for t in threads:
                    t.start()
                for t in threads:
                    t.join(timeout=10.0)
                    assert not t.is_alive(), "Collective deadlocked in P0 test"
            if errors:
                raise errors[0]
            return results

        # 92 / 0.14 (total 701.5 GiB <= 757.2 GiB, PP7 = 103.7 GiB > 94.65 GiB equal share):
        # MUST pass on all 8 ranks including PP7!
        self.assertEqual(_run_case(92, 0.14), [True] * 8)

        # 102 / 0.14 (total 777.7 GiB > 757.2 GiB): MUST reject on all 8 ranks!
        self.assertEqual(_run_case(102, 0.14), [False] * 8)

    def test_decode_opaque_108_028_admits_r7_and_rejects_oom_130_028(self):
        swa_bpt_per_rank = [10240] + [12288] * 6 + [10240 + 20480]
        page_size = 256
        # Live v12.14 Decode startup headroom: 790.1 GiB -> 780.1 GiB after 10 GiB reserve.
        cgroup_avail_bytes = int(790.1 * GiB)
        platform = TpuOOTPlatform()

        def _run_case(hicache_size: int, swa_fraction: float):
            def _worker(rank: int, group):
                full_tok = int(hicache_size * (1.0 - swa_fraction) * 1e9 // 4096)
                swa_tok = int(hicache_size * swa_fraction * 1e9 // 30720)
                full_pages = max(1, (full_tok + page_size - 1) // page_size)
                swa_pages = max(1, (swa_tok + page_size - 1) // page_size)
                full_bytes = full_pages * page_size * 4096
                swa_bytes = swa_pages * page_size * (10240 if rank in (0, 7) else 12288)
                draft_bytes = swa_pages * page_size * 20480 if rank == 7 else 0
                local_planned = full_bytes + swa_bytes + draft_bytes
                assert local_planned == (
                    full_pages * page_size * 4096
                    + swa_pages * page_size * swa_bpt_per_rank[rank]
                )
                with (
                    platform.get_hicache_explicit_size_context(),
                    hicache_budget.redistributed_explicit_budget_scope(
                        local_weight=local_planned, group=group
                    ),
                ):
                    reqs = [full_bytes, swa_bytes] + (
                        [draft_bytes] if rank == 7 else []
                    )
                    for req in reqs:
                        alloc, avail = host_memory_preflight([req])
                        if alloc > avail:
                            return False
                    return True

            with (
                get_context().override_server_args(
                    hicache_io_backend="raiden",
                    hicache_size=hicache_size,
                    hicache_swa_fraction=swa_fraction,
                    hicache_host_memory_fraction=None,
                ),
                get_parallel().override(nnodes=1, launch_world_size=8),
                patch.object(
                    pool_host_base,
                    "available_host_memory_bytes",
                    return_value=cgroup_avail_bytes,
                ),
                patch.object(pool_host_base, "ranks_per_host", return_value=8),
                patch.object(hicache_budget, "ranks_per_host", return_value=8),
            ):
                return _run_group(8, _worker)

        # 108 / 0.28 (total 684.5 GiB <= 780.1 GiB, R7 = 100.6 GiB > 97.51 GiB equal share):
        self.assertEqual(_run_case(108, 0.28), [True] * 8)

        # 130 / 0.28 (total 824.0 GiB > 780.1 GiB): MUST reject!
        self.assertEqual(_run_case(130, 0.28), [False] * 8)

    def test_redistributed_scope_noop_outside_explicit_context(self):
        # Standalone callers outside explicit_hicache_budget_context() keep
        # upstream preflight untouched and execute zero collectives.
        with hicache_budget.redistributed_explicit_budget_scope(
            local_weight=100 * GiB, group=None
        ):
            self.assertIsNone(pool_host_base._host_memory_budget.get())

    def test_nested_redistributed_scope_is_single_use(self):
        # Second redistributed_explicit_budget_scope inside the same explicit
        # context must not re-spend the uncharged baseline snapshot.
        platform = TpuOOTPlatform()
        with (
            get_context().override_server_args(hicache_io_backend="raiden"),
            get_parallel().override(nnodes=1, launch_world_size=8),
            patch.object(
                pool_host_base,
                "available_host_memory_bytes",
                return_value=int(790 * GiB),
            ),
            patch.object(pool_host_base, "ranks_per_host", return_value=8),
            patch.object(hicache_budget, "ranks_per_host", return_value=8),
        ):

            def _worker(rank: int, group):
                w = (80 if rank < 7 else 120) * GiB
                with (
                    platform.get_hicache_explicit_size_context(),
                    hicache_budget.redistributed_explicit_budget_scope(
                        local_weight=w, group=group
                    ),
                ):
                    alloc, avail_first = host_memory_preflight([10 * GiB])
                    assert alloc == 10 * GiB
                    # A second nested call must be a no-op (zero collectives
                    # and must preserve the already-charged inner budget).
                    with hicache_budget.redistributed_explicit_budget_scope(
                        local_weight=w, group=group
                    ):
                        _, avail_second = host_memory_preflight([0], book=False)
                    return avail_first, avail_second

            out = _run_group(8, _worker)
        for avail_first, avail_second in out:
            self.assertEqual(avail_second, avail_first - 10 * GiB)


@pytest.mark.parametrize(
    "weights",
    [
        [50 * GiB] * 8,  # homogeneous weights with skewed snapshots
        [0] + [80 * GiB] * 6 + [120 * GiB],  # zero weight on one rank
        [(1 << 61)] * 7 + [(1 << 61) + 1],  # int64 SUM overflow guard
        [-1] + [80 * GiB] * 7,  # negative weight
    ],
)
def test_skewed_snapshots_strictly_conserve_group_minimum(weights):
    plains = [
        100 * GiB,
        90 * GiB,
        95 * GiB,
        92 * GiB,
        98 * GiB,
        91 * GiB,
        99 * GiB,
        94 * GiB,
    ]
    pools = [10 * GiB, 8 * GiB, 9 * GiB, 8 * GiB, 11 * GiB, 8 * GiB, 12 * GiB, 9 * GiB]
    with (
        get_parallel().override(nnodes=1, launch_world_size=8),
        patch.object(hicache_budget, "ranks_per_host", return_value=8),
    ):
        out = _run_group(
            8,
            lambda r, g: hicache_budget.redistribute_host_memory_budget(
                plains[r], pools[r], weights[r], group=g
            ),
        )
    assert sum(p for p, _ in out) <= min(plains) * 8
    assert sum(q for _, q in out) <= min(pools) * 8
    assert out == [(min(plains), min(pools))] * 8


def test_mixed_pp_layout_no_collective_mismatch_and_falls_back_uniformly():
    # Stages 0..6 are split SWAKVPool while stage 7 is a dense _FakeLayerPool:
    # single unconditional collective prevents shape mismatch / hang and
    # produces 0 on every rank so redistribution falls back uniformly.
    page_size = 256

    def _worker(rank: int, group):
        if rank < 7:
            kv_pool = _FakeSWAKVPool(full_layers=2, swa_layers=6, page_size=page_size)
        else:
            kv_pool = _FakeLayerPool(
                layer_num=8, bpt_per_layer=2048, size=1024, page_size=page_size
            )
        return hicache_budget.estimate_pp_hicache_weight_bytes(
            token_to_kv_pool=kv_pool,
            page_size=page_size,
            hicache_draft_plan=HiCacheDraftPlan(),
            mtp_draft_device_pools=(),
            pp_group=group,
        )

    with (
        get_context().override_server_args(
            hicache_size=92, hicache_ratio=4.6, hicache_swa_fraction=0.14
        ),
        patch.object(
            hicache_budget,
            "page_major_tensors",
            side_effect=_fake_page_major_tensors,
        ),
    ):
        out = _run_group(8, _worker)
    assert out == [0] * 8


def test_uninspectable_draft_sidecar_triggers_coordinated_fallback():
    # If rank 7's present BF16 draft sidecar fails tensor inspection, every
    # rank must receive weight=0 (coordinated fallback) rather than silently
    # under-weighting rank 7 with target-only bytes.
    page_size = 256

    class _BrokenDraftPool(_FakeLayerPool):
        pass

    def _inspect(pool):
        if getattr(pool, "broken", False):
            raise RuntimeError("uninspectable draft tensor layout")
        return _fake_page_major_tensors(pool)

    def _worker(rank: int, group):
        kv_pool = _FakeSWAKVPool(full_layers=2, swa_layers=6, page_size=page_size)
        if rank == 7:
            draft = _BrokenDraftPool(
                layer_num=5, bpt_per_layer=4096, size=1024, page_size=page_size
            )
            draft.broken = True
            draft.follows_target_swa_ids = True
            plan = HiCacheDraftPlan(
                mode=HiCacheDraftMode.SIDECAR, device_pools=(draft,)
            )
        else:
            plan = HiCacheDraftPlan()
        return hicache_budget.estimate_pp_hicache_weight_bytes(
            token_to_kv_pool=kv_pool,
            page_size=page_size,
            hicache_draft_plan=plan,
            mtp_draft_device_pools=(),
            pp_group=group,
        )

    with (
        get_context().override_server_args(
            hicache_size=92, hicache_ratio=4.6, hicache_swa_fraction=0.14
        ),
        patch.object(hicache_budget, "page_major_tensors", side_effect=_inspect),
    ):
        out = _run_group(8, _worker)
    assert out == [0] * 8


def test_split_swa_ratio_mode_absent_subpool_no_crash_and_exact_weights():
    # Two-rank ratio-mode split SWA where rank 0 has swa_kv_pool=None and
    # rank 1 has both full and SWA pools: must not crash after the collective
    # and must return exact page-rounded host bytes on both ranks.
    page_size = 16

    def _worker(rank: int, group):
        kv_pool = _FakeSWAKVPool(
            full_layers=2,
            swa_layers=3,
            bpt_per_layer=2048,
            full_size=32,
            swa_size=64,
            page_size=page_size,
        )
        if rank == 0:
            kv_pool.swa_kv_pool = None
        return hicache_budget.estimate_pp_hicache_weight_bytes(
            token_to_kv_pool=kv_pool,
            page_size=page_size,
            hicache_draft_plan=HiCacheDraftPlan(),
            mtp_draft_device_pools=(),
            pp_group=group,
        )

    with (
        get_context().override_server_args(
            hicache_size=0, hicache_ratio=2.0, hicache_swa_fraction=0.2
        ),
        patch.object(
            hicache_budget,
            "page_major_tensors",
            side_effect=_fake_page_major_tensors,
        ),
    ):
        out = _run_group(2, _worker)

    # full: round(32 * 2) = 64 -> (64 // 16 + 1) * 16 = 80 tokens * 4096 B/tok
    # swa (rank 1 only): round(64 * 2) = 128 -> (128 // 16 + 1) * 16 = 144 tokens * 6144 B/tok
    expected_full = 80 * 4096
    expected_swa = 144 * 6144
    assert out == [expected_full, expected_full + expected_swa]


def test_single_rank_index_error_during_inspection_falls_back_without_hang():
    # Even an unexpected IndexError during single-rank inspection must be
    # contained before the unconditional collective so peers never hang.
    page_size = 16

    def _inspect(pool):
        if getattr(pool, "trigger_index_error", False):
            raise IndexError("empty tensor tuple")
        return _fake_page_major_tensors(pool)

    def _worker(rank: int, group):
        kv_pool = _FakeSWAKVPool(full_layers=2, swa_layers=3, page_size=page_size)
        if rank == 1:
            kv_pool.swa_kv_pool.trigger_index_error = True
        return hicache_budget.estimate_pp_hicache_weight_bytes(
            token_to_kv_pool=kv_pool,
            page_size=page_size,
            hicache_draft_plan=HiCacheDraftPlan(),
            mtp_draft_device_pools=(),
            pp_group=group,
        )

    with (
        get_context().override_server_args(
            hicache_size=0, hicache_ratio=2.0, hicache_swa_fraction=0.2
        ),
        patch.object(hicache_budget, "page_major_tensors", side_effect=_inspect),
    ):
        out = _run_group(2, _worker)
    assert out == [0, 0]


def test_non_split_ratio_mode_unequal_device_capacities_exact_weights():
    # Non-split dense/unified stages in ratio mode with unequal device token
    # capacities (16 vs 32 tokens, ratio=2, page_size=16 -> 48 vs 80 host
    # tokens) must receive proportional rounded byte weights, not equal bpt.
    page_size = 16
    bpt_per_layer = 2048
    layer_num = 4
    bpt = layer_num * bpt_per_layer

    def _worker(rank: int, group):
        kv_pool = _FakeLayerPool(
            layer_num=layer_num,
            bpt_per_layer=bpt_per_layer,
            size=16 if rank == 0 else 32,
            page_size=page_size,
        )
        return hicache_budget.estimate_pp_hicache_weight_bytes(
            token_to_kv_pool=kv_pool,
            page_size=page_size,
            hicache_draft_plan=HiCacheDraftPlan(),
            mtp_draft_device_pools=(),
            pp_group=group,
        )

    with (
        get_context().override_server_args(hicache_size=0, hicache_ratio=2.0),
        patch.object(
            hicache_budget,
            "page_major_tensors",
            side_effect=_fake_page_major_tensors,
        ),
    ):
        out = _run_group(2, _worker)
    assert out == [48 * bpt, 80 * bpt]


def test_single_rank_pool_acquisition_error_in_context_does_not_hang():
    # An exception raised while acquiring model_runner / pools from tp_worker
    # on one PP stage must be contained inside estimate_pp_hicache_weight_bytes
    # so all ranks still enter the collective and register weight=0 cleanly.
    page_size = 16

    class _ExplodingWorker:
        @property
        def model_runner(self):
            raise RuntimeError("broken model_runner getter")

    def _worker(rank: int, group):
        if rank == 1:
            tp_worker = _ExplodingWorker()
        else:
            tp_worker = SimpleNamespace(
                model_runner=SimpleNamespace(
                    token_to_kv_pool=_FakeSWAKVPool(
                        full_layers=2, swa_layers=3, page_size=page_size
                    ),
                    mtp_draft_device_pools=(),
                )
            )
        with hicache_budget.pp_hicache_budget_weight_context(
            enable_hierarchical_cache=True,
            tp_worker=tp_worker,
            page_size=page_size,
            hicache_draft_plan=HiCacheDraftPlan(),
        ):
            hint = hicache_budget._explicit_budget_weight_hint.get()
            return None if hint is None else hint.local_weight

    group = _InProcessGroup(2)
    pp_wrapper = SimpleNamespace(cpu_group=group, world_size=2)
    results = [None, None]
    errors: list[BaseException] = []

    def _run_rank(rank: int) -> None:
        try:
            results[rank] = _worker(rank, group)
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    def _fake_all_reduce(tensor, op=dist.ReduceOp.SUM, group=None, async_op=False):
        assert not async_op
        group.all_reduce(tensor, op)

    with (
        get_context().override_server_args(
            hicache_io_backend="raiden",
            hicache_size=0,
            hicache_ratio=2.0,
            hicache_host_memory_fraction=None,
        ),
        get_parallel().override(
            nnodes=1,
            launch_world_size=2,
            pp_size=2,
            pp_group=pp_wrapper,
            dcp_enabled=False,
        ),
        patch.object(dist, "is_available", return_value=True),
        patch.object(dist, "is_initialized", return_value=True),
        patch.object(dist, "get_world_size", side_effect=lambda g=None: g.world_size),
        patch.object(dist, "all_reduce", side_effect=_fake_all_reduce),
        patch.object(
            hicache_budget,
            "page_major_tensors",
            side_effect=_fake_page_major_tensors,
        ),
        patch.object(hicache_budget, "ranks_per_host", return_value=2),
    ):
        threads = [
            threading.Thread(target=_run_rank, args=(r,), daemon=True) for r in range(2)
        ]
        for t in threads:
            t.start()
        for t in threads:
            t.join(timeout=10.0)
            assert not t.is_alive(), "Collective deadlocked on pool acquisition error"
    if errors:
        raise errors[0]
    assert results == [0, 0]


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
