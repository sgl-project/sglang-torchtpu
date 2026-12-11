"""The KV offload to decode DRAM refuses what it does not support.

Every unsupported setting must stop the engine at start with a message that
names the switch and the setting, on either role, before the transfer manager
is built; a pair whose two engines disagree must fail its requests with the
reason. A setting that silently runs without the offload fails here.
"""

import contextlib
import functools
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

from parameterized import parameterized

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.disaggregation.decode_dram_offload import startup_validation
from sglang_tpu.disaggregation.raiden import dram_offload_channel as raiden_offload
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.testing.decode_dram_offload import (
    SWITCH,
    FakeHostPool,
    draft_plan,
    draft_swa_kv_pool,
    full_attention_draft_kv_pool,
    supported_engine,
    tpu_draft_worker,
    validate_engine_as,
    windowed_draft_engine,
)

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# (attribute of a supported engine, the value that breaks it, text the refusal
# must contain)
_UNSUPPORTED = (
    ("scheduler.server_args.disable_radix_cache", True, "--disable-radix-cache"),
    ("disagg.optimistic_prefill_attempts", 1, "optimistic prefill is not supported"),
    ("device.sleep_on_idle", True, "--sleep-on-idle is not supported"),
    ("scheduler.tree_cache.tree_core", object(), "Python unified radix tree"),
    ("memory.hicache_io_backend", "kernel", "--hicache-io-backend must be tpu-sync"),
    ("memory.hicache_storage_backend", "file", "--hicache-storage-backend"),
    ("memory.enable_unified_memory", True, "--enable-unified-memory"),
    ("parallel.attn_cp_size", 2, "context parallelism"),
    ("mambaish", object(), "GDN/Mamba"),
    ("scheduler.spec_algorithm.is_none", lambda: False, "speculative decoding"),
    (
        "scheduler.model_config.is_hybrid_swa_compress",
        True,
        "compressed window state",
    ),
    ("missing_api", ["register_read(source=)"], "(missing register_read(source=))"),
    (
        "disagg.disaggregation_transfer_backend",
        "mooncake",
        "must be tpu-sync",
    ),
    (
        "scheduler.server_args.enable_hierarchical_cache",
        False,
        "--enable-hierarchical-cache",
    ),
    (
        "scheduler.server_args.pp_size",
        2,
        "pipeline parallelism is not supported (--pp-size 2)",
    ),
    ("scheduler.server_args.dp_size", 2, "data parallelism"),
    ("scheduler.server_args.attn_dp_size", 2, "data parallelism"),
)


def _broken(path, value):
    engine = supported_engine()
    *parents, name = path.split(".")
    setattr(functools.reduce(getattr, parents, engine), name, value)
    return engine


class TestRegisteredHostTransport(CustomTestCase):
    def setUp(self):
        self.enterContext(patch.dict(startup_validation._host_transports))
        self.transport = startup_validation.HostTransport("test-dma", 1, ("SHARED_KV",))
        startup_validation.register_host_transport("test-transport", self.transport)
        self.engine = supported_engine()
        self.engine.disagg.disaggregation_transfer_backend = "test-transport"
        self.engine.memory.hicache_io_backend = "test-dma"
        self.engine.missing_api = ["Raiden-only host read API"]
        self.engine.scheduler.spec_algorithm = SimpleNamespace(
            name="SHARED_KV",
            is_none=lambda: False,
            supports_pd_decode_swa_hicache=lambda: True,
        )
        from sglang.srt.speculative.base_spec_worker import HiCacheDraftPlan

        self.engine.scheduler.draft_worker = SimpleNamespace(
            hicache_draft_plan=HiCacheDraftPlan()
        )

    @parameterized.expand(["prefill", "decode"])
    def test_registered_shared_target_algorithm(self, role):
        validate_engine_as(self.engine, role=role)

    @parameterized.expand(["prefill", "decode"])
    def test_threshold_is_optional_and_scoped_to_the_selected_transport(self, role):
        self.engine.disagg.disaggregation_decode_host_receive_threshold = 0.25
        with self.assertRaisesRegex(
            startup_validation.UnsupportedDramOffloadConfig, "host-receive-threshold 1"
        ):
            validate_engine_as(self.engine, role=role)

        startup_validation.register_host_transport(
            "unrestricted", startup_validation.HostTransport("test-dma")
        )
        for backend, io_backend in (
            ("unrestricted", "test-dma"),
            ("tpu-sync", "tpu-sync"),
            ("tpu-sync", "raiden"),
            ("raiden", "raiden"),
        ):
            with self.subTest(backend=backend):
                engine = supported_engine()
                engine.disagg.disaggregation_transfer_backend = backend
                engine.memory.hicache_io_backend = io_backend
                engine.disagg.disaggregation_decode_host_receive_threshold = 0.25
                validate_engine_as(engine, role=role)

    def test_registration_is_idempotent_and_conflicts_are_rejected(self):
        startup_validation.register_host_transport("test-transport", self.transport)
        with self.assertRaisesRegex(ValueError, "conflicting"):
            startup_validation.register_host_transport(
                "test-transport", startup_validation.HostTransport("other")
            )

    @parameterized.expand(
        [
            (
                "memory.hicache_io_backend",
                "other",
                "--hicache-io-backend must be test-dma",
            ),
            (
                "disagg.disaggregation_decode_host_receive_threshold",
                0.5,
                "host-receive-threshold 1",
            ),
            ("scheduler.spec_algorithm.name", "OTHER", "speculative decoding"),
            (
                "scheduler.spec_algorithm.supports_pd_decode_swa_hicache",
                lambda: False,
                "speculative decoding",
            ),
            ("scheduler.draft_worker", None, "draft sidecars"),
        ]
    )
    def test_unsupported_combination(self, path, value, reason):
        *parents, name = path.split(".")
        setattr(functools.reduce(getattr, parents, self.engine), name, value)
        with self.assertRaisesRegex(
            startup_validation.UnsupportedDramOffloadConfig, reason
        ):
            validate_engine_as(self.engine, role="decode")

    @parameterized.expand(["sidecar", "packed", "fused"])
    def test_refuses_a_separate_draft_cache(self, mode):
        from sglang.srt.speculative.base_spec_worker import (
            HiCacheDraftMode,
            HiCacheDraftPlan,
        )

        self.engine.scheduler.draft_worker.hicache_draft_plan = HiCacheDraftPlan(
            mode=HiCacheDraftMode(mode)
        )
        with self.assertRaisesRegex(
            startup_validation.UnsupportedDramOffloadConfig, "draft sidecars"
        ):
            validate_engine_as(self.engine, role="decode")


class TestEngineRefusals(CustomTestCase):
    def test_supported_engine_starts_on_both_roles_and_both_write_policies(self):
        for role in ("prefill", "decode"):
            for policy in ("write_back", "write_through"):
                with self.subTest(role=role, policy=policy):
                    engine = supported_engine()
                    engine.memory.hicache_write_policy = policy
                    validate_engine_as(engine, role=role)

    def test_each_unsupported_setting_stops_the_engine_and_names_itself(self):
        for path, value, expected in _UNSUPPORTED:
            for role in ("prefill", "decode"):
                with self.subTest(setting=path, role=role):
                    with self.assertRaises(
                        startup_validation.UnsupportedDramOffloadConfig
                    ) as raised:
                        validate_engine_as(_broken(path, value), role=role)
                    message = str(raised.exception)
                    self.assertIn(expected, message)
                    self.assertIn(SWITCH.name, message)
                    self.assertIn(f"{role} engine", message)

    def test_decode_needs_its_radix_cache_and_the_prefill_does_not(self):
        engine = supported_engine()
        engine.disagg.disaggregation_decode_enable_radix_cache = False
        validate_engine_as(engine, role="prefill")
        with self.assertRaisesRegex(
            startup_validation.UnsupportedDramOffloadConfig,
            "--disaggregation-decode-enable-radix-cache",
        ):
            validate_engine_as(engine, role="decode")

    def test_pipeline_transfer_env_is_refused_on_the_decode(self):
        engine = supported_engine()
        with patch.dict("os.environ", {"SGLANG_RAIDEN_PIPELINE_TRANSFER": "1"}):
            validate_engine_as(engine, role="prefill")
            with self.assertRaisesRegex(
                startup_validation.UnsupportedDramOffloadConfig,
                "SGLANG_RAIDEN_PIPELINE_TRANSFER",
            ):
                validate_engine_as(engine, role="decode")


class TestPatchActivation(CustomTestCase):
    def test_plugin_switch_controls_backend_patch_installation(self):
        from sglang_tpu import patches

        for enabled in (False, True):
            with (
                self.subTest(enabled=enabled),
                SWITCH.override(enabled),
                patch(
                    "sglang_tpu.disaggregation.decode_dram_offload.dram_offload_hooks.install"
                ) as install,
            ):
                patches._patch_prefill_kv_offload_to_decode_dram()
                self.assertEqual(install.call_count, int(enabled))


class TestHybridModels(CustomTestCase):
    def _hybrid(self):
        engine = supported_engine()
        engine.scheduler.model_config.is_hybrid_swa = True
        return engine

    def test_hybrid_model_is_accepted_with_its_host_tier_of_windows(self):
        engine = self._hybrid()
        engine.scheduler.tree_cache.tree_core.has_swa_host_pool = True
        validate_engine_as(engine)
        # A window cannot be cut to whole pages of one token.
        engine.scheduler.server_args.page_size = 1
        with self.assertRaisesRegex(
            startup_validation.UnsupportedDramOffloadConfig, "--page-size > 1"
        ):
            validate_engine_as(engine)

    def test_hybrid_model_needs_the_host_tier_of_windows(self):
        engine = self._hybrid()
        with self.assertRaisesRegex(
            startup_validation.UnsupportedDramOffloadConfig,
            "host tier of SWA windows",
        ):
            validate_engine_as(engine)


class TestTpuSyncHostApi(CustomTestCase):
    def _installed(self, manager):
        module = ModuleType("tpu_sync.api.torch.kv_cache_manager")
        module.KVCacheManager = manager
        torch_pkg = ModuleType("tpu_sync.api.torch")
        torch_pkg.kv_cache_manager = module
        return patch.dict(
            sys.modules,
            {
                "tpu_sync": ModuleType("tpu_sync"),
                "tpu_sync.api": ModuleType("tpu_sync.api"),
                "tpu_sync.api.torch": torch_pkg,
                module.__name__: module,
            },
        )

    def test_probe_names_exactly_the_host_parameters_a_build_lacks(self):
        class Current:
            def register_read(self, req_id, uuid, blocks, source="device"): ...

            def start_read(
                self, req_id, uuid, address, remote, local, destination="device"
            ): ...

        class Older:
            def register_read(self, req_id, uuid, blocks): ...

            def start_read(self, req_id, uuid, address, remote, local): ...

        missing = [
            "register_read(source=)",
            "start_read(destination=)",
        ]
        for manager, expected in ((Current, []), (Older, missing)):
            with self.subTest(manager.__name__), self._installed(manager):
                self.assertEqual(
                    startup_validation._missing_tpu_sync_host_api(), expected
                )


# ---- Lower-priority cases: less common paths, wire round trips, wording ----


class TestEngineRefusalsExtra(CustomTestCase):
    def test_unknown_transport_keeps_the_io_and_native_api_refusals(self):
        engine = supported_engine()
        engine.disagg.disaggregation_transfer_backend = "unknown"
        engine.memory.hicache_io_backend = "kernel"
        engine.missing_api = ["register_read(source=)"]
        with self.assertRaises(startup_validation.UnsupportedDramOffloadConfig) as exc:
            validate_engine_as(engine)
        self.assertIn(
            "--disaggregation-transfer-backend must be tpu-sync; "
            "--hicache-io-backend must be tpu-sync; "
            "the installed tpu-sync has no host-to-host read API (missing register_read(source=))",
            str(exc.exception),
        )

    def test_every_problem_is_reported_at_once(self):
        engine = supported_engine()
        engine.memory.enable_unified_memory = True
        engine.scheduler.server_args.pp_size = 2
        with self.assertRaises(
            startup_validation.UnsupportedDramOffloadConfig
        ) as raised:
            validate_engine_as(engine)
        self.assertIn("--enable-unified-memory", str(raised.exception))
        self.assertIn("pipeline parallelism", str(raised.exception))


class TestPairRefusals(CustomTestCase):
    def test_switch_must_match_on_both_roles(self):
        for mine, theirs in ((True, False), (False, True)):
            with self.subTest(mine=mine, theirs=theirs), SWITCH.override(mine):
                reason = raiden_offload.peer_switch_mismatch(decode_enabled=theirs)
                self.assertIn("same value on both roles", reason)
                self.assertIn(
                    "on for " + ("this engine" if mine else "its decode"), reason
                )
        for value in (True, False):
            with SWITCH.override(value):
                self.assertIsNone(
                    raiden_offload.peer_switch_mismatch(decode_enabled=value)
                )

    def test_resharding_is_refused_only_with_the_switch_on(self):
        with SWITCH.override(True):
            self.assertIn(
                "resharding", raiden_offload.resharding_refusal(decode_enabled=False)
            )
        with SWITCH.override(False):
            self.assertIsNone(raiden_offload.resharding_refusal(decode_enabled=False))
            # A decode with the switch on would otherwise run without the
            # offload and never say so.
            self.assertIn(
                "same value on both roles",
                raiden_offload.resharding_refusal(decode_enabled=True),
            )


class TestWindowedDraft(CustomTestCase):
    """With raiden the offload moves one draft cache: the DRAFT_SWA sidecar of
    a windowed draft, which sits at the SWA host pool's pages. Both roles must
    accept exactly that and refuse every other draft cache with the reason: a
    branch moved without its draft KV would run the draft on stale bytes."""

    ROLES = ("prefill", "decode")

    def _refused(self, engine, reason):
        for role in self.ROLES:
            with self.subTest(role=role):
                with self.assertRaises(
                    startup_validation.UnsupportedDramOffloadConfig
                ) as raised:
                    validate_engine_as(engine, role=role)
                message = str(raised.exception)
                self.assertIn(reason, message)
                self.assertIn("speculative decoding", message)
                self.assertIn(SWITCH.name, message)

    @staticmethod
    def _with_plan(mode, *pools):
        engine = windowed_draft_engine()
        engine.scheduler.draft_worker = tpu_draft_worker(draft_plan(mode, *pools))
        return engine

    def test_tpu_windowed_draft_pool_is_judged_by_its_sub_pools(self):
        """Seen live: the TPU draft's pool is an SWAKVPool with every layer in
        its sliding-window sub-pool and follows_target_swa_ids False (that
        flag is set on ROCm only). A verdict by the flag refused the layout."""
        pool = draft_swa_kv_pool()
        self.assertFalse(pool.follows_target_swa_ids)
        self.assertEqual(
            [(s.name, len(s.layer_ids)) for s in pool.layer_router.sub_pools()],
            [("full", 0), ("swa", 2)],
        )
        self.assertIsNone(startup_validation._window_sidecar_pool_problem(pool))
        self.assertIsNone(
            startup_validation.draft_plan_problem(draft_plan("sidecar", pool))
        )
        # The other way in: a plain pool on the target's SWA ids.
        on_swa_ids = full_attention_draft_kv_pool()
        on_swa_ids.follows_target_swa_ids = True
        self.assertIsNone(
            startup_validation.draft_plan_problem(draft_plan("sidecar", on_swa_ids))
        )

    def test_pool_verdict_follows_the_sidecar_core_registers_for_the_pool(self):
        """The validation must pick DRAFT_SWA for exactly the pools core's
        build_hicache_draft_sidecars picks it for, or the two disagree."""
        from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler

        on_swa_ids = full_attention_draft_kv_pool()
        on_swa_ids.follows_target_swa_ids = True
        for name, pool, window_sidecar, problem in (
            ("all SWA", draft_swa_kv_pool(), True, None),
            ("on SWA ids", on_swa_ids, True, None),
            (
                "full + SWA",
                draft_swa_kv_pool(swa_layers=(1,), full_layers=(0,)),
                True,
                "also has full-attention layers",
            ),
            (
                "full only",
                full_attention_draft_kv_pool(),
                False,
                "full-attention DRAFT sidecar",
            ),
        ):
            with (
                self.subTest(pool=name),
                patch.object(hybrid_pool_assembler, "build_swa_draft_pools") as swa,
                patch.object(hybrid_pool_assembler, "build_full_draft_pools") as full,
                patch.object(hybrid_pool_assembler, "target_window_host_pool"),
            ):
                hybrid_pool_assembler.build_hicache_draft_sidecars(
                    draft_device_pools=(pool,), tree_cache=None
                )
                self.assertEqual(
                    (swa.called, full.called), (window_sidecar, not window_sidecar)
                )
                verdict = startup_validation._window_sidecar_pool_problem(pool)
                if problem is None:
                    self.assertIsNone(verdict)
                else:
                    self.assertIn(problem, verdict)
                # Never accepted where core registers the DRAFT sidecar.
                self.assertTrue(window_sidecar or verdict is not None)

    def test_refusal_names_the_worker_the_plan_and_what_was_tested(self):
        engine = self._with_plan("sidecar", full_attention_draft_kv_pool())
        self._refused(
            engine,
            "[draft worker TpuBlockSpecWorker; HiCache draft plan mode sidecar; "
            "device pools: MHATokenToKVPool(follows_target_swa_ids=False; "
            "layer_router sub-pools [full:2 layers]; swa_uses_full_indices=None)]",
        )
        hybrid = draft_swa_kv_pool(swa_layers=(1,), full_layers=(0,))
        self._refused(
            self._with_plan("sidecar", hybrid),
            "SWAKVPool(follows_target_swa_ids=False; layer_router sub-pools "
            "[full:1 layers, swa:1 layers]; swa_uses_full_indices=False)",
        )
        self._refused(self._with_plan("packed"), "plan mode packed; device pools: none")

    def test_windowed_draft_with_its_window_sidecar_starts_on_both_roles(self):
        for role in self.ROLES:
            with self.subTest(role=role):
                validate_engine_as(windowed_draft_engine(), role=role)

    def test_no_draft_is_judged_without_reading_any_sidecar(self):
        class Untouchable:
            def __iter__(self):
                raise AssertionError("sidecars were read without a draft")

        engine = supported_engine()
        engine.scheduler.tree_cache.sidecar_pool_specs = Untouchable()
        engine.scheduler.tree_cache.cache_controller = None
        for role in self.ROLES:
            validate_engine_as(engine, role=role)

    @parameterized.expand(["none", "fused", "packed"])
    def test_other_draft_plans_are_refused(self, mode):
        # "none" is also the plan of the draft KV ring.
        self._refused(self._with_plan(mode, draft_swa_kv_pool()), f"plan is {mode}")

    def test_speculation_without_a_draft_worker_is_refused(self):
        engine = windowed_draft_engine()
        engine.scheduler.draft_worker = None
        self._refused(engine, "plan is missing")

    def test_draft_kv_outside_the_window_sidecar_is_refused(self):
        for name, pools, reason in (
            # A plain pool is the DRAFT sidecar, indexed by the full pool.
            (
                "full only",
                (full_attention_draft_kv_pool(),),
                "full-attention DRAFT sidecar",
            ),
            # Core backs up the SWA sub-pool only: the full layers stay behind.
            (
                "full + SWA",
                (draft_swa_kv_pool(swa_layers=(1,), full_layers=(0,)),),
                "also has full-attention layers",
            ),
            ("no pool", (), "0 device pools"),
            ("two pools", (draft_swa_kv_pool(), draft_swa_kv_pool()), "2 device pools"),
            # A double without a layer router is not taken for a window pool.
            ("no router", (SimpleNamespace(),), "full-attention DRAFT sidecar"),
        ):
            with self.subTest(pools=name):
                self._refused(self._with_plan("sidecar", *pools), reason)

    def test_pd_draft_hidden_pool_is_refused(self):
        with tpu_envs.SGLANG_TPU_PD_DECODE_DRAFT_PREFILL.override(True):
            self._refused(
                windowed_draft_engine(), "SGLANG_TPU_PD_DECODE_DRAFT_PREFILL"
            )

    def test_registered_sidecars_must_be_the_window_sidecar_alone(self):
        from sglang.srt.mem_cache.hicache_storage import PoolName, SidecarPoolSpec

        draft = SidecarPoolSpec(PoolName.DRAFT, indices_from_pool=PoolName.KV)
        on_full = SidecarPoolSpec(PoolName.DRAFT_SWA, indices_from_pool=PoolName.KV)
        for name, change, reason in (
            # The plan is a sidecar, but this role built no host pool for it.
            ("none", lambda specs: specs.clear(), "registered no sidecar"),
            ("extra", lambda specs: specs.append(draft), "registered draft, draft_swa"),
            (
                "only draft",
                lambda specs: specs.__setitem__(0, draft),
                "registered draft",
            ),
            (
                "indexed by the full pool",
                lambda specs: specs.__setitem__(0, on_full),
                "not from the SWA host pool",
            ),
        ):
            with self.subTest(sidecars=name):
                engine = windowed_draft_engine()
                change(engine.scheduler.tree_cache.sidecar_pool_specs)
                self._refused(engine, reason)

    def test_sidecar_must_be_addressed_by_the_window_host_pages(self):
        from sglang.srt.mem_cache.hicache_storage import PoolName

        def translated(pools):
            pools[str(PoolName.DRAFT_SWA)]._host_page_translator = lambda pages: pages

        def other_page_size(pools):
            pools[str(PoolName.DRAFT_SWA)] = FakeHostPool(2048, page_size=32)

        def fewer_pages(pools):
            pools[str(PoolName.DRAFT_SWA)] = FakeHostPool(512, page_size=64)

        def no_host_reads(pools):
            pools[str(PoolName.DRAFT_SWA)].transfer = SimpleNamespace()

        for change, reason in (
            (translated, "translates host page ids"),
            (other_page_size, "page for page"),
            (fewer_pages, "page for page"),
            (no_host_reads, "no host-to-host reads"),
        ):
            with self.subTest(change=change.__name__):
                engine = windowed_draft_engine()
                change(engine.host_pools)
                self._refused(engine, reason)

    def test_plan_verdict_is_shared_with_the_decode_cache_build(self):
        """The decode's cache build asks the same plan question before the
        cache exists; for raiden it must agree with the engine check."""
        windowed = draft_swa_kv_pool()
        raiden = SimpleNamespace(disaggregation_transfer_backend="raiden")
        for mode, pools, accepted in (
            ("sidecar", (windowed,), True),
            ("sidecar", (full_attention_draft_kv_pool(),), False),
            ("none", (), False),
            ("fused", (windowed,), False),
            ("packed", (windowed,), False),
        ):
            with self.subTest(mode=mode, pools=len(pools)):
                plan = draft_plan(mode, *pools)
                problem = startup_validation.offload_draft_plan_problem(
                    disagg=raiden, io_backend="raiden", algorithm="DFLASH", plan=plan
                )
                self.assertEqual(problem, startup_validation.draft_plan_problem(plan))
                self.assertEqual(problem is None, accepted)

    def test_other_transports_do_not_move_the_window_sidecar(self):
        with patch.dict(startup_validation._host_transports):
            startup_validation.register_host_transport(
                "test-transport",
                startup_validation.HostTransport("raiden", None, ("DFLASH",)),
            )
            engine = windowed_draft_engine()
            engine.scheduler.server_args.disaggregation_transfer_backend = (
                "test-transport"
            )
            engine.scheduler.spec_algorithm.supports_pd_decode_swa_hicache = (
                lambda: True
            )
            for role in self.ROLES:
                with self.assertRaisesRegex(
                    startup_validation.UnsupportedDramOffloadConfig, "draft sidecars"
                ):
                    validate_engine_as(engine, role=role)
            plan = engine.scheduler.draft_worker.hicache_draft_plan
            self.assertIn(
                "shared target KV only",
                startup_validation.offload_draft_plan_problem(
                    disagg=SimpleNamespace(
                        disaggregation_transfer_backend="test-transport"
                    ),
                    io_backend="raiden",
                    algorithm="DFLASH",
                    plan=plan,
                ),
            )


class TestDraftWindowPairRefusal(CustomTestCase):
    """Both roles move the draft's window or neither: a prefill fails the room
    of a decode that does otherwise, with the reason."""

    @staticmethod
    def _channel(*, draft):
        channel = raiden_offload.DramOffloadChannel(SimpleNamespace())
        channel._mgr = SimpleNamespace(_state_lock=contextlib.nullcontext())
        channel.bind_host_pools(
            FakeHostPool(64), FakeHostPool(16), FakeHostPool(16) if draft else None
        )
        return channel

    def test_unbound_channel_judges_nothing(self):
        channel = raiden_offload.DramOffloadChannel(SimpleNamespace())
        self.assertIsNone(channel.moves_draft_window())
        for decode_moves in (True, False):
            self.assertIsNone(channel.draft_window_mismatch(decode_moves=decode_moves))

    def test_roles_must_agree_on_the_draft_window(self):
        for mine, theirs in ((True, False), (False, True)):
            with self.subTest(mine=mine, theirs=theirs):
                channel = self._channel(draft=mine)
                self.assertEqual(channel.moves_draft_window(), mine)
                reason = channel.draft_window_mismatch(decode_moves=theirs)
                self.assertIn(SWITCH.name, reason)
                self.assertIn("DRAFT_SWA", reason)
                self.assertIn(
                    ("this engine" if mine else "its decode") + " moves", reason
                )
        for value in (True, False):
            self.assertIsNone(
                self._channel(draft=value).draft_window_mismatch(decode_moves=value)
            )

    def test_a_draft_window_pool_needs_the_window_pool(self):
        channel = raiden_offload.DramOffloadChannel(SimpleNamespace())
        channel._mgr = SimpleNamespace(_state_lock=contextlib.nullcontext())
        with self.assertRaisesRegex(ValueError, "SWA host pool"):
            channel.bind_host_pools(FakeHostPool(64), None, FakeHostPool(16))


if __name__ == "__main__":
    unittest.main()
