"""The TPU platform's speculative worker factory, reached through core in both identities.

``SGLANG_PLATFORM=tpu_oot`` is out of tree, so core asks
``TpuOOTPlatform.get_speculative_worker_cls`` itself; ``SGLANG_PLATFORM=tpu`` is
not, so ``sglang_tpu/hooks/spec_worker.py`` asks it. Both must pick the same
worker and give core's adaptive gate the same answer.
"""

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, sentinel

from sglang.srt.arg_groups import speculative_hook
from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.plugins.hook_registry import HookRegistry, HookType
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs
from sglang_tpu.experimental.speculative.block_spec_worker import TpuBlockSpecWorker
from sglang_tpu.experimental.speculative.chain_spec_worker import TpuChainSpecWorker
from sglang_tpu.experimental.speculative.pipeline_stage_worker import (
    TpuPipelineStageWorker,
    pipeline_stage_worker_cls,
)
from sglang_tpu.experimental.speculative.request_features import REQUEST_CAPABILITIES
from sglang_tpu.hooks.spec_worker import consult_in_tree_platform_worker
from sglang_tpu.platform import TpuOOTPlatform
from sglang_tpu.tpu_platform import TpuSRTPlatform

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_SELECTION = "sglang_tpu.experimental.speculative.worker_selection"
_HOOK_TARGET = (
    "sglang.srt.speculative.spec_info.SpeculativeAlgorithm.get_platform_worker_cls"
)


@contextmanager
def _in_tree_hook():
    """Install the mode-A AFTER hook on get_platform_worker_cls, then restore it."""
    raw = vars(SpeculativeAlgorithm)["get_platform_worker_cls"]
    try:
        HookRegistry._apply_target(
            _HOOK_TARGET, [(HookType.AFTER, consult_in_tree_platform_worker, None)]
        )
        yield
    finally:
        setattr(SpeculativeAlgorithm, "get_platform_worker_cls", raw)


@contextmanager
def _identity(platform):
    """``platform`` as current_platform; the in-tree identity also gets its hook."""
    with patch("sglang.srt.platforms.current_platform", platform):
        if platform.is_out_of_tree():
            yield
        else:
            with _in_tree_hook():
                yield


@contextmanager
def _pp_stage(*, last: bool):
    stage = SimpleNamespace(pp_group=SimpleNamespace(is_last_rank=last))
    with (
        patch(f"{_SELECTION}.model_parallel_is_initialized", return_value=True),
        patch(f"{_SELECTION}.get_parallel", return_value=stage),
    ):
        yield


def _select_worker(algorithm, *, last_pp_stage=True):
    """The TPU platform's worker for algorithm on a PP stage, or None for core's own."""
    with _pp_stage(last=last_pp_stage):
        return TpuSRTPlatform().get_speculative_worker_cls(algorithm.name)


def _identities():
    return (("tpu", TpuSRTPlatform()), ("tpu_oot", TpuOOTPlatform()))


class TestTpuSpecWorkerSelection(CustomTestCase):
    def test_platform_selects_the_experimental_workers(self):
        algo = SpeculativeAlgorithm
        expected = {
            algo.DFLASH: TpuBlockSpecWorker,
            algo.DSPARK: TpuBlockSpecWorker,
            algo.EAGLE3: TpuChainSpecWorker,
            algo.EAGLE: TpuChainSpecWorker,
            algo.NGRAM: None,
            algo.STANDALONE: None,
            algo.FROZEN_KV_MTP: None,
        }
        with envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(True):
            for algorithm, worker_cls in expected.items():
                self.assertIs(_select_worker(algorithm), worker_cls)
        with (
            envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(False),
            envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(False),
        ):
            for algorithm in expected:
                self.assertIsNone(_select_worker(algorithm))

    def test_platform_answers_server_arg_resolution_before_the_groups_exist(self):
        """adaptive_unsupported_reason asks the factory in the launcher, where reading
        the PP group raises; the answer there only has to name the plugin worker."""
        broken = MagicMock(side_effect=AssertionError("PP group read"))
        with (
            envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(True),
            patch(f"{_SELECTION}.model_parallel_is_initialized", return_value=False),
            patch(f"{_SELECTION}.get_parallel", broken),
        ):
            self.assertIs(
                TpuSRTPlatform().get_speculative_worker_cls("EAGLE3"),
                TpuChainSpecWorker,
            )

    def test_in_tree_identity_consults_the_platform_factory(self):
        """Core asks get_speculative_worker_cls only out of tree; the hook asks the
        in-tree TPU platform too, and keeps core's answer under tpu_oot."""
        platform = MagicMock()
        platform.get_speculative_worker_cls.return_value = sentinel.tpu_worker
        with patch("sglang.srt.platforms.current_platform", platform):
            platform.is_out_of_tree.return_value = False
            self.assertIs(
                consult_in_tree_platform_worker(None, SpeculativeAlgorithm.DFLASH),
                sentinel.tpu_worker,
            )
            platform.get_speculative_worker_cls.assert_called_once_with(
                algorithm="DFLASH"
            )
            platform.reset_mock()
            platform.is_out_of_tree.return_value = True
            self.assertIs(
                consult_in_tree_platform_worker(
                    sentinel.core_answer, SpeculativeAlgorithm.DFLASH
                ),
                sentinel.core_answer,
            )
            platform.get_speculative_worker_cls.assert_not_called()

    def test_in_tree_create_worker_returns_the_platform_worker(self):
        platform = MagicMock()
        platform.is_out_of_tree.return_value = False
        platform.get_speculative_worker_cls.return_value = sentinel.tpu_worker
        with patch("sglang.srt.platforms.current_platform", platform), _in_tree_hook():
            worker_cls = SpeculativeAlgorithm.EAGLE3.create_worker(MagicMock())
        self.assertIs(worker_cls, sentinel.tpu_worker)
        # A test that installed the plugin hooks process-wide may stack another copy.
        platform.get_speculative_worker_cls.assert_called_with(algorithm="EAGLE3")

    def test_core_create_worker_routes_both_identities_alike(self):
        """The real TPU platforms, reached through core's create_worker."""
        from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2
        from sglang.srt.speculative.multi_layer_eagle_worker_v2 import (
            MultiLayerEagleWorkerV2,
        )

        plain = ServerArgs(model_path="dummy", device="cpu")
        multi_layer = ServerArgs(
            model_path="dummy", device="cpu", enable_multi_layer_eagle=True
        )
        mtp = SpeculativeAlgorithm.from_string("NEXTN")
        on = (
            (mtp, plain, True, TpuChainSpecWorker),
            (SpeculativeAlgorithm.EAGLE3, plain, True, TpuChainSpecWorker),
            # The plugin worker serves multi-layer EAGLE too, as main's hook did.
            (SpeculativeAlgorithm.EAGLE3, multi_layer, True, TpuChainSpecWorker),
            (SpeculativeAlgorithm.DFLASH, plain, True, TpuBlockSpecWorker),
            (SpeculativeAlgorithm.DSPARK, plain, True, TpuBlockSpecWorker),
            (
                SpeculativeAlgorithm.EAGLE3,
                plain,
                False,
                pipeline_stage_worker_cls(TpuChainSpecWorker),
            ),
            (
                SpeculativeAlgorithm.DFLASH,
                plain,
                False,
                pipeline_stage_worker_cls(TpuBlockSpecWorker),
            ),
        )
        off = (
            (SpeculativeAlgorithm.EAGLE3, plain, EAGLEWorkerV2),
            (SpeculativeAlgorithm.EAGLE3, multi_layer, MultiLayerEagleWorkerV2),
        )
        for name, platform in _identities():
            with self.subTest(identity=name), _identity(platform):
                with envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(True):
                    for algorithm, args, last, worker_cls in on:
                        with _pp_stage(last=last):
                            self.assertIs(algorithm.create_worker(args), worker_cls)
                with (
                    envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(False),
                    envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(False),
                    _pp_stage(last=True),
                ):
                    for algorithm, args, worker_cls in off:
                        self.assertIs(algorithm.create_worker(args), worker_cls)

    def test_pp_stages_answer_every_request_capability_as_the_last_stage(self):
        """Each PP rank's scheduler admits a request by asking its own worker class;
        a stage answering otherwise queues a request the other stages abort, and
        their micro-batches diverge (a logprob request on a PP prefill server)."""
        args = ServerArgs(model_path="dummy", device="cpu")
        for name, platform in _identities():
            with (
                _identity(platform),
                envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(True),
            ):
                for algorithm in ("NEXTN", "EAGLE3", "DFLASH", "DSPARK"):
                    spec_algorithm = SpeculativeAlgorithm.from_string(algorithm)
                    with _pp_stage(last=True):
                        last = spec_algorithm.create_worker(args)
                    with _pp_stage(last=False):
                        stage = spec_algorithm.create_worker(args)
                    self.assertTrue(issubclass(stage, TpuPipelineStageWorker))
                    for capability in REQUEST_CAPABILITIES:
                        with self.subTest(
                            identity=name, algorithm=algorithm, capability=capability
                        ):
                            self.assertEqual(
                                getattr(stage, capability, None),
                                getattr(last, capability),
                            )

    def test_plugin_chain_worker_turns_adaptive_off_at_launch(self):
        """--speculative-adaptive with a plugin chain worker falls back to static
        params with core's warning, instead of failing in TpuEagle3DraftWorker."""
        for name, platform in _identities():
            for algorithm in ("EAGLE3", "EAGLE"):
                with self.subTest(identity=name, algorithm=algorithm):
                    args = ServerArgs(
                        model_path="dummy",
                        device="cpu",
                        speculative_algorithm=algorithm,
                        speculative_adaptive=True,
                    )
                    with (
                        envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(True),
                        _identity(platform),
                        self.assertLogs(speculative_hook.logger, "WARNING") as logs,
                    ):
                        speculative_hook._maybe_disable_adaptive(args)
                    self.assertFalse(resolving_view(args).speculative_adaptive)
                    self.assertIn("TpuChainSpecWorker", "\n".join(logs.output))

    def test_core_workers_keep_adaptive(self):
        for name, platform in _identities():
            with self.subTest(identity=name):
                args = ServerArgs(
                    model_path="dummy",
                    device="cpu",
                    speculative_algorithm="EAGLE3",
                    speculative_adaptive=True,
                )
                with (
                    envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(False),
                    envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(False),
                    _identity(platform),
                ):
                    speculative_hook._maybe_disable_adaptive(args)
                self.assertTrue(resolving_view(args).speculative_adaptive)


if __name__ == "__main__":
    unittest.main()
