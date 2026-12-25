"""The TPU platform's speculative worker factory, reached through core in both identities.

``SGLANG_PLATFORM=tpu_oot`` is out of tree, so core asks
``TpuOOTPlatform.get_speculative_worker_cls`` itself; ``SGLANG_PLATFORM=tpu`` is
not, so ``sglang_tpu/hooks/spec_worker.py`` asks it. Both must pick the same
worker and give core's adaptive gate the same answer. With the plugin workers
off, EAGLE and EAGLE3 keep core's driver with TPU draft execution (TpuEagleWorker).
"""

import ast
import inspect
import json
import os
import tempfile
import textwrap
import unittest
from contextlib import ExitStack, contextmanager
from types import SimpleNamespace
from unittest.mock import MagicMock, patch, sentinel

from sglang.srt.arg_groups import speculative_hook
from sglang.srt.arg_groups.overrides import (
    max_speculative_num_draft_tokens,
    resolution_result,
)
from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.plugins.hook_registry import HookRegistry, HookType
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.eagle_worker_tpu import TpuEagleWorker
from sglang_tpu.envs import envs
from sglang_tpu.experimental.speculative.block_spec_worker import TpuBlockSpecWorker
from sglang_tpu.experimental.speculative.chain_spec_worker import TpuChainSpecWorker
from sglang_tpu.experimental.speculative.pipeline_stage_worker import (
    TpuPipelineStageWorker,
)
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


_PLATFORM_PATCH_MODULES = (
    "sglang.srt.platforms",
    "sglang.srt.arg_groups.hicache_hook",
    "sglang.srt.arg_groups.kv_cache_hook",
    "sglang.srt.arg_groups.mamba_hook",
    "sglang.srt.arg_groups.model_override_base",
    "sglang.srt.arg_groups.parallel_hook",
    "sglang.srt.arg_groups.speculative_hook",
)


@contextmanager
def _identity(platform):
    """``platform`` as current_platform; the in-tree identity also gets its hook."""
    with ExitStack() as stack:
        for module_name in _PLATFORM_PATCH_MODULES:
            stack.enter_context(patch(f"{module_name}.current_platform", platform))
        if not platform.is_out_of_tree():
            stack.enter_context(_in_tree_hook())
        yield


@contextmanager
def _dummy_model_dir(architecture: str):
    """Minimal local HF config directory for full ServerArgs resolution on CPU."""
    config = {
        "architectures": [architecture],
        "model_type": "llama" if "Llama" in architecture else "qwen3",
        "hidden_size": 256,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "num_hidden_layers": 2,
        "vocab_size": 1000,
        "max_position_embeddings": 2048,
    }
    with tempfile.TemporaryDirectory(prefix="tpu_spec_select_") as path:
        with open(os.path.join(path, "config.json"), "w", encoding="utf-8") as handle:
            json.dump(config, handle)
        yield path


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


# Their worker modules import CUDA-only kernels at load time.
_ALGORITHMS_NOT_BUILDABLE_ON_CPU = frozenset({"NGRAM", "UNO"})


def _create_worker_arg_reads() -> set[str]:
    """The server arguments core's create_worker reads off its resolving view."""
    source = textwrap.dedent(inspect.getsource(SpeculativeAlgorithm.create_worker))
    return {
        node.attr
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "cfg"
    }


def _non_default(name: str) -> dict:
    default = getattr(ServerArgs(model_path="dummy"), name)
    assert isinstance(default, bool), (
        f"create_worker reads {name}; give this test a non-default value for it"
    )
    return {name: not default}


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
        off = {algorithm: None for algorithm in expected}
        off.update({algo.EAGLE3: TpuEagleWorker, algo.EAGLE: TpuEagleWorker})
        with (
            envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(False),
            envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(False),
        ):
            for algorithm, worker_cls in off.items():
                for last_pp_stage in (True, False):
                    self.assertIs(
                        _select_worker(algorithm, last_pp_stage=last_pp_stage),
                        worker_cls,
                    )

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
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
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
            (SpeculativeAlgorithm.EAGLE3, plain, False, TpuPipelineStageWorker),
            (SpeculativeAlgorithm.DFLASH, plain, False, TpuPipelineStageWorker),
        )
        off = (
            (mtp, plain, TpuEagleWorker),
            (SpeculativeAlgorithm.EAGLE3, plain, TpuEagleWorker),
            (SpeculativeAlgorithm.EAGLE3, multi_layer, MultiLayerEagleWorkerV2),
            (SpeculativeAlgorithm.DFLASH, plain, DFlashWorkerV2),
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
                        # The scheduler builds its worker under its own published args.
                        with get_context().override_server_args(
                            enable_multi_layer_eagle=args.enable_multi_layer_eagle
                        ):
                            self.assertIs(algorithm.create_worker(args), worker_cls)

    def test_rollback_route_mirrors_core_eagle_worker_choice(self):
        """Off the plugin route, TPU builds TpuEagleWorker exactly where core builds
        EAGLEWorkerV2. The platform answer preempts core's own branches, so each
        argument create_worker reads is flipped: a core branch the factory does not
        mirror (worker_selection._eagle_driver_cls) fails here."""
        from sglang.srt.speculative.eagle_worker_v2 import EAGLEWorkerV2

        reads = _create_worker_arg_reads()
        self.assertIn("enable_multi_layer_eagle", reads)
        variants = [{}] + [_non_default(name) for name in sorted(reads)]
        algorithms = [
            algorithm
            for algorithm in SpeculativeAlgorithm
            if not algorithm.is_none()
            and algorithm.name not in _ALGORITHMS_NOT_BUILDABLE_ON_CPU
        ]
        for algorithm in algorithms:
            for overrides in variants:
                with self.subTest(algorithm=algorithm.name, **overrides):
                    args = ServerArgs(model_path="dummy", device="cpu", **overrides)
                    with patch("sglang.srt.platforms.current_platform", SRTPlatform()):
                        core_cls = algorithm.create_worker(args)
                    # The scheduler builds its worker under its own published args.
                    with (
                        envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(False),
                        envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(False),
                        get_context().override_server_args(**overrides),
                    ):
                        tpu_cls = _select_worker(algorithm)
                    expected = TpuEagleWorker if core_cls is EAGLEWorkerV2 else None
                    self.assertIs(tpu_cls, expected)

    def test_tpu_workers_turn_adaptive_off_at_launch(self):
        """--speculative-adaptive with a TPU worker falls back to a complete,
        TPU-compatible static config across full argument resolution in both
        identities: neither the plugin chain worker nor TpuEagleWorker's
        compiled draft loop follows adaptive step changes."""
        routes = ((True, "TpuChainSpecWorker"), (False, "TpuEagleWorker"))
        flag_variants = (
            # Explicit topk=1 with steps and draft tokens omitted used to trip
            # _handle_eagle_family's static-resolver assertion once adaptive cleared.
            ({"speculative_eagle_topk": 1}, 3),
            # Omitting all three on Llama used to auto-choose topk=4 and fail
            # _validate_tpu_speculative_args.
            ({}, 3),
            # Explicit steps with topk and draft tokens omitted used to leave
            # topk=None into TPU validation.
            ({"speculative_num_steps": 5}, 5),
        )
        saved_env = dict(os.environ)
        try:
            for arch in ("Qwen3ForCausalLM", "LlamaForCausalLM"):
                with _dummy_model_dir(arch) as model_dir:
                    for name, platform in _identities():
                        for algorithm in ("EAGLE3", "EAGLE", "NEXTN"):
                            for plugin, worker_name in routes:
                                for extra_args, expected_steps in flag_variants:
                                    with self.subTest(
                                        arch=arch,
                                        identity=name,
                                        algorithm=algorithm,
                                        plugin=plugin,
                                        **extra_args,
                                    ):
                                        args = ServerArgs(
                                            model_path=model_dir,
                                            device="tpu",
                                            random_seed=42,
                                            speculative_algorithm=algorithm,
                                            speculative_adaptive=True,
                                            speculative_draft_model_path=model_dir,
                                            **extra_args,
                                        )
                                        with (
                                            envs.SGLANG_TPU_ENABLE_EXPERIMENTAL_SPEC_WORKER.override(
                                                plugin
                                            ),
                                            envs.SGLANG_TPU_HOST_PADDING_NO_D2H.override(
                                                False
                                            ),
                                            _identity(platform),
                                            self.assertLogs(
                                                speculative_hook.logger, "WARNING"
                                            ) as logs,
                                        ):
                                            args.resolve_once()
                                        self.assertFalse(
                                            resolution_result(
                                                args, "speculative_adaptive"
                                            )
                                        )
                                        self.assertEqual(
                                            resolution_result(
                                                args, "speculative_eagle_topk"
                                            ),
                                            1,
                                        )
                                        self.assertEqual(
                                            resolution_result(
                                                args, "speculative_num_steps"
                                            ),
                                            expected_steps,
                                        )
                                        self.assertEqual(
                                            resolution_result(
                                                args, "speculative_num_draft_tokens"
                                            ),
                                            expected_steps + 1,
                                        )
                                        self.assertEqual(
                                            max_speculative_num_draft_tokens(args),
                                            expected_steps + 1,
                                        )
                                        self.assertIn(
                                            worker_name, "\n".join(logs.output)
                                        )
        finally:
            os.environ.clear()
            os.environ.update(saved_env)


if __name__ == "__main__":
    unittest.main()
