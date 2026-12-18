"""Building the Kimi-K3.1 programs from sglang's server settings and binding
them to the unified pools (sglang_program), over stub programs."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.k3_programs import sglang_bridge as bridge
from sglang_tpu.k3_programs import sglang_pools, sglang_program
from sglang_tpu.k3_programs.kimi_k3.layout import KDA, MLA

# Needs jax and torch_tpu, which the CPU runners do not install; the TPU unit
# stage's time budget is spent, so test_k3_programs_nightly.py runs it in the
# TPU nightly.
register_tpu_ci(
    est_time=30,
    suite="nightly-tpu-4-v7",
    nightly=True,
    disabled="runs in the TPU nightly through test_k3_programs_nightly.py",
)

RC = "sglang.srt.runtime_context"


def _server(max_running=8, context=1 << 20, kv="auto", draft=None, revision=None):
    return [
        mock.patch(
            f"{RC}.get_model",
            return_value=SimpleNamespace(context_length=context, kv_cache_dtype=kv),
        ),
        mock.patch(
            f"{RC}.get_schedule",
            return_value=SimpleNamespace(
                max_running_requests=max_running, chunked_prefill_size=8192
            ),
        ),
        mock.patch(
            f"{RC}.get_spec",
            return_value=SimpleNamespace(
                speculative_draft_model_path=draft,
                speculative_draft_model_revision=revision,
            ),
        ),
        mock.patch(f"{RC}.get_parallel", return_value=SimpleNamespace(tp_rank=3)),
    ]


class _Patched:
    def __init__(self, patches):
        self.patches = patches

    def __enter__(self):
        for p in self.patches:
            p.start()

    def __exit__(self, *exc):
        for p in self.patches:
            p.stop()


class StubProgram:
    def __init__(self):
        self.bound = None
        self.warm = False

    def bind_kv_caches(self, caches, groups):
        self.bound = (caches, groups)

    def warmup(self):
        self.warm = True


class TestServerConfig(CustomTestCase):
    def test_acceptance_lengths(self):
        self.assertEqual(
            sglang_program.parse_acc_lengths("7:3.78,3:2.87"), {7: 3.78, 3: 2.87}
        )
        self.assertIsNone(sglang_program.parse_acc_lengths(" "))
        with self.assertRaisesRegex(ValueError, "not 'drafts:mean length'"):
            sglang_program.parse_acc_lengths("3.78")

    def test_decode_config_from_server_settings(self):
        with (
            _Patched(_server()),
            tpu_envs.SGLANG_TPU_K3_PROGRAM_SIMULATE_ACC_LENGTHS.override(
                "7:3.78,3:2.87"
            ),
        ):
            config = sglang_program.server_engine_config("decode")
        self.assertEqual((config.role, config.max_num_seqs), ("decode", 8))
        with _Patched(_server()):
            prefill = sglang_program.server_engine_config("prefill")
        self.assertEqual((prefill.role, prefill.num_speculative_tokens), ("prefill", 0))
        self.assertEqual(config.num_speculative_tokens, 7)
        self.assertEqual(config.max_model_len, 1 << 20)
        self.assertEqual(
            [w for w, _ in config.synthetic_acceptance_rates_by_width], [3, 7]
        )

    def test_spec_schedule(self):
        self.assertEqual(
            sglang_program.parse_spec_schedule("1:8:7, 9:16:3"), ((1, 8, 7), (9, 16, 3))
        )
        self.assertEqual(sglang_program.parse_spec_schedule(""), ((1, 4, 7), (5, 8, 3)))
        with self.assertRaisesRegex(ValueError, "min:max:drafts"):
            sglang_program.parse_spec_schedule("1:8")
        with (
            _Patched(_server(max_running=16)),
            tpu_envs.SGLANG_TPU_K3_PROGRAM_SPEC_SCHEDULE.override("1:8:7,9:16:3"),
            tpu_envs.SGLANG_TPU_K3_PROGRAM_SIMULATE_ACC_LENGTHS.override(
                "7:3.78,3:2.87"
            ),
        ):
            config = sglang_program.server_engine_config("decode")
        self.assertEqual(
            config.num_speculative_tokens_per_batch_size, ((1, 8, 7), (9, 16, 3))
        )

    def test_server_settings_the_programs_need(self):
        with (
            _Patched(_server(max_running=None)),
            self.assertRaisesRegex(ValueError, "--max-running-requests"),
        ):
            sglang_program.server_engine_config("decode")
        with (
            _Patched(_server()),
            tpu_envs.SGLANG_TPU_K3_PROGRAM_PRESHARDED.override(None),
            self.assertRaisesRegex(ValueError, "SGLANG_TPU_K3_PROGRAM_PRESHARDED"),
        ):
            sglang_program.build_from_server()
        with (
            _Patched(_server(draft=None)),
            tpu_envs.SGLANG_TPU_K3_PROGRAM_PRESHARDED.override("/presharded"),
            self.assertRaisesRegex(ValueError, "SGLANG_TPU_K3_PROGRAM_DRAFT"),
        ):
            sglang_program.build_from_server()

    def test_the_draft_must_be_one_the_kernels_run(self):
        # Neither the MLA draft nor a speculator the fused GQA kernel runs.
        with tempfile.TemporaryDirectory() as d:
            (Path(d) / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
            with (
                _Patched(_server(draft=d)),
                tpu_envs.SGLANG_TPU_K3_PROGRAM_PRESHARDED.override("/presharded"),
                self.assertRaisesRegex(ValueError, "not a DSpark speculator"),
            ):
                sglang_program.build_from_server()

    def test_the_draft_loads_at_the_pinned_revision(self):
        with tempfile.TemporaryDirectory() as d:
            snapshot = Path(d, "models--Inferact--Draft", "snapshots", "6a2ef20a")
            snapshot.mkdir(parents=True)
            (snapshot / "config.json").write_text(json.dumps({"model_type": "qwen3"}))
            with (
                _Patched(_server(draft="Inferact/Draft", revision="6a2ef20a")),
                tpu_envs.SGLANG_TPU_K3_PROGRAM_PRESHARDED.override("/presharded"),
                mock.patch(
                    "huggingface_hub.snapshot_download", return_value=str(snapshot)
                ) as download,
                self.assertRaisesRegex(ValueError, "not a DSpark speculator"),
            ):
                sglang_program.build_from_server()
            download.assert_called_once_with(
                "Inferact/Draft", revision="6a2ef20a", local_files_only=True
            )
            self.assertEqual(sglang_program._snapshot_revision(snapshot), "6a2ef20a")
            self.assertIsNone(sglang_program._snapshot_revision(Path(d)))


class TestBinding(CustomTestCase):
    def _pool(self):
        with mock.patch(
            f"{RC}.get_model", return_value=SimpleNamespace(kv_cache_dtype="auto")
        ):
            sglang_pools.K3StatePool(size=4, mamba_layer_ids=KDA, device="cpu")
            return sglang_pools.K3UnifiedKVPool(
                size=10 * 8192,
                page_size=8192,
                dtype=torch.bfloat16,
                layer_num=len(MLA),
                device="cpu",
            )

    def test_binds_the_unified_pools(self):
        kv = self._pool()
        with _Patched(_server()):
            config = sglang_program.server_engine_config("decode")
        program = StubProgram()
        steps = sglang_program._role_steps("decode", program, config, kv)
        caches, groups = program.bound
        self.assertIs(caches, kv.caches)
        self.assertTrue(program.warm)
        self.assertTrue(program.kv_by_tp_rank)
        self.assertEqual(program.index_pools, kv.index_pools)
        # 1M tokens over 8192-token logical blocks.
        self.assertEqual(steps.table_width, 128)
        self.assertEqual(groups[0].table_width, 128)
        self.assertEqual(
            groups[0].layer_names,
            tuple(bridge.mla_layer_name(layer) for layer in MLA)
            + tuple(bridge.draft_layer_name(i) for i in range(5)),
        )
        self.assertEqual(len(groups), 1 + bridge.KDA_PER_POOL)
        self.assertEqual(steps.schedule, ((1, 4, 7), (5, 8, 3)))

    def test_builds_both_roles_steps(self):
        kv = self._pool()
        programs = {"prefill": object(), "decode": object()}
        configs = {"prefill": "prefill config", "decode": "decode config"}
        target = SimpleNamespace(
            model_runner=SimpleNamespace(
                token_to_kv_pool=SimpleNamespace(full_kv_pool=kv)
            )
        )

        def role_steps(role, program, config, pool):
            self.assertIs(pool, kv)
            return SimpleNamespace(
                role=role, program=program, config=config, plan=kv.plan
            )

        with (
            mock.patch.object(sglang_program, "_program", programs),
            mock.patch.object(sglang_program, "_config", configs),
            mock.patch.object(sglang_program, "_role_steps", side_effect=role_steps),
        ):
            steps = sglang_program.build_steps(target)
        for role in ("prefill", "decode"):
            built = getattr(steps, role)
            self.assertEqual(
                (built.role, built.program, built.config),
                (role, programs[role], configs[role]),
            )
        self.assertIs(steps.prefill.first_tokens, steps.decode.first_tokens)
        with (
            mock.patch.object(sglang_program, "_program", None),
            self.assertRaisesRegex(RuntimeError, "not built at model load"),
        ):
            sglang_program.build_steps(target)


class TestPdRoles(CustomTestCase):
    """An engine of a P/D pair builds and binds its role's program only."""

    def _disagg(self, mode):
        return mock.patch(
            f"{RC}.get_disagg",
            return_value=SimpleNamespace(disaggregation_mode=mode),
        )

    def test_server_role(self):
        for mode, role in (
            ("null", "colocated"),
            ("prefill", "prefill"),
            ("decode", "decode"),
        ):
            with self._disagg(mode):
                self.assertEqual(sglang_program.server_role(), role)
        with self._disagg("encode"), self.assertRaisesRegex(ValueError, "'encode'"):
            sglang_program.server_role()

    def test_builds_the_roles_programs(self):
        from torch_tpu._internal import execution_mode

        from sglang_tpu.k3_programs import sglang_colocated

        # build_from_server sets the process's eager mode.
        self.addCleanup(
            setattr, execution_mode, "eager_mode", execution_mode.eager_mode
        )

        class Built:
            def __init__(self, role):
                self.role, self.loaded = role, False

            def load_weights(self):
                self.loaded = True

        for mode, roles in (
            ("null", ("prefill", "decode")),
            ("prefill", ("prefill",)),
            ("decode", ("decode",)),
        ):
            with (
                self.subTest(mode=mode),
                tempfile.TemporaryDirectory() as draft,
                _Patched(_server(draft=draft)),
                self._disagg(mode),
                tpu_envs.SGLANG_TPU_K3_PROGRAM_PRESHARDED.override("/presharded"),
                mock.patch(
                    "sglang_tpu.k3_programs.kimi_k3.kernels.dspark.DraftConfig"
                    ".from_checkpoint",
                    return_value=SimpleNamespace(layers=bridge.DSPARK_DRAFT_LAYERS),
                ),
                mock.patch(
                    "sglang_tpu.k3_programs.kimi_k3.program.build",
                    side_effect=lambda config, *args, **kwargs: Built(config.role),
                ),
                mock.patch.object(sglang_colocated, "share_experts") as experts,
                mock.patch.object(sglang_colocated, "share_first_aux") as first_aux,
                mock.patch.object(sglang_program, "_program", None),
                mock.patch.object(sglang_program, "_config", None),
            ):
                programs = sglang_program.build_from_server()
                self.assertEqual(tuple(programs), roles)
                self.assertEqual(tuple(sglang_program._config), roles)
                for role, program in programs.items():
                    self.assertEqual(program.role, role)
                    self.assertTrue(program.loaded)
                # Only a colocated engine's programs share experts and the
                # prefill's aux streams.
                shared = mode == "null"
                self.assertEqual(experts.called, shared)
                self.assertEqual(first_aux.called, shared)

    def test_builds_one_roles_steps(self):
        kv = TestBinding._pool(self)
        target = SimpleNamespace(
            model_runner=SimpleNamespace(
                token_to_kv_pool=SimpleNamespace(full_kv_pool=kv)
            )
        )
        for role in ("prefill", "decode"):
            built = SimpleNamespace(role=role, plan=kv.plan)
            with (
                mock.patch.object(sglang_program, "_program", {role: object()}),
                mock.patch.object(sglang_program, "_config", {role: object()}),
                mock.patch.object(sglang_program, "_role_steps", return_value=built),
            ):
                self.assertIs(sglang_program.build_steps(target), built)


if __name__ == "__main__":
    unittest.main()
