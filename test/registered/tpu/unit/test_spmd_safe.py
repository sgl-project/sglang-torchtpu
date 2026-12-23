"""Exercise SPMD verification and shared executable input compatibility on TPU."""

import json
import os
import shlex
import signal
import subprocess
import sys
import tempfile
import traceback
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch_tpu  # noqa: F401
from torch_tpu._internal.distributed import tpu_distributed  # noqa: F401

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.compilation import spmd_compiler
from sglang_tpu.compilation.compiled_op import compiled_op, warmup_compiled_op
from sglang_tpu.compilation.direct_compile import direct_compile
from sglang_tpu.compilation.warmup_queue import collect_warmups
from sglang_tpu.rank_local import rank_slice
from sglang_tpu.testing.spmd_safe import run_recipes, verify_startup

register_tpu_ci(
    est_time=240,
    suite="stage-a-test-tpu-unit",
    chips=4,
    labels=["singlehost", "infra", "compile-tracer", "tp"],
)

_KEY = 'test/model.forward:["TARGET_VERIFY","NULL",1,8,false]'
_SCALED_TRACES = []


@compiled_op(spmd_safe=True)
def _scale(value, factor):
    _SCALED_TRACES.append(factor)
    return value * factor


def _worker_command(mode: str) -> list[str]:
    python = shlex.quote(sys.executable)
    worker = shlex.quote(str(Path(__file__).resolve()))
    return [
        "bash",
        "-lc",
        "unset RANK LOCAL_RANK LOCAL_WORLD_SIZE WORLD_SIZE; "
        f"eval $({python} -m torch.tpu.distributed); "
        "export TORCH_TPU_TOPOLOGY TORCH_TPU_SLICEBUILDER_ADDRESSES WORLD_SIZE; "
        f'{python} -m torch.distributed.run --standalone --nproc_per_node="$WORLD_SIZE" '
        f"{worker} --spmd-safe-worker {shlex.quote(mode)}",
    ]


class TestSPMDSafe(CustomTestCase):
    def test_shared_compilation_isolated_to_tp_subgroups(self):
        world_size = torch.accelerator.device_count()
        self.assertGreaterEqual(world_size, 4)
        subprocess.run(
            _worker_command("shared-subgroups"),
            env={
                **os.environ,
                "VERIFY_SPMD_SAFE": "0",
                "JAX_PLATFORMS": "cpu",
                "XLA_FLAGS": f"--xla_force_host_platform_device_count={world_size}",
                "SGLANG_TPU_SHARED_COMPILE_COST_PROFILE": "",
            },
            check=True,
            timeout=600,
        )

    def test_shared_compilation_checks_runtime_and_input_views(self):
        world_size = torch.accelerator.device_count()
        self.assertGreaterEqual(world_size, 2)
        subprocess.run(
            _worker_command("shared"),
            env={
                **os.environ,
                "VERIFY_SPMD_SAFE": "0",
                "JAX_PLATFORMS": "cpu",
                "XLA_FLAGS": f"--xla_force_host_platform_device_count={world_size}",
            },
            check=True,
            timeout=600,
        )

    def test_verification_accepts_matching_graphs_and_rejects_differences(self):
        world_size = torch.accelerator.device_count()
        self.assertGreaterEqual(world_size, 2)
        with tempfile.TemporaryDirectory() as temporary:
            for mode in ("matching", "mlir", "layout", "matching-subgroups"):
                with self.subTest(mode=mode):
                    matching = mode.startswith("matching")
                    output = Path(temporary) / mode

                    def launch_recipe(recipe, directory):
                        verify_startup(
                            _worker_command(recipe),
                            world_size=world_size,
                            local_world_size=world_size,
                            timeout=600,
                            dump_dir=directory,
                            env={
                                "JAX_PLATFORMS": "cpu",
                                "XLA_FLAGS": f"--xla_force_host_platform_device_count={world_size}",
                            },
                        )

                    status = run_recipes([mode], launch_recipe, output=output)
                    self.assertEqual(status, int(not matching))
                    workers = [
                        json.loads(path.read_text())
                        for path in output.glob("*/spmd-*/worker-*.json")
                    ]
                    self.assertEqual(
                        sorted(w["rank"] for w in workers), list(range(world_size))
                    )
                    for record in workers:
                        self.assertIn(_KEY, record["keys"])
                        helper_keys = [
                            key
                            for key in record["keys"]
                            if key.startswith("__main__._scale:")
                        ]
                        self.assertEqual(len(helper_keys), 1)
                        self.assertEqual(len(record["keys"]), 2)
                        self.assertEqual(record["passed"], matching)
                        group_size = (
                            world_size // 2
                            if mode.endswith("subgroups")
                            else world_size
                        )
                        self.assertEqual(
                            record["topology"],
                            {
                                "pp_size": 1,
                                "tp_size": world_size,
                                "attn_dp_size": world_size // group_size,
                            },
                        )
                        base = record["rank"] // group_size * group_size
                        self.assertEqual(
                            record["group_ranks"], list(range(base, base + group_size))
                        )
                        self.assertEqual(
                            set(record["differences"]),
                            {_KEY} if mode == "mlir" else set(),
                        )
                        self.assertEqual(
                            set(record["layout_differences"]),
                            {_KEY} if mode == "layout" else set(),
                        )
                    if mode == "matching-subgroups":
                        self.assertEqual(
                            len({w["mlir_hashes"][_KEY] for w in workers}), 2
                        )
                    if mode == "layout":
                        self.assertEqual(
                            len({w["mlir_hashes"][_KEY] for w in workers}), 1
                        )
                        self.assertEqual(
                            workers[0]["layout_differences"][_KEY][1], [[0, 1]]
                        )
                    result_files = list(output.glob("*/spmd-*/result.json"))
                    self.assertEqual(len(result_files), 1)
                    result = json.loads(result_files[0].read_text())
                    self.assertEqual(result["passed"], matching)
                    self.assertIn(
                        result["launcher_exit_code"],
                        (0, 1, -signal.SIGKILL)
                        if result["terminated_after_verification"]
                        else (int(not matching),),
                    )
                    self.assertFalse(
                        any(
                            error.startswith("Verification startup exceeded")
                            for error in result["errors"]
                        )
                    )
                    if not matching:
                        self.assertIn(json.dumps(_KEY), " ".join(result["errors"]))


def _run_shared_checks(group) -> None:
    rank = dist.get_rank(group)
    checks = unittest.TestCase()
    flags = os.environ.get("LIBTPU_INIT_ARGS", "")
    with (
        patch.dict(
            os.environ, {"LIBTPU_INIT_ARGS": flags + (" mismatch" if rank == 1 else "")}
        ),
        patch.object(spmd_compiler, "ThreadPoolExecutor") as serializer,
        get_context().override_server_args(use_spmd_compile=True),
    ):
        with checks.assertRaises(ValueError) as caught:
            with collect_warmups(group=group):
                checks.fail("Incompatible runtimes must fail before warmup")
        errors = [None] * dist.get_world_size(group)
        dist.all_gather_object(errors, str(caught.exception), group=group)
        checks.assertEqual(len(set(errors)), 1)
        checks.assertIn("LIBTPU_INIT_ARGS", errors[0])
        checks.assertIn("mismatch", errors[0])
        checks.assertIn("remove --use-spmd-compile", errors[0])
        serializer.assert_not_called()

    base = (
        (torch.arange(128 * 256, dtype=torch.float32) + rank)
        .reshape(128, 256)
        .to("tpu")
    )
    view = base.as_strided((128, 128), (256, 1), 1)
    for enabled in (False, True):
        traced = []

        def forward(value):
            traced.append(rank)
            return value * 2

        compiled = direct_compile(
            forward,
            specialization_key=lambda value: "view",
            name="test/shared.forward",
            spmd_safe=True,
        )
        with get_context().override_server_args(use_spmd_compile=enabled):
            with collect_warmups(group=group) as queue:
                checks.assertEqual(queue.spmd_compiler is not None, enabled)
                queue.calls.append(compiled.warmup_async(view))
        checks.assertEqual(traced, [rank] if not enabled or rank == 0 else [])
        checks.assertTrue(torch.equal(compiled(view).cpu(), view.cpu() * 2))

    for mode in ("stride", "offset", "binding"):
        value = view
        if rank == 1 and mode == "stride":
            value = base.as_strided((128, 128), (1, 256), 1)
        elif rank == 1 and mode == "offset":
            value = base.as_strided((128, 128), (256, 1), 2)
        argument = "other" if rank == 1 and mode == "binding" else "value"

        def forward(**kwargs):
            return next(iter(kwargs.values())) * 2

        compiled = direct_compile(
            forward,
            specialization_key=lambda **kwargs: mode,
            name="test/shared.forward",
            spmd_safe=True,
        )
        with get_context().override_server_args(use_spmd_compile=True):
            with checks.assertRaises(RuntimeError) as caught:
                with collect_warmups(group=group) as queue:
                    queue.calls.append(compiled.warmup_async(**{argument: value}))
        message = str(caught.exception)
        errors = [None] * dist.get_world_size(group)
        dist.all_gather_object(errors, message, group=group)
        checks.assertEqual(len(set(errors)), 1)
        checks.assertIn(f'graph=test/shared.forward:"{mode}"', message)
        checks.assertIn("owner=0, rank=1", message)
        if mode == "binding":
            checks.assertIn("owner_digest=", message)
            checks.assertIn("local_digest=", message)
        else:
            checks.assertIn("owner_specs=", message)
            checks.assertIn("local_specs=", message)
        checks.assertIsNone(compiled.cache[mode].executable)

    factors = (2, 3)
    with (
        envs.SGLANG_ENABLE_TORCH_COMPILE.override(True),
        get_context().override_server_args(
            use_spmd_compile=True, tpu_compile_tracer="direct"
        ),
        envs.SGLANG_DIRECT_COMPILE_ASYNC.override(False),
    ):
        # Unequal local caches must not change the graph inventory or owner order.
        if rank == 0:
            _scale(base, 2)
        _SCALED_TRACES.clear()
        for _ in range(2):
            with collect_warmups(group=group):
                for factor in factors:
                    warmup_compiled_op(_scale, base, factor=factor)
        # Owners are assigned round-robin in warmup order.
        checks.assertEqual(_SCALED_TRACES, [2, 3][rank : rank + 1] * 2)
        for factor in factors:
            checks.assertTrue(
                torch.equal(_scale(base, factor).cpu(), base.cpu() * factor)
            )
    dist.barrier(group=group)
    if rank == 0:
        print(
            "SPMD shared compilation: runtime, opt-out, matching views, stride/offset/binding, compiled_op checks passed",
            flush=True,
        )


def _run_subgroup_checks(group, device_group) -> None:
    checks = unittest.TestCase()
    rank, size = dist.get_rank(group), dist.get_world_size(group)
    engine = dist.get_rank() // size
    traced = []
    value = (
        torch.arange(128 * size, dtype=torch.float32).repeat(128, 1)
        + (dist.get_rank() + 1) * 128 * size
    ).to("tpu")

    def forward(value, factor):
        traced.append(factor)
        result = rank_slice(value, -1, size, rank) * factor + engine
        dist.all_reduce(result, group=device_group)
        return result

    compiled = direct_compile(
        forward,
        specialization_key=lambda value, factor: factor,
        name="test/subgroup.forward",
        spmd_safe=True,
        lift_rank=True,
    )
    factors = (2, 3, 4)
    # Let warmup select the sharing group, as it does for DP attention at startup.
    with (
        get_context().override_server_args(
            use_spmd_compile=True, tp_size=dist.get_world_size(), attn_dp_size=2
        ),
        get_parallel().override(
            tp_group=SimpleNamespace(cpu_group=dist.new_group(backend="gloo")),
            attn_tp_group=SimpleNamespace(cpu_group=group),
        ),
    ):
        with collect_warmups() as queue:
            checks.assertIs(queue.spmd_compiler.group, group)
            for factor in factors:
                queue.calls.append(compiled.warmup_async(value, factor))
        checks.assertEqual(
            traced, [factor for i, factor in enumerate(factors) if i % size == rank]
        )
        for factor in factors:
            total = sum(range(engine * size + 1, (engine + 1) * size + 1))
            columns = torch.arange(128, dtype=torch.float32) * size
            total = columns + 128 * sum(range(size)) + total * 128 * size
            expected = (total * factor + engine * size).repeat(128, 1)
            checks.assertTrue(torch.equal(compiled(value, factor).cpu(), expected))
    print(f"SPMD subgroup {engine} rank {rank}: shared collectives passed", flush=True)


def _run_worker(mode: str) -> None:
    dist.init_process_group(backend="tpu_dist")
    try:
        if mode.endswith("subgroups"):
            size = dist.get_world_size() // 2
            assert size >= 2 and dist.get_world_size() == size * 2
            for base in (0, size):
                ranks = list(range(base, base + size))
                device = dist.new_group(ranks, backend="tpu_dist")
                cpu = dist.new_group(ranks, backend="gloo")
                if dist.get_rank() in ranks:
                    group, device_group = cpu, device
        else:
            group = dist.new_group(backend="gloo")
        if mode == "shared-subgroups":
            _run_subgroup_checks(group, device_group)
            raise SystemExit(0)
        if mode == "shared":
            _run_shared_checks(group)
            raise SystemExit(0)
        rank = dist.get_rank()
        order = [0, 1] if mode == "layout" and rank == 1 else [1, 0]
        with torch.tpu.LayoutContext(torch.tpu.TpuLayout(minor_to_major=order)):
            value = torch.ones((128, 128)).to("tpu")
        observed = torch.tpu.get_device_layout_if_materialized(value)
        assert observed is not None and observed[0] == order, observed
        constant = (
            rank // size + 1
            if mode == "matching-subgroups"
            else 2
            if mode == "mlir" and rank == 1
            else 1
        )

        def forward(value):
            return value + constant

        compiled = direct_compile(
            forward,
            specialization_key=lambda value: ("TARGET_VERIFY", "NULL", 1, 8, False),
            name="test/model.forward",
            spmd_safe=True,
            lift_rank=False,
        )

        def unshared_forward(value):
            raise AssertionError("Unshared warmup must not be traced")

        with (
            get_context().override_server_args(
                use_spmd_compile=True,
                tpu_compile_tracer="direct",
                tp_size=dist.get_world_size(),
                attn_dp_size=2 if mode == "matching-subgroups" else 1,
            ),
            envs.SGLANG_ENABLE_TORCH_COMPILE.override(True),
            envs.SGLANG_DIRECT_COMPILE_ASYNC.override(False),
        ):
            with collect_warmups(group=group) as queue:
                warmup_compiled_op(compiled_op()(unshared_forward), value)
                warmup_compiled_op(
                    _scale,
                    torch.ones((128, 128)).to("tpu"),
                    factor=2,
                )
                queue.calls.append(compiled.warmup_async(value))
        raise AssertionError("Verification must exit before warmup execution")
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    if "--spmd-safe-worker" in sys.argv:
        status = 1
        try:
            _run_worker(sys.argv[-1])
        except SystemExit as error:
            status = 0 if error.code in (None, 0) else 1
        except BaseException:
            traceback.print_exc()
        finally:
            # As in test_collective_compile_cache, skip libtpu's atexit
            # StopSession: it can wedge the next test case's TPU initialization.
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(status)
    else:
        unittest.main()
