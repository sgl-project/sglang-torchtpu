"""Multi-tokenizer workers (--tokenizer-worker-num > 1) load plugins like every other
process entry point.

A tokenizer worker is a fresh process that builds its TokenizerManager and serving
classes in http_server.init_multi_tokenizer(). Platform plugins (sglang_tpu) register
hooks on those classes, so the worker has to run load_plugins() before it builds them.

Each probe runs in a spawned interpreter (as a worker starts from nothing) with a test
plugin installed through a temporary .dist-info on sys.path. The plugin hooks
multi_tokenizer_mixin.get_main_process_id, which http_server imported by name before
the worker starts, so a probe sees the hook only if the worker loaded plugins, applied
the hook and rebound http_server's imported name. init_multi_tokenizer is stopped at its
shared-memory read, the first step after get_main_process_id.
"""

import asyncio
import multiprocessing as mp
import os
import queue as queue_mod
import sys
import tempfile
import textwrap
import traceback
import unittest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=130, suite="base-a-test-cpu")

_PLUGIN = "sglang_w10_test_plugin"
_MARK = 424242


def _install_test_plugin(root):
    """A general plugin whose hook makes get_main_process_id return _MARK."""
    with open(os.path.join(root, f"{_PLUGIN}.py"), "w") as f:
        f.write(
            textwrap.dedent(
                f"""
                from sglang.srt.plugins.hook_registry import HookRegistry, HookType

                def _mark(original, *args, **kwargs):
                    return {_MARK}

                def register():
                    HookRegistry.register(
                        "sglang.srt.managers.multi_tokenizer_mixin.get_main_process_id",
                        _mark,
                        HookType.AROUND,
                    )
                """
            )
        )
    info = os.path.join(root, f"{_PLUGIN}-0.0.dist-info")
    os.makedirs(info)
    with open(os.path.join(info, "METADATA"), "w") as f:
        f.write(f"Metadata-Version: 2.1\nName: {_PLUGIN}\nVersion: 0.0\n")
    with open(os.path.join(info, "entry_points.txt"), "w") as f:
        f.write(f"[sglang.srt.plugins]\nw10_test = {_PLUGIN}:register\n")


class _StopAtSharedMemory(Exception):
    pass


_BODY = {
    "messages": [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Fix the failing test in parser.py.\n" * 40},
        {"role": "assistant", "content": "Reading parser.py first."},
        {"role": "user", "content": "def parse(x):\n    return x.split(',')\n" * 30},
    ],
    "thinking": True,
}


def _probe(queue, root, mode, tokenizer_path=None):
    """mode "worker": init_multi_tokenizer up to its shared-memory read;
    mode "main": load_plugins() once, as the Engine does."""
    try:
        sys.path.insert(0, root)
        # An inherited SGLANG_PLUGINS allowlist must still admit the test plugin.
        allowed = os.environ.get("SGLANG_PLUGINS")
        if allowed:
            os.environ["SGLANG_PLUGINS"] = f"{allowed},w10_test"
        from sglang.srt import plugins
        from sglang.srt.entrypoints import http_server
        from sglang.srt.plugins.hook_registry import HookRegistry

        seen = {}
        if mode == "worker":

            def read_from_shared_memory(name):
                seen["loaded_before_read"] = plugins._plugins_loaded
                seen["shm_name"] = name
                raise _StopAtSharedMemory(name)

            http_server.read_from_shared_memory = read_from_shared_memory
            try:
                asyncio.run(http_server.init_multi_tokenizer())
            except _StopAtSharedMemory:
                pass
        else:
            plugins.load_plugins()
            seen["shm_name"] = (
                f"multi_tokenizer_args_{http_server.get_main_process_id()}"
            )
        ids = None
        if tokenizer_path:
            from tokenizers import Tokenizer

            from sglang.srt.parser.deepseek_recipe_renderer import DeepSeekRecipe

            recipe = DeepSeekRecipe("dsv41", Tokenizer.from_file(tokenizer_path))
            ids = recipe.encode(dict(_BODY))
        queue.put(
            (
                "ok",
                seen.get("loaded_before_read"),
                seen.get("shm_name"),
                sorted(HookRegistry._hooks),
                sorted(HookRegistry._patched),
                ids,
            )
        )
    except BaseException:
        queue.put(("error", traceback.format_exc()))


def _run(test, mode, tokenizer_path=None):
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    proc = ctx.Process(target=_probe, args=(queue, test.root, mode, tokenizer_path))
    proc.start()
    try:
        result = queue.get(timeout=240)
    except queue_mod.Empty:
        test.fail(f"{mode} probe gave no result (exit code {proc.exitcode})")
    finally:
        proc.join(timeout=30)
        if proc.is_alive():
            proc.kill()
            proc.join()
    if result[0] == "error":
        test.fail(f"{mode} probe raised:\n{result[1]}")
    test.assertEqual(proc.exitcode, 0, f"{mode} probe exited with {proc.exitcode}")
    return result[1:]


class _PluginTestCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.root = self._tmp.name
        _install_test_plugin(self.root)

    def tearDown(self):
        self._tmp.cleanup()


class TestMultiTokenizerPlugins(_PluginTestCase):
    def test_worker_applies_plugin_hooks_before_building_its_managers(self):
        loaded_before_read, shm_name, hooks, applied, _ = _run(self, "worker")
        self.assertTrue(loaded_before_read)
        # The hooked get_main_process_id reached init_multi_tokenizer through
        # http_server's already-imported name.
        self.assertEqual(shm_name, f"multi_tokenizer_args_{_MARK}")
        target = "sglang.srt.managers.multi_tokenizer_mixin.get_main_process_id"
        self.assertIn(target, hooks)
        self.assertIn(target, applied)

    def test_worker_applies_the_same_hooks_as_the_main_process(self):
        # On a TPU host this also compares every sglang_tpu hook target. Applied
        # targets are compared too: apply_hooks logs and skips a failing target.
        _, worker_shm, worker_hooks, worker_applied, _ = _run(self, "worker")
        _, main_shm, main_hooks, main_applied, _ = _run(self, "main")
        self.assertEqual(worker_shm, main_shm)
        self.assertEqual(worker_hooks, main_hooks)
        self.assertEqual(worker_applied, main_applied)


_TOKENIZER_ENV = "SGLANG_TEST_DSV41_TOKENIZER_JSON"


@unittest.skipUnless(
    os.path.isfile(os.environ.get(_TOKENIZER_ENV, "")),
    f"set {_TOKENIZER_ENV} to the DeepSeek-V4.1 tokenizer.json",
)
class TestMultiTokenizerPromptIds(_PluginTestCase):
    def test_worker_encodes_the_same_prompt_ids_as_the_main_process(self):
        path = os.environ[_TOKENIZER_ENV]
        worker_ids = _run(self, "worker", path)[-1]
        main_ids = _run(self, "main", path)[-1]
        self.assertGreater(len(main_ids), 100)
        self.assertEqual(worker_ids, main_ids)


if __name__ == "__main__":
    unittest.main()
