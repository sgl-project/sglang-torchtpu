# SPDX-License-Identifier: Apache-2.0
"""CPU unit test for SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR: only the Engram tables
move to the table directory, under their checkpoint shard's file name."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import importlib.util
import os
import unittest
from pathlib import Path
from unittest import mock

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.models.deepseek_v41.loader import (
    ENGRAM_TABLE_DIR_REQUIRED_PREFIX,
    engram_shard_of,
)

CKPT = "gs://bucket/DeepSeek-V4.1-Flash"
SHARD_OF = {
    "layers.1.engram.embed.weight": f"{CKPT}/model-00047-of-00048.safetensors",
    "layers.1.engram.embed.scale": f"{CKPT}/model-00047-of-00048.safetensors",
    "layers.14.engram.embed.weight": f"{CKPT}/model-00048-of-00048.safetensors",
    "layers.2.attn.wq.weight": f"{CKPT}/model-00002-of-00048.safetensors",
}
TABLES = frozenset(n for n in SHARD_OF if ".engram.embed." in n)


class TestEngramTableDir(CustomTestCase):
    def test_unset_keeps_checkpoint(self):
        with mock.patch.dict(os.environ, {"SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR": ""}):
            self.assertIs(engram_shard_of(SHARD_OF, TABLES), SHARD_OF)

    def test_tables_move(self):
        d = "gs://bucket/dsv41-engram-mxfp4-ocp"
        with mock.patch.dict(os.environ, {"SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR": d}):
            moved = engram_shard_of(SHARD_OF, TABLES)
        self.assertEqual(
            moved["layers.1.engram.embed.scale"],
            f"{d}/model-00047-of-00048.safetensors",
        )
        self.assertEqual(
            moved["layers.14.engram.embed.weight"],
            f"{d}/model-00048-of-00048.safetensors",
        )
        self.assertEqual(
            moved["layers.2.attn.wq.weight"], SHARD_OF["layers.2.attn.wq.weight"]
        )

    def test_recipe_placeholder_fails_fast(self):
        placeholder = "REQUIRED: export SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR=<dir>"
        with mock.patch.dict(
            os.environ, {"SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR": placeholder}
        ):
            with self.assertRaisesRegex(
                RuntimeError, "SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR is not set.*<dir>"
            ):
                engram_shard_of(SHARD_OF, TABLES)


def _load_universal_recipe():
    """The AgentX shared recipe module, loaded fresh (it reads the env at import)."""
    path = (
        Path(__file__).resolve().parents[5]
        / "benchmark/tpu/recipe/configs/deepseek_v41_flash_agx"
        / "deepseek_v41_flash_dspark_universal.py"
    )
    spec = importlib.util.spec_from_file_location("_dsv41_universal_fresh", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestRecipeEngramTableDir(CustomTestCase):
    KEY = "SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR"

    def test_unset_renders_the_placeholder_the_loader_refuses(self):
        env = {k: v for k, v in os.environ.items() if k != self.KEY}
        with mock.patch.dict(os.environ, env, clear=True):
            value = _load_universal_recipe().UNIVERSAL_RUNTIME_ENV[self.KEY]
            self.assertTrue(value.startswith(ENGRAM_TABLE_DIR_REQUIRED_PREFIX))
            with mock.patch.dict(os.environ, {self.KEY: value}):
                with self.assertRaisesRegex(RuntimeError, "is not set"):
                    engram_shard_of(SHARD_OF, TABLES)

    def test_set_env_is_used(self):
        d = "/data/dsv41-engram-mxfp4"
        with mock.patch.dict(os.environ, {self.KEY: d}):
            module = _load_universal_recipe()
        self.assertEqual(module.UNIVERSAL_RUNTIME_ENV[self.KEY], d)


if __name__ == "__main__":
    unittest.main()
