# SPDX-License-Identifier: Apache-2.0
"""CPU unit test for SGLANG_TPU_DSV41_ENGRAM_TABLE_DIR: only the Engram tables
move to the table directory, under their checkpoint shard's file name."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import os
import unittest
from unittest import mock

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.models.deepseek_v41.loader import (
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


if __name__ == "__main__":
    unittest.main()
