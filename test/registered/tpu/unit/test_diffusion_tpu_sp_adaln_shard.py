# SPDX-License-Identifier: Apache-2.0
"""CPU unit & multi-rank tests for shared SP AdaLN sharding (sp_adaln_shard)."""

from __future__ import annotations

import gc
import json
import os
import socket
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

# Host-CPU tests: keep diffusion platform on CPU even in the TPU image.
os.environ.setdefault("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import torch
import torch.multiprocessing as mp
from torch import nn
from torch.multiprocessing.reductions import StorageWeakRef

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MiniMaxH3DiTArchConfig,
)
from sglang.multimodal_gen.runtime.distributed.parallel_state import (
    cleanup_dist_env_and_memory,
    maybe_init_distributed_environment_and_model_parallel,
    model_parallel_is_initialized,
    use_sequence_parallel_group,
)
from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as dit
from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
    ensure_distributed_env_defaults,
)
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(est_time=90, suite="stage-a-test-tpu-unit", chips=1)

from sglang_tpu.multimodal_gen import sp_adaln_shard  # noqa: E402
from sglang_tpu.multimodal_gen.minimax_h3 import patches as h3_patches  # noqa: E402

_DIST_TIMEOUT_S = 120
_SPAWN_TIMEOUT_S = 240

_INT_BIT_VIEWS: dict[torch.dtype, torch.dtype] = {
    torch.bfloat16: torch.int16,
    torch.float16: torch.int16,
    torch.float32: torch.int32,
    torch.float64: torch.int64,
}


def _tensors_bit_equal(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Exact shape, dtype, and raw bit equality (distinguishes -0.0 / +0.0)."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    a_c = a.detach().contiguous()
    b_c = b.detach().contiguous()
    bit_dtype = _INT_BIT_VIEWS.get(a.dtype)
    if bit_dtype is not None:
        return torch.equal(a_c.view(bit_dtype), b_c.view(bit_dtype))
    return torch.equal(a_c, b_c)


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def _arch(layers: int, *, curve: bool = False) -> MiniMaxH3DiTArchConfig:
    hidden = 128
    return MiniMaxH3DiTArchConfig(
        num_layers=layers,
        token_refiner_num_layers=1,
        hidden_size=hidden,
        num_attention_heads=2,
        attention_head_dim=64,
        ffn_hidden_size=256,
        text_dim=32,
        time_embed_hidden_size=32,
        time_embed_dim=32,
        adaln_out_features=18 * hidden,
        final_adaln_out_features=2 * hidden,
        adaln_curve_grid=16 if curve else None,
    )


def _block_model(arch: MiniMaxH3DiTArchConfig, seed: int = 0) -> dit.MiniMaxH3DiTModel:
    """Real MiniMaxH3DiTModel carrying ``arch.num_layers`` initialized blocks."""
    torch.manual_seed(seed)
    model = object.__new__(dit.MiniMaxH3DiTModel)
    nn.Module.__init__(model)
    model.arch = arch
    model.adaln_cache = None
    model.adaln_t_table = None
    model._adaln_precomputed = False
    blocks = []
    for index in range(arch.num_layers):
        block = dit.MiniMaxH3DiTBlock(
            arch, None, prefix=f"blocks.{index}", layer_index=index
        )
        block.requires_grad_(False)
        block.adaln_proj.linear.weight.data.normal_(0, 0.08)
        block.adaln_proj.linear.bias.data.normal_(0, 0.3)
        blocks.append(block)
    model.blocks = nn.ModuleList(blocks)
    return model


def _adaln_input(
    arch: MiniMaxH3DiTArchConfig, timesteps: int = 2, seed: int = 7
) -> torch.Tensor:
    dtype = torch.float32 if arch.adaln_curve_grid is not None else torch.bfloat16
    gen = torch.Generator().manual_seed(seed)
    return nn.functional.silu(
        torch.randn(timesteps, arch.time_embed_dim, generator=gen)
    ).to(dtype)


def _init_single_rank() -> None:
    if not model_parallel_is_initialized():
        ensure_distributed_env_defaults()
        maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)


def _gloo_barrier(group=None, async_op=False, device_ids=None):
    torch.distributed.all_reduce(torch.zeros(1), group=group)


def _worker_entry(
    rank: int, world: int, port: int, out_dir: str, fn_name: str, payload
):
    os.environ["SGLANG_DIFFUSION_PLATFORM_OVERRIDE"] = "cpu"
    os.environ["MASTER_ADDR"] = "127.0.0.1"
    os.environ["MASTER_PORT"] = str(port)
    os.environ["RANK"] = str(rank)
    os.environ["LOCAL_RANK"] = str(rank)
    os.environ["WORLD_SIZE"] = str(world)
    torch.set_num_threads(1)
    torch.distributed.barrier = _gloo_barrier
    maybe_init_distributed_environment_and_model_parallel(
        tp_size=1,
        sp_size=world,
        ulysses_degree=world,
        ring_degree=1,
        dist_timeout=_DIST_TIMEOUT_S,
    )
    try:
        result = globals()[fn_name](rank, world, payload)
        with open(os.path.join(out_dir, f"rank_{rank}.json"), "w") as handle:
            json.dump(result, handle)
    finally:
        cleanup_dist_env_and_memory()


def _run_multiprocess(world: int, fn_name: str, payload) -> list:
    port = _free_port()
    ctx = mp.get_context("spawn")
    with tempfile.TemporaryDirectory() as out_dir:
        procs = [
            ctx.Process(
                target=_worker_entry,
                args=(rank, world, port, out_dir, fn_name, payload),
            )
            for rank in range(world)
        ]
        for proc in procs:
            proc.start()
        for proc in procs:
            proc.join(timeout=_SPAWN_TIMEOUT_S)
            if proc.is_alive():
                proc.kill()
                raise TimeoutError(f"worker {proc.pid} timed out in {fn_name}")
            if proc.exitcode != 0:
                raise RuntimeError(
                    f"worker {proc.pid} exited with code {proc.exitcode} in {fn_name}"
                )
        results = []
        for rank in range(world):
            with open(os.path.join(out_dir, f"rank_{rank}.json")) as handle:
                results.append(json.load(handle))
        return results


def _mp_bit_exact_cases(rank: int, world: int, cases: list[dict]) -> list[dict]:
    """Run replicated vs SP-sharded MiniMax-H3 AdaLN on real gloo SP group."""
    h3_patches.install()
    records = []
    for case in cases:
        arch = _arch(case["layers"], curve=case["curve"])
        ref_model = _block_model(arch, seed=case["seed"])
        sharded_model = _block_model(arch, seed=case["seed"])
        adaln_in = _adaln_input(
            arch, timesteps=case["timesteps"], seed=case["seed"] + 3
        )

        with torch.no_grad():
            expected = [block.adaln_proj(adaln_in) for block in ref_model.blocks]

        first, end, per_rank = sp_adaln_shard.block_range(case["layers"], world, rank)
        unowned_refs = [
            StorageWeakRef(p.untyped_storage())
            for idx, b in enumerate(sharded_model.blocks)
            if not (first <= idx < end)
            for p in b.adaln_proj.parameters()
        ]
        with (
            patch.object(h3_patches, "_should_shard_h3_adaln", return_value=True),
            patch.object(h3_patches, "_h3_adaln_unsupported_reason", return_value=None),
        ):
            enabled = h3_patches.enable_sp_adaln_shard(sharded_model)
        gc.collect()
        freed_all = all(
            b.adaln_proj.linear.weight.numel() == 0
            for idx, b in enumerate(sharded_model.blocks)
            if not (first <= idx < end)
        )
        storages_dropped = all(ref.expired() for ref in unowned_refs)

        with torch.no_grad():
            adaln_table = sharded_model._batch_block_adaln_params(adaln_in)

        assert isinstance(adaln_table, torch.Tensor)
        layer_indices = [
            getattr(b, h3_patches._ADALN_LAYER_INDEX_BUF) for b in sharded_model.blocks
        ]
        table_zero_offset = (
            adaln_table.storage_offset() == 0
            and adaln_table.is_contiguous()
            and all(idx.storage_offset() == 0 for idx in layer_indices)
            and all(
                h3_patches._ADALN_LAYER_INDEX_BUF not in b.state_dict()
                for b in sharded_model.blocks
            )
        )
        bit_exact = (
            table_zero_offset
            and len(layer_indices) == len(expected)
            and all(
                all(
                    _tensors_bit_equal(g, e)
                    for g, e in zip(
                        block.adaln_proj.split_output(
                            adaln_table.index_select(0, idx).squeeze(0)
                        ),
                        e_block,
                        strict=True,
                    )
                )
                for block, idx, e_block in zip(
                    sharded_model.blocks, layer_indices, expected, strict=True
                )
            )
        )
        state = sharded_model.__dict__[h3_patches._SP_ADALN_STATE]
        records.append(
            {
                "name": case["name"],
                "enabled": enabled,
                "first": state.shard.first,
                "end": state.shard.end,
                "per_rank": state.shard.per_rank,
                "freed_all": freed_all,
                "storages_dropped": storages_dropped,
                "bit_exact": bit_exact,
            }
        )
    return records


class TestSPAdalnShardUnit(CustomTestCase):
    def test_block_range_partitions(self):
        for layers in (1, 6, 13, 50, 64):
            for sp_size in (1, 2, 4, 8, 16):
                covered = []
                for rank in range(sp_size):
                    first, end, per_rank = sp_adaln_shard.block_range(
                        layers, sp_size, rank
                    )
                    self.assertLessEqual(end - first, per_rank)
                    covered.extend(range(first, end))
                self.assertEqual(
                    covered,
                    list(range(layers)),
                    f"partition mismatch for layers={layers}, sp_size={sp_size}",
                )
        self.assertEqual(sp_adaln_shard.block_range(50, 8, 7), (49, 50, 7))
        self.assertEqual(sp_adaln_shard.block_range(6, 4, 3), (6, 6, 2))

    def _check_generic_dit_case(self, layers: int, sp_size: int, rank: int):
        torch.manual_seed(11)
        ref_projs = [
            nn.Sequential(
                nn.SiLU(), nn.Linear(32, 96, dtype=torch.bfloat16)
            ).requires_grad_(False)
            for _ in range(layers)
        ]
        torch.manual_seed(11)
        projs = [
            nn.Sequential(
                nn.SiLU(), nn.Linear(32, 96, dtype=torch.bfloat16)
            ).requires_grad_(False)
            for _ in range(layers)
        ]

        def emulated_gather_for(x):
            _, _, per_rank = sp_adaln_shard.block_range(layers, sp_size, 0)
            shares = []
            for r in range(sp_size):
                f, e, _ = sp_adaln_shard.block_range(layers, sp_size, r)
                loc = (
                    torch.stack([p(x) for p in ref_projs[f:e]])
                    if e > f
                    else torch.zeros((0, x.shape[0], 96), dtype=torch.bfloat16)
                )
                shares.append(sp_adaln_shard.pad_share(loc, per_rank))
            full = torch.cat(shares, dim=0)

            def gather(local, out=None, *, group=None):
                return full.clone() if out is None else out.copy_(full)

            return gather

        fake_group = SimpleNamespace(world_size=sp_size, rank_in_group=rank)
        with use_sequence_parallel_group(fake_group):
            shard = sp_adaln_shard.shard_adaln_projections(projs, label="Generic DiT")
        owned = projs[shard.first : shard.end]
        step_x = torch.randn(3, 32, dtype=torch.bfloat16)
        with patch.object(sp_adaln_shard, "all_gather_sp", emulated_gather_for(step_x)):
            got = sp_adaln_shard.sharded_projection(
                owned,
                step_x,
                shard=shard,
                empty_shape=(step_x.shape[0], 96),
                dtype=torch.bfloat16,
            )
        want = torch.stack([p(step_x) for p in ref_projs])
        self.assertTrue(
            _tensors_bit_equal(got, want),
            f"generic DiT mismatch for layers={layers}, sp_size={sp_size}, rank={rank}",
        )

    def test_generic_dit_block_sharding_and_zero_block_rank(self):
        """Verify sp_adaln_shard works on non-H3 per-block Sequential AdaLN modules."""
        _init_single_rank()
        self._check_generic_dit_case(layers=8, sp_size=4, rank=1)
        self._check_generic_dit_case(layers=6, sp_size=4, rank=3)

    def test_h3_eligibility_lora_and_weight_update_guards(self):
        _init_single_rank()
        h3_patches.install()
        model = _block_model(_arch(4), seed=5)
        fake_sp = SimpleNamespace(world_size=4, rank_in_group=0)

        with (
            use_sequence_parallel_group(fake_sp),
            patch(
                "sglang.multimodal_gen.runtime.platforms.current_platform.is_tpu",
                return_value=True,
            ),
        ):
            # Env flag off -> inactive.
            with patch.dict(os.environ, {"SGLANG_TPU_OPT_SHARD_ADALN": "0"}):
                self.assertFalse(h3_patches._should_shard_h3_adaln(model))
            # Megakernel enabled -> inactive (megakernel owns sharding).
            with patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_OPT_SHARD_ADALN": "1",
                    "SGLANG_TPU_ENABLE_H3_MEGAKERNEL": "1",
                },
            ):
                self.assertFalse(h3_patches._should_shard_h3_adaln(model))
            # Active, but CPU-resident weights rejected on TPU.
            with patch.dict(
                os.environ,
                {
                    "SGLANG_TPU_OPT_SHARD_ADALN": "1",
                    "SGLANG_TPU_ENABLE_H3_MEGAKERNEL": "0",
                },
            ):
                self.assertTrue(h3_patches._should_shard_h3_adaln(model))
                reason = h3_patches._h3_adaln_unsupported_reason(model)
                self.assertIn("resident device tensors", reason)

        # Once sharded: non-adaln LoRA allowed; adaln LoRA and weight updates refused.
        model.__dict__[h3_patches._SP_ADALN_STATE] = h3_patches._H3AdalnShardState(
            shard=sp_adaln_shard.SPBlockShard(layers=4, first=0, end=1, per_rank=1),
            owned_projs=(model.blocks[0].adaln_proj,),
            out_features=model.arch.adaln_out_features,
            dtype=torch.bfloat16,
        )
        self.assertTrue(model._can_batch_block_adaln())
        model.validate_lora_layers(["blocks.0.attn.qkv_proj", "blocks.1.mlp.fc1"])
        with self.assertRaises(ValueError):
            model.validate_lora_layers(["blocks.0.adaln_proj.linear"])
        with self.assertRaises(ValueError):
            model.validate_weight_update_source(weights_path="/tmp/ckpt")

    def test_block_forward_patch_slices_tensor_table_and_preserves_tuple(self):
        """Patched MiniMaxH3DiTBlock.forward handles both TPU tables and Cache-DiT."""
        _init_single_rank()
        h3_patches.install()
        arch = _arch(4)
        model = _block_model(arch, seed=13)
        adaln_in = _adaln_input(arch, timesteps=2, seed=17)
        with torch.no_grad():
            raw_table = torch.stack(
                [b.adaln_proj.project_local(adaln_in) for b in model.blocks]
            )
            tuple_params = tuple(
                b.adaln_proj.split_output(row)
                for b, row in zip(model.blocks, raw_table, strict=True)
            )
        for block in model.blocks:
            block.register_buffer(
                h3_patches._ADALN_LAYER_INDEX_BUF,
                torch.tensor([block.layer_index], dtype=torch.int32),
                persistent=False,
            )

        captured: list[tuple[int, tuple[torch.Tensor, ...] | None, object]] = []

        def fake_forward(self, x, *, adaln_params=None, block_adaln_params=None, **_):
            captured.append((self.layer_index, adaln_params, block_adaln_params))
            return x

        wrapped_forward = h3_patches._wrap_block_forward(fake_forward)
        dummy_x = torch.zeros(2, arch.hidden_size, dtype=torch.bfloat16)

        # Reverse order mirrors Cache-DiT forwarding shared kwargs where outer
        # index differs from block.layer_index.
        for block in reversed(model.blocks):
            wrapped_forward(block, dummy_x, block_adaln_params=raw_table)
        self.assertEqual(len(captured), len(model.blocks))
        for layer_idx, got_params, got_block_params in captured:
            self.assertIsNone(got_block_params)
            self.assertIsNotNone(got_params)
            for got, want in zip(got_params, tuple_params[layer_idx], strict=True):
                self.assertTrue(
                    _tensors_bit_equal(got, want),
                    f"layer {layer_idx} table slice mismatch",
                )

        # Standard tuple block_adaln_params passes through untouched.
        captured.clear()
        wrapped_forward(model.blocks[2], dummy_x, block_adaln_params=tuple_params)
        self.assertEqual(len(captured), 1)
        self.assertIsNone(captured[0][1])
        self.assertIs(captured[0][2], tuple_params)


class TestSPAdalnShardMultiProcess(CustomTestCase):
    def test_4_ranks_bit_exact_50_blocks_and_zero_block_rank(self):
        cases = [
            {
                "name": "h3_50_bf16",
                "layers": 50,
                "curve": False,
                "timesteps": 2,
                "seed": 10,
            },
            {
                "name": "zero_rank_6_bf16",
                "layers": 6,
                "curve": False,
                "timesteps": 3,
                "seed": 20,
            },
            {
                "name": "curve_4_fp32",
                "layers": 4,
                "curve": True,
                "timesteps": 2,
                "seed": 30,
            },
        ]
        per_rank = _run_multiprocess(4, "_mp_bit_exact_cases", cases)
        for rank, records in enumerate(per_rank):
            for rec in records:
                self.assertTrue(
                    rec["enabled"], f"rank {rank} {rec['name']} not enabled"
                )
                self.assertTrue(
                    rec["freed_all"], f"rank {rank} {rec['name']} did not free"
                )
                self.assertTrue(
                    rec["storages_dropped"],
                    f"rank {rank} {rec['name']} retained unowned storage",
                )
                self.assertTrue(
                    rec["bit_exact"], f"rank {rank} {rec['name']} not bit-exact"
                )

    def test_8_ranks_bit_exact_50_blocks(self):
        cases = [
            {
                "name": "h3_50_u8_bf16",
                "layers": 50,
                "curve": False,
                "timesteps": 2,
                "seed": 42,
            }
        ]
        per_rank = _run_multiprocess(8, "_mp_bit_exact_cases", cases)
        for rank, records in enumerate(per_rank):
            rec = records[0]
            self.assertTrue(rec["enabled"], f"rank {rank} not enabled")
            self.assertTrue(
                rec["freed_all"], f"rank {rank} did not free unowned params"
            )
            self.assertTrue(rec["bit_exact"], f"rank {rank} not bit-exact on 8 ranks")
        self.assertEqual(
            [(r[0]["first"], r[0]["end"]) for r in per_rank],
            [
                (0, 7),
                (7, 14),
                (14, 21),
                (21, 28),
                (28, 35),
                (35, 42),
                (42, 49),
                (49, 50),
            ],
        )


if __name__ == "__main__":
    unittest.main()
