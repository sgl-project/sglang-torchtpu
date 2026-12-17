# SPDX-License-Identifier: Apache-2.0
"""Wave-9 tests for A1 chunk-major permutation optimizations (0-ULP exact).

Verifies:
1. AST + compile + recursive symtable unbound-globals check (`TOTAL_UNBOUND_GLOBALS=0`)
   and zero added bare `os.environ`/`os.getenv` across changed files.
2. `stream.index_select(0, rank_slice(perm_cm, 0, tp, rank))` is bit-exact (`0-ULP`)
   with `rank_slice(stream.index_select(0, perm_cm), 0, tp, rank)` across TP=8/16.
3. Skipping redundant `positions` permute + `rope` inverse permute when using
   `sharded_rope_gather_128` (`rope_op is not None`) produces bit-exact (`0-ULP`)
   `cos`/`sin` tables and causal chunk slices `[tp, c_k, 128]` vs the permuted path.
"""

from __future__ import annotations

import ast
import builtins as _builtins
import pathlib
import symtable
import unittest

import jax
import jax.numpy as jnp
from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
import numpy as np
import torch


_REPO_ROOT = pathlib.Path(__file__).resolve().parents[5]


class TestMuseW9A1CmPermOpt(unittest.TestCase):
    def test_ast_symtable_and_no_bare_env(self) -> None:
        rel = "sglang_tpu/muse_prefill_kernels/integration.py"
        path = _REPO_ROOT / rel
        src = path.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(path))
        compile(src, str(path), "exec")
        top = symtable.symtable(src, str(path), "exec")
        mod_syms = {
            s.get_name()
            for s in top.get_symbols()
            if s.is_assigned() or s.is_imported() or s.is_global()
        }
        builtins = set(dir(_builtins))
        total_unbound = 0

        def _walk(tbl: symtable.SymbolTable) -> None:
            nonlocal total_unbound
            for sym in tbl.get_symbols():
                if (
                    sym.is_global()
                    and not sym.is_assigned()
                    and not sym.is_imported()
                    and sym.get_name() not in mod_syms
                    and sym.get_name() not in builtins
                ):
                    total_unbound += 1
            for child in tbl.get_children():
                _walk(child)

        _walk(top)
        self.assertEqual(total_unbound, 0)

        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "os"
                and node.attr in ("environ", "getenv")
            ):
                self.fail(f"Bare os.{node.attr} at {rel}:{node.lineno}")

    def test_rank_slice_perm_cm_0ulp(self) -> None:
        from sglang_tpu.muse_prefill_kernels.causal_chunk_stream import (
            to_chunk_major_perm,
        )
        from sglang_tpu.rank_local import rank_slice

        rng = np.random.default_rng(20261217)
        for tp_size, chunks in (
            (8, (256, 384, 384)),
            (8, (768, 768, 768, 768)),
            (16, (128, 256, 128)),
        ):
            t_total = tp_size * sum(chunks)
            stream = torch.from_numpy(
                rng.standard_normal((t_total, 64)).astype(np.float32)
            ).to(torch.bfloat16)
            perm_cm = torch.tensor(
                to_chunk_major_perm(tp_size, chunks), dtype=torch.long
            )
            full_cm = stream.index_select(0, perm_cm)
            for tp_rank in range(tp_size):
                ref = rank_slice(full_cm, 0, tp_size, tp_rank)
                perm_rank = rank_slice(perm_cm, 0, tp_size, tp_rank)
                got = stream.index_select(0, perm_rank)
                self.assertEqual(got.shape, ref.shape)
                self.assertEqual(
                    int(torch.sum(got.view(torch.uint16) != ref.view(torch.uint16))),
                    0,
                )

    def test_rope_op_skip_cm_perm_0ulp(self) -> None:
        from sglang_tpu.muse_prefill_kernels.attn_kernels import entry_exit
        from sglang_tpu.muse_prefill_kernels.causal_chunk_stream import (
            from_chunk_major_perm,
            to_chunk_major_perm,
        )

        devs = jax.devices("cpu")
        self.assertGreaterEqual(len(devs), 8)
        mesh = Mesh(np.array(devs[:8]), ("model",))
        rng = np.random.default_rng(20261218)
        max_pos = 4096
        cs_table = rng.standard_normal((max_pos, 128)).astype(np.float32)
        cs_tiled = np.tile(cs_table, (8, 1))
        cs_sh = jax.make_array_from_callback(
            cs_tiled.shape,
            NamedSharding(mesh, P("model")),
            lambda idx: jnp.asarray(cs_tiled[idx], jnp.float32),
        )

        rope_fn = jax.jit(
            jax.shard_map(
                lambda pos, tbl: entry_exit.sharded_rope_gather_128(
                    pos, tbl, tp_axis="model", tp_size=8, pos_pre_sliced=True
                ),
                mesh=mesh,
                in_specs=(P("model"), P("model")),
                out_specs=(P("model"), P("model")),
                check_vma=False,
            )
        )

        for chunks in ((64, 128, 64), (128, 192, 192)):
            t_total = 8 * sum(chunks)
            pos_np = rng.integers(0, max_pos, size=(t_total,), dtype=np.int32)
            perm_cm = np.asarray(to_chunk_major_perm(8, chunks), dtype=np.int64)
            inv_cm = np.asarray(from_chunk_major_perm(8, chunks), dtype=np.int64)

            pos_perm_sh = jax.make_array_from_callback(
                pos_np.shape,
                NamedSharding(mesh, P("model")),
                lambda idx, arr=pos_np[perm_cm]: jnp.asarray(arr[idx], jnp.int32),
            )
            pos_direct_sh = jax.make_array_from_callback(
                pos_np.shape,
                NamedSharding(mesh, P("model")),
                lambda idx, arr=pos_np: jnp.asarray(arr[idx], jnp.int32),
            )
            cos_p, sin_p = rope_fn(pos_perm_sh, cs_sh)
            got_cos_j, got_sin_j = rope_fn(pos_direct_sh, cs_sh)
            for rank in range(8):
                ref_cos = np.asarray(cos_p.addressable_data(rank))[inv_cm]
                ref_sin = np.asarray(sin_p.addressable_data(rank))[inv_cm]
                got_cos = np.asarray(got_cos_j.addressable_data(rank))
                got_sin = np.asarray(got_sin_j.addressable_data(rank))

                self.assertEqual(
                    int(np.sum(got_cos.view(np.uint32) != ref_cos.view(np.uint32))),
                    0,
                )
                self.assertEqual(
                    int(np.sum(got_sin.view(np.uint32) != ref_sin.view(np.uint32))),
                    0,
                )

                t_off = 0
                for c_k in chunks:
                    c_tok = 8 * c_k
                    self.assertTrue(
                        np.array_equal(
                            got_cos[t_off : t_off + c_tok].view(np.uint32),
                            ref_cos[t_off : t_off + c_tok].view(np.uint32),
                        )
                    )
                    t_off += c_tok


if __name__ == "__main__":
    unittest.main()
