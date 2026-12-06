"""Kimi-K3.1 on the K3 programs: the DSA indexer in the model config, its
weight families in the kernels' per-rank layout, and the pre-shard shapes."""

import json
import os
import tempfile
import unittest
from pathlib import Path

import numpy as np

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.k3_programs.kimi_k3.kernels import Config, load

# Needs jax and torch_tpu, which the CPU runners do not install; the TPU unit
# stage's time budget is spent, so test_k3_programs_nightly.py runs it in the
# TPU nightly.
register_tpu_ci(
    est_time=120,
    suite="nightly-tpu-4-v7",
    nightly=True,
    disabled="runs in the TPU nightly through test_k3_programs_nightly.py",
)

# The classes marked kernel_test run whole kernels in Pallas interpret mode on
# host devices, minutes to tens of minutes each and hours in all: they run with
# K3_KERNEL_TESTS=1 (python3 test_k3_program_k31.py), not in CI.
kernel_test = unittest.skipUnless(
    os.environ.get("K3_KERNEL_TESTS") == "1",
    "Pallas interpret mode, minutes: set K3_KERNEL_TESTS=1",
)

FULL = [4 * i for i in range(1, 24)] + [93]  # 1-based, as the HF config
DSA = {
    "dsa_layers": FULL,
    "index_topk": 2048,
    "index_head_dim": 128,
    "index_num_heads": 32,
    "index_rope_dim": 0,
    "index_k_norm_type": "layernorm",
    "index_topk_freq": 1,
    "index_skip_topk_offset": 1,
}


def _text_config(dsa=None):
    c = {
        "mla_use_nope": True,
        "mla_use_output_gate": True,
        "latent_moe_use_norm": True,
        "moe_renormalize": True,
        "moe_router_activation_func": "sigmoid",
        "hidden_act": "situ",
        "first_k_dense_replace": 1,
        "moe_layer_freq": 1,
        "num_expert_group": 1,
        "routed_scaling_factor": 1.0,
        "hidden_size": 7168,
        "routed_expert_hidden_size": 3584,
        "moe_intermediate_size": 3072,
        "num_shared_experts": 2,
        "intermediate_size": 33792,
        "num_experts": 896,
        "num_experts_per_token": 16,
        "num_hidden_layers": 93,
        "num_attention_heads": 96,
        "q_lora_rank": 1536,
        "kv_lora_rank": 512,
        "qk_rope_head_dim": 64,
        "vocab_size": 163840,
        "attn_res_block_size": 12,
        "rms_norm_eps": 1e-5,
        "activation_situ_beta": 4.0,
        "activation_situ_linear_beta": 25.0,
        "linear_attn_config": {
            "full_attn_layers": FULL,
            "head_dim": 128,
            "short_conv_kernel_size": 4,
            "gate_lower_bound": -5.0,
            "use_full_rank_gate": True,
        },
    }
    if dsa is not None:
        c["dsa_config"] = dsa
    return {"text_config": c}


def _config(dsa=None):
    with tempfile.TemporaryDirectory() as directory:
        (Path(directory) / "config.json").write_text(json.dumps(_text_config(dsa)))
        return Config.from_checkpoint(directory)


class TestK31Config(CustomTestCase):
    def test_k3_has_no_indexer_and_k31_has_its_dsa(self):
        k3 = _config()
        self.assertEqual(k3, Config())
        self.assertFalse(k3.dsa)
        k31 = _config(DSA)
        self.assertTrue(k31.dsa)
        self.assertEqual(
            (k31.index_topk, k31.index_heads, k31.index_dim), (2048, 32, 128)
        )
        self.assertEqual(k31.without_dsa(), Config())

    def test_unsupported_dsa_settings_are_refused(self):
        for name, value in (
            ("index_rope_dim", 64),
            ("index_topk_freq", 2),
            ("dsa_layers", FULL[:-1]),
        ):
            with self.subTest(name=name), self.assertRaises(ValueError):
                _config(dict(DSA, **{name: value}))


class _Checkpoint(load.Checkpoint):
    """``load.Checkpoint`` over in-memory tensors (no shard files)."""

    def __init__(self, tensors, config):
        self.tensors, self.config = tensors, config

    def read(self, key, selection=None):
        value = self.tensors[key]
        return value if selection is None else value[selection]


class TestIndexerFamilies(CustomTestCase):
    def setUp(self):
        rng = np.random.default_rng(0)
        base = f"{load.PREFIX}layers.3.self_attn.indexer."
        self.raw = {
            "wq_b": rng.standard_normal((32 * 128, 1536)).astype(np.float32),
            "wk": rng.standard_normal((128, 7168)).astype(np.float32),
            "weights_proj": rng.standard_normal((32, 7168)).astype(np.float32),
            "k_norm.weight": rng.standard_normal(128).astype(np.float32),
            "k_norm.bias": rng.standard_normal(128).astype(np.float32),
        }
        tensors = {
            base + (k if k.startswith("k_norm") else k + ".weight"): v
            for k, v in self.raw.items()
        }
        self.ckpt = _Checkpoint(tensors, _config(DSA))

    def test_rank_layouts(self):
        for rank in (0, 5, 31):
            with self.subTest(rank=rank):
                wqb = self.ckpt.dense("d_wqb", 3, rank)
                np.testing.assert_array_equal(
                    wqb, self.raw["wq_b"][rank * 128 : (rank + 1) * 128].T
                )
                np.testing.assert_array_equal(
                    self.ckpt.dense("d_wk", 3, rank), self.raw["wk"].T
                )
                proj = self.ckpt.dense("d_wproj", 3, rank)
                self.assertEqual(proj.shape, (7168, 128))
                np.testing.assert_array_equal(proj[:, :32], self.raw["weights_proj"].T)
                self.assertFalse(proj[:, 32:].any())
                norm = self.ckpt.dense("d_knorm", 3, rank).astype(np.float32)
                np.testing.assert_allclose(
                    norm[0], self.raw["k_norm.weight"], rtol=1e-2
                )
                np.testing.assert_allclose(norm[1], self.raw["k_norm.bias"], rtol=1e-2)

    def test_shapes_and_layers(self):
        shapes = load.selected_local_shapes(93, 7168, dsa=True)
        self.assertEqual(shapes["d_wqb"], (24, 1536, 128))
        self.assertEqual(shapes["d_knorm"], (24, 2, 128))
        self.assertNotIn("d_wqb", load.selected_local_shapes(93, 7168))
        layers = load._family_layers(self.ckpt.config, "d_wk", 93)
        self.assertEqual(layers, list(self.ckpt.config.full_attention))
        # Every pre-shard family comes from the checkpoint (the decode's d_wks /
        # d_wpt are derived at load: rank_loader.decode_indexer_families).
        names = [n for n in shapes if n.startswith("d_")]
        self.assertEqual(sorted(names), ["d_knorm", "d_wk", "d_wproj", "d_wqb"])
        for name in names:
            value = self.ckpt.dense(name, 3, 0)
            self.assertEqual(tuple(value.shape), shapes[name][1:])


class TestDsaReference(CustomTestCase):
    """The host reference of the DSA selection, including the distributed
    exact top-k the DCP kernels implement."""

    def test_quantization_and_scores(self):
        from sglang_tpu.k3_programs.kimi_k3 import dsa

        rng = np.random.default_rng(1)
        x = rng.standard_normal((4, 128)).astype(np.float32) * 3
        q8, exp = dsa.quantize_fp8(x)
        self.assertTrue(np.all(np.abs(q8) <= 448))
        np.testing.assert_allclose(q8 * np.exp2(exp), x, rtol=0.07, atol=1e-6)
        q, w = dsa.index_query(rng.standard_normal(32 * 128), rng.standard_normal(32))
        keys, kexp = dsa.quantize_fp8(rng.standard_normal((50, 128)))
        s = dsa.scores(q, w, keys, kexp)
        ref = np.array(
            [
                sum(max(float(keys[n] @ q[h]), 0.0) * w[h] for h in range(32))
                * 2.0 ** kexp[n, 0]
                for n in range(50)
            ]
        )
        np.testing.assert_allclose(s, ref, rtol=1e-4)

    def test_distributed_topk_matches_the_global_selection(self):
        from sglang_tpu.k3_programs.kimi_k3 import dsa

        rng = np.random.default_rng(2)
        cases = [
            ("random", lambda n: rng.standard_normal(n)),
            ("zeros", lambda n: np.where(rng.random(n) < 0.7, 0.0, rng.random(n))),
            ("negative", lambda n: -np.abs(rng.standard_normal(n))),
            ("ties", lambda n: rng.integers(0, 5, n).astype(np.float64)),
        ]
        for name, make in cases:
            for total, topk in ((1500, 2048), (9000, 2048), (40000, 2048), (3000, 64)):
                with self.subTest(case=name, total=total, topk=topk):
                    s = make(total).astype(np.float32)
                    keys = dsa.monotone_key(s)
                    positions = rng.permutation(total)
                    want = dsa.topk_mask(keys, positions, topk)
                    owner = positions // 512 % 32  # DCP32: 512-token chunks round robin
                    parts = [np.nonzero(owner == r)[0] for r in range(32)]
                    masks, rounds = dsa.distributed_topk(
                        [keys[i] for i in parts], [positions[i] for i in parts], topk
                    )
                    got = np.zeros(total, bool)
                    for idx, m in zip(parts, masks):
                        got[idx] = m
                    np.testing.assert_array_equal(got, want)
                    self.assertEqual(int(got.sum()), min(total, topk))
                    self.assertLessEqual(rounds, 7)  # 4 key digits + 3 position digits


class TestIndexPools(CustomTestCase):
    """Kimi-K3.1's DSA index-key pools beside the unified pools: one per MLA
    layer, rows aligned with the latent blocks, and in every list the P/D
    transfer and the host tier read."""

    def test_pools_transfer_and_layer_ids(self):
        from types import SimpleNamespace
        from unittest import mock

        import torch

        from sglang_tpu.hooks import k3_program as hooks
        from sglang_tpu.k3_programs import sglang_pools
        from sglang_tpu.k3_programs.kimi_k3.layout import KDA, MLA, NUM_LAYERS

        model = mock.patch(
            "sglang.srt.runtime_context.get_model",
            return_value=SimpleNamespace(kv_cache_dtype="fp8_e4m3"),
        )
        with model:
            state = sglang_pools.K3StatePool(size=4, mamba_layer_ids=KDA, device="cpu")
            kv = sglang_pools.K3UnifiedKVPool(
                size=6 * 16384,
                page_size=16384,
                dtype=torch.float8_e4m3fn,
                layer_num=len(MLA),
                device="cpu",
                index_head_dim=128,
            )
        self.assertEqual(len(kv.index_pools), len(MLA))
        self.assertEqual(
            tuple(kv.index_pools[0].shape), (kv.plan.num_blocks, 4 * 33, 4, 128)
        )
        self.assertEqual(kv.index_pools[0].dtype, torch.uint8)
        self.assertEqual(len(kv.raw_pools()), len(MLA) + 5 + len(MLA))
        ptrs, lens, items = kv.get_contiguous_buf_infos()
        ids = kv.get_kv_layer_ids()
        self.assertEqual(len(ptrs), len(ids))
        self.assertEqual(set(items[-len(MLA) :]), {4 * 33 * 4 * 128})
        self.assertEqual(
            ids[-len(MLA) :], list(range(NUM_LAYERS + 5, NUM_LAYERS + 5 + len(MLA)))
        )
        self.assertEqual(len(set(ids)), len(ids))
        del hooks, state


@kernel_test
class TestVerifyFusedTail(CustomTestCase):
    """``paged.commit_verify_tail`` (Pallas interpret mode): from the
    decoder's BF16 new-key handoff it writes the pools, index pools and KDA
    banks of the XLA commits -- the XLA latent rows and FP8 convert into
    ``_commit_dsa_rows_fused``, and the
    selected post-states copied in row order (``_commit_kda_states``) --
    for a verify's runs on their owners and on other ranks, two sequences
    and repeated null-slot targets."""

    def _tail(self, positions, tables, members, targets, sources, heads=3, layers=3):
        import functools
        from unittest import mock

        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu

        from sglang_tpu.k3_programs.kimi_k3.kernels import mla_dcp, paged
        from sglang_tpu.k3_programs.kimi_k3.layout import (
            cache_layout,
            index_block_shape,
        )

        layout = cache_layout("fp8")
        blocks, slots = 6, 5
        batch = len(positions)
        rng = np.random.default_rng(batch + int(np.sum(positions)) % 991)
        pool_map = tuple(int(i) for i in rng.permutation(layers + 1)[:layers])
        lat = [
            rng.integers(0, 256, (blocks, *layout.block_shape), dtype=np.uint8)
            for _ in range(layers + 1)
        ]
        idx = [
            rng.integers(0, 256, (blocks, *index_block_shape(layout)), dtype=np.uint8)
            for _ in range(layers)
        ]
        # The handoff's three latent rows (finite, past FP8's range too) and
        # stale padding rows.
        handoff = jnp.asarray(
            rng.standard_normal((batch, layers, heads, 256)) * 100, jnp.bfloat16
        )
        records = jnp.asarray(rng.integers(0, 256, (batch, layers, 2, 128)), jnp.int32)
        conv_banks = jnp.asarray(
            rng.standard_normal((slots, 3, 2, 4, 128)), jnp.bfloat16
        )
        state_banks = jnp.asarray(rng.standard_normal((slots, 3, 2, 128)), jnp.float32)
        new_conv = jnp.asarray(rng.standard_normal((batch, 3, 2, 4, 128)), jnp.bfloat16)
        new_state = jnp.asarray(rng.standard_normal((batch, 3, 2, 128)), jnp.float32)
        targets_ = jnp.asarray(targets, jnp.int32)
        sources_ = jnp.asarray(sources, jnp.int32)
        f8 = jnp.float8_e4m3fn
        cast = lambda x: jax.lax.bitcast_convert_type(jnp.asarray(x), f8)
        raw = lambda x: np.asarray(
            jax.lax.bitcast_convert_type(x, np.uint8) if x.dtype == f8 else x
        )
        bits = lambda x: np.asarray(x).view(
            {2: np.uint16, 4: np.uint32}[np.asarray(x).dtype.itemsize]
        )
        tables_, positions_ = jnp.asarray(tables, jnp.int32), jnp.asarray(positions)
        interpret = functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams())
        want_conv, want_state = np.array(conv_banks), np.array(state_banks)
        for t, src in zip(targets, sources):  # row order
            want_conv[t], want_state[t] = (
                np.asarray(new_conv[src]),
                np.asarray(new_state[src]),
            )
        for member in members:
            with (
                mock.patch.object(mla_dcp, "owner_index", return_value=member),
                mock.patch.object(paged.pl, "pallas_call", interpret),
            ):
                pools = tuple(cast(x) for x in lat)
                index_pools = tuple(jnp.asarray(x) for x in idx)
                conv, state, *got = paged.commit_verify_tail(
                    conv_banks,
                    state_banks,
                    new_conv,
                    new_state,
                    targets_,
                    sources_,
                    pools,
                    index_pools,
                    handoff,
                    records,
                    tables_,
                    positions_,
                    pool_map,
                )
                old = paged._commit_dsa_rows_fused(
                    pools,
                    index_pools,
                    paged.latent_rows_from_handoff(handoff),
                    records,
                    tables_,
                    positions_,
                    pool_map,
                )
            self.assertEqual(len(got), len(old))
            changed = 0
            for g, o, base in zip(got, old, (*lat, *idx), strict=True):
                np.testing.assert_array_equal(raw(g), raw(o))
                changed += int(not np.array_equal(raw(o), base))
            np.testing.assert_array_equal(bits(conv), bits(want_conv))
            np.testing.assert_array_equal(bits(state), bits(want_state))
            yield member, changed

    @staticmethod
    def _interpretable():
        try:
            from jax.experimental.pallas import tpu as pltpu

            pltpu.InterpretParams()
        except (ImportError, AttributeError):
            return False
        return True

    def test_verify_runs_and_other_ranks(self):
        """One sequence's eight rows inside a sub-page and across a page (the
        next page's owner commits the rest); a rank owning none of them still
        commits the KDA row; repeated null-slot targets land in row order."""
        if not self._interpretable():
            self.skipTest("Pallas TPU interpret mode unavailable")
        tables = np.tile(np.array([[3, 1, 4, 2]], np.int32), (8, 1))
        for start, members, layers in (
            (29, (5,), 24),
            (29, (5, 9), 3),
            (508, (5, 6), 3),
        ):
            with self.subTest(start=start, layers=layers):
                positions = 512 * 37 + start + np.arange(8, dtype=np.int32)
                changed = dict(
                    self._tail(positions, tables, members, [3], [6], layers=layers)
                )
                self.assertGreater(changed[5], 0)  # the owner commits rows
                if 9 in changed:
                    self.assertEqual(changed[9], 0)  # another rank: none
        positions = np.tile(512 * 70 + 250 + np.arange(8, dtype=np.int32), 2)
        tables = np.repeat(np.array([[0, 0, 2, 0], [0, 0, 5, 0]], np.int32), 8, axis=0)
        list(self._tail(positions, tables, (6,), targets=[0, 0], sources=[7, 12]))
        list(
            self._tail(positions, tables, (6,), targets=[2, 4], sources=[3, 9], heads=8)
        )


class TestVerifyFusedTailOps(CustomTestCase):
    """The verify ops' fused-tail plumbing (Pallas interpret mode, three MLA
    layers): ``decode_paged``'s deferred latent commit goes to
    ``DecodeOps._finish_verify``, which commits it with the accepted KDA row
    into the op's pools (window centres untouched) -- the bytes of the XLA
    commits."""

    def test_finish_verify_commits_the_pending_rows(self):
        import functools
        from unittest import mock

        import jax
        import jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu

        if not hasattr(pltpu, "InterpretParams"):
            self.skipTest("Pallas TPU interpret mode unavailable")
        from sglang_tpu.k3_programs.kimi_k3 import decode_ops, sampling
        from sglang_tpu.k3_programs.kimi_k3.kernels import mla_dcp, paged
        from sglang_tpu.k3_programs.kimi_k3.layout import (
            cache_layout,
            index_block_shape,
        )

        layout, layers, blocks, rows = cache_layout("fp8"), 3, 4, 8
        rng = np.random.default_rng(7)
        pool_map = (2, 0, 3)
        f8 = jnp.float8_e4m3fn
        lat = tuple(
            jax.lax.bitcast_convert_type(
                jnp.asarray(
                    rng.integers(0, 256, (blocks, *layout.block_shape)), jnp.uint8
                ),
                f8,
            )
            for _ in range(layers + 1)
        )
        idx = tuple(
            jnp.asarray(
                rng.integers(0, 256, (blocks, *index_block_shape(layout))), jnp.uint8
            )
            for _ in range(layers)
        )
        centres = jnp.asarray(rng.integers(0, 99, (1, 5, layers, rows)), jnp.int32)
        handoff = jnp.asarray(
            rng.standard_normal((rows, layers, 3, 256)) * 9, jnp.bfloat16
        )
        records = jnp.asarray(rng.integers(0, 256, (rows, layers, 2, 128)), jnp.int32)
        positions = jnp.asarray(512 * 41 + 100 + np.arange(rows), jnp.int32)
        tables = jnp.tile(jnp.asarray([[0, 3, 0]], jnp.int32), (rows, 1))
        slot = 2
        slots = jnp.full((rows,), slot, jnp.int32)
        conv = jnp.asarray(rng.standard_normal((4, 3, 2, 4, 128)), jnp.bfloat16)
        state = jnp.asarray(rng.standard_normal((4, 3, 2, 128)), jnp.float32)
        new_conv = jnp.asarray(rng.standard_normal((rows, 3, 2, 4, 128)), jnp.bfloat16)
        new_state = jnp.asarray(rng.standard_normal((rows, 3, 2, 128)), jnp.float32)
        decisions = jnp.asarray([[5, 77]], jnp.int32)  # 5 accepted: post-state row 5

        ops = object.__new__(decode_ops.DecodeOps)
        ops.paged, ops.dsa_pools = paged, layers
        ops.unified_pools = [None] * (2 * layers + 1)
        ops.pool_map, ops.owner_table = pool_map, None

        interpret = functools.partial(pl.pallas_call, interpret=pltpu.InterpretParams())
        control = mock.Mock()
        raw = lambda x: np.asarray(
            jax.lax.bitcast_convert_type(x, np.uint8) if x.dtype == f8 else x
        )
        with (
            mock.patch.object(mla_dcp, "owner_index", return_value=41 % 32),
            mock.patch.object(paged.pl, "pallas_call", interpret),
            mock.patch.object(sampling, "verify_acceptance", return_value=decisions),
        ):
            got = ops._finish_verify(
                control,
                conv,
                state,
                new_conv,
                new_state,
                None,
                slots,
                positions,
                slots,
                None,
                jnp.zeros((1,), jnp.int32),
                None,
                True,
                pool=(*lat, *idx, centres),
                pending=(handoff, records, tables, positions),
            )
            want_pools = paged._commit_dsa_rows_fused(
                lat,
                idx,
                paged.latent_rows_from_handoff(handoff),
                records,
                tables,
                positions,
                pool_map,
            )
        out_decisions, out_conv, out_state, out_pool = got
        np.testing.assert_array_equal(np.asarray(out_decisions), np.asarray(decisions))
        self.assertEqual(len(out_pool), 2 * layers + 2)
        for g, w in zip(out_pool[:-1], want_pools, strict=True):
            np.testing.assert_array_equal(raw(g), raw(w))
        self.assertTrue(
            any(
                not np.array_equal(raw(g), raw(b))
                for g, b in zip(out_pool, (*lat, *idx))
            )
        )
        np.testing.assert_array_equal(np.asarray(out_pool[-1]), np.asarray(centres))
        want_conv, want_state = np.array(conv), np.array(state)
        want_conv[slot], want_state[slot] = (
            np.asarray(new_conv[5]),
            np.asarray(new_state[5]),
        )
        np.testing.assert_array_equal(
            np.asarray(out_conv).view(np.uint16), want_conv.view(np.uint16)
        )
        np.testing.assert_array_equal(
            np.asarray(out_state).view(np.uint32), want_state.view(np.uint32)
        )


class TestManyOperandOps(CustomTestCase):
    """Kimi-K3.1's decode steps take more operands than a torch op schema holds (64):
    neighbouring operands with one spec and donation become one ``Tensor[]`` argument."""

    SCRIPT = r"""
import os
os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=4"
import jax, numpy as np, torch
from jax.sharding import Mesh, PartitionSpec as P
from sglang_tpu.k3_programs import bridge

mesh = Mesh(np.array(jax.devices("cpu")[:4]), ("x",))
W, POOLS = 40, 50
def body(*args):
    acc = sum(a.sum() for a in args[:W])
    return (args[-1] + acc, *(p + 1 for p in args[W:W + POOLS]))
in_specs = (P("x"),) * (W + POOLS) + (P(),)
donated = tuple(range(W, W + POOLS))
op = bridge.register_op("pallas::k31_runs_check", mesh, body, in_specs,
                        (P(),) + (P("x"),) * POOLS, donate_argnums=donated)
assert op.runs == [(0, W), (W, W + POOLS), (W + POOLS, W + POOLS + 1)], op.runs
assert str(op.op._schema).startswith("(Tensor[] a0, Tensor[] a1, Tensor a2)"), op.op._schema
init = op._init_fn
assert init.donate_argnums in ([1], (1,)), init.donate_argnums
flat = [torch.zeros(2, 8)] * W + [torch.zeros(3, 8)] * POOLS + [torch.zeros(5)]
grouped = [flat[s] if e - s == 1 else list(flat[s:e]) for s, e in op.runs]
args, kwargs = init._get_jax_placeholders(*init._normalize_invocation_args(grouped, {}))
with jax._src.config.export_ignore_forward_compatibility(True):
    lowered = init.exported(*args, **kwargs)
assert len(lowered.in_avals) == W + POOLS + 1 and lowered.in_avals[0].shape == (8, 8)
assert len(lowered.out_avals) == POOLS + 1 and lowered.out_avals[1].shape == (12, 8)
small = bridge.register_op("pallas::k31_runs_small", mesh, lambda a, b: (a + b,),
                           (P("x"), P("x")), (P("x"),))
assert not isinstance(small, bridge._RunOp)
print("OK")
"""

    def test_operand_runs(self):
        from jax.sharding import PartitionSpec as P

        from sglang_tpu.k3_programs import bridge

        specs = (P("x"),) * 3 + (P(),)
        self.assertEqual(
            bridge._operand_runs(specs, (1,)), [(0, 1), (1, 2), (2, 3), (3, 4)]
        )
        many = (P("x"),) * 70 + (P(),)
        self.assertEqual(
            bridge._operand_runs(many, tuple(range(40, 70))),
            [(0, 40), (40, 70), (70, 71)],
        )

    def test_registers_and_traces_with_flat_operands(self):
        import os
        import subprocess
        import sys

        env = dict(
            os.environ, PYTHONPATH=os.pathsep.join(sys.path), JAX_PLATFORMS="cpu"
        )
        result = subprocess.run(
            [sys.executable, "-c", self.SCRIPT],
            capture_output=True,
            text=True,
            env=env,
            timeout=600,
        )
        self.assertIn(
            "OK", result.stdout, result.stdout[-2000:] + result.stderr[-3000:]
        )


@kernel_test
class TestVerifyGreedyKernel(CustomTestCase):
    """``token_kernels.greedy_decisions`` in Pallas interpret mode on four host
    devices (race detection on): ``sampling.verify_acceptance`` runs the
    kernel and returns the same decisions on every rank -- greedy steps
    through ``lax.cond``, verify mode 0, synthetic rates and mixed sampled /
    greedy requests, 1x8, 2x8 and 3x4 rows -- on logits with ties of the
    maximum within and across shards, maxima of -0.0 and +0.0, rows of -inf,
    +inf at shard edges and NaNs (the maximum; the first one wins), and drafts
    matching their targets for 0 to all rows; the greedy rows' decisions are
    numpy's first maxima. The kernel alone gives the XLA expression's
    decisions (``jnp.argmax`` + ``all_gather``) bit for bit, including the
    ``take_along_axis`` fill for forced counts past the rows."""

    SCRIPT = """
        import os
        N = 4
        os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={N}"
        os.environ["JAX_PLATFORMS"] = "cpu"
        import numpy as np, jax, jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax._src.pallas.mosaic.interpret import interpret_pallas_call as interpreter
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.k3_programs.kimi_k3 import sampling
        from sglang_tpu.k3_programs.kimi_k3.kernels import token_kernels

        called = []
        stock = pl.pallas_call

        def interpret(*a, **k):
            called.append(k.get("name"))
            return stock(*a, **{"interpret": pltpu.InterpretParams(detect_races=True), **k})

        token_kernels.pl.pallas_call = interpret
        mesh = Mesh(np.asarray(jax.devices()), ("tp",))
        W = 128
        V = N * W
        NAN, INF, ZERO = np.float32(np.nan), np.float32(np.inf), np.float32(0.0)
        compiled = {}

        def decide(logits, tokens, modes, temperature, rates):
            R, rows = tokens.shape
            traced = (R, rows, rates) not in compiled
            if traced:
                def body(logits, tokens, positions, modes, t, p, k, s):
                    return sampling.verify_acceptance(logits[0], tokens, positions, modes, (t, p, k, s),
                                                      synthetic_rates=rates, single=R == 1)[None]
                compiled[R, rows, rates] = jax.jit(jax.shard_map(
                    body, mesh=mesh, in_specs=(P("tp"),) + (P(),) * 7, out_specs=P("tp"), check_vma=False))
                called.clear()
            shards = np.ascontiguousarray(logits.reshape(R * rows, N, W).transpose(1, 0, 2))
            args = (shards, tokens, np.arange(R, dtype=np.int32) * 97 + 5, modes, temperature,
                    np.full(R, 0.9, np.float32), np.zeros(R, np.int32), np.arange(R, dtype=np.int32) + 11)
            out = np.asarray(compiled[R, rows, rates](*map(jnp.asarray, args)))
            if traced:  # the op runs the kernel
                assert "kimi_greedy_decisions" in called, called
            return out

        def first_max(row):  # NaN is the maximum and the first one wins, as jnp.argmax
            nan = np.flatnonzero(np.isnan(row))
            return int(nan[0]) if nan.size else int(np.argmax(row))

        rng = np.random.default_rng(0)
        ids = np.arange(V)

        def adversarial(T, ordered=False):
            x = rng.integers(-4, 3, (T, V)).astype(np.float32)  # ties of the maximum
            low = lambda r: -np.abs(r) - 1
            kinds = [
                lambda r: r,
                lambda r: np.where(r == r.max(), r, r - 9),
                lambda r: np.full_like(r, -INF),  # all -inf: id 0
                lambda r: np.where(ids % W == W - 1, -ZERO, low(r)),  # -0.0 maxima on every rank
                lambda r: np.where(ids == 2 * W + 5, ZERO, np.where(ids == W + 9, -ZERO, low(r))),
                lambda r: np.where(ids == 2 * W + 5, -ZERO, np.where(ids == W + 9, ZERO, low(r))),
                lambda r: np.where(ids == W + 3, -ZERO, np.where(ids == W + 7, ZERO, low(r))),
                lambda r: np.where(np.isin(ids, [W - 1, W, 3 * W]), INF, r),  # +inf at shard edges
                lambda r: np.where(ids == V - 1, NAN, r),  # one NaN, the last id
                lambda r: np.where(np.isin(ids, [2 * W + 7, W + 100, V - 1]), NAN, np.where(ids == 0, INF, r)),
                lambda r: np.where(ids % 3 == 1, NAN, r),
                lambda r: np.where(ids == W, NAN, r),  # a NaN at a shard's first id
                lambda r: rng.standard_normal(V).astype(np.float32) * 10,
            ]
            pick = (lambda t: t) if ordered else (lambda t: t + int(rng.integers(len(kinds))))
            return np.stack([kinds[pick(t) % len(kinds)](x[t]) for t in range(T)]).astype(np.float32)

        for R, rows in ((1, 8), (2, 8), (3, 4)):
            T = R * rows
            rates = (0.9, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1)[: rows - 1]
            for trial in range(3):
                logits = adversarial(T)
                targets = np.array([first_max(logits[t]) for t in range(T)]).reshape(R, rows)
                tokens = rng.integers(0, V, (R, rows)).astype(np.int32)
                for r in range(R):  # request r's drafts match their targets for k leading rows
                    k = (r + trial * 3) % rows
                    tokens[r, 1 : k + 1] = targets[r, :k]
                    if k + 1 < rows and tokens[r, k + 1] == targets[r, k]:
                        tokens[r, k + 1] = (targets[r, k] + 1) % V
                for modes, temperature, synthetic in (
                    (np.ones(R, np.int32), np.zeros(R, np.float32), None),  # greedy: lax.cond
                    ((np.arange(R) % 2).astype(np.int32), np.zeros(R, np.float32), None),  # mode 0
                    (np.ones(R, np.int32), np.zeros(R, np.float32), rates),  # synthetic: no cond
                    (np.ones(R, np.int32), np.where(np.arange(R) % 2, 0.8, 0.0).astype(np.float32), None),
                ):
                    if temperature.any() and np.isnan(logits).any():
                        continue  # sampled rows of NaN logits
                    got = decide(logits, tokens, modes, temperature, synthetic)
                    assert all(np.array_equal(got[0], got[r]) for r in range(N))
                    for r in np.flatnonzero((temperature == 0) & (modes == 1) & (synthetic is None)):
                        miss = np.flatnonzero(tokens[r, 1:] != targets[r, :-1])
                        count = int(miss[0]) if miss.size else rows - 1
                        assert got[0][r].tolist() == [count, targets[r, count]], (r, got[0][r], count)

        def xla(logits, tokens, forced):  # verify_acceptance's greedy expression
            R, rows = tokens.shape
            targets = sampling.greedy(logits).reshape(R, rows)
            match = tokens[:, 1:] == targets[:, :-1]
            first = jnp.min(jnp.where(match, rows - 1, jnp.arange(rows - 1)), axis=1)
            count = jnp.where(forced >= 0, forced, first)
            return jnp.stack((count, jnp.take_along_axis(targets, count[:, None], axis=1)[:, 0]), axis=1)

        # Every row's target (every kind of row) through the bonus of a forced count, and
        # counts past the rows.
        R, rows = 4, 8
        logits = adversarial(R * rows, ordered=True)
        shards = jnp.asarray(np.ascontiguousarray(logits.reshape(R * rows, N, W).transpose(1, 0, 2)))
        tokens = jnp.asarray(rng.integers(0, V, (R, rows)).astype(np.int32))
        ops = [jax.jit(jax.shard_map(lambda l, t, c, fn=fn: fn(l[0], t, c)[None], mesh=mesh,
                                     in_specs=(P("tp"), P(), P()), out_specs=P("tp"), check_vma=False))
               for fn in (xla, token_kernels.greedy_decisions)]
        for k in range(rows + 1):
            forced = jnp.asarray(np.array([k, k, k + rows, -1], np.int32))
            want, got = (np.asarray(op(shards, tokens, forced)) for op in ops)
            assert np.array_equal(want, got), (k, want[0], got[0])
            if k < rows:
                assert got[0, 0, 1] == first_max(logits[k]) and got[0, 1, 1] == first_max(logits[rows + k])
            assert (got[:, 2, 1] == -2**31).all() and (k < rows or (got[:, :2, 1] == -2**31).all())
        assert not interpreter.races.races_found
        print("OK")
    """

    def test_kernel_decisions_match_the_xla_decisions(self):
        _run_script(self, self.SCRIPT)


class TestDraftDecides(CustomTestCase):
    """The ring draft decides: ``sampling.verify_acceptance(...,
    draft_decides=True)`` on four host devices leaves greedy requests'
    targets to the draft kernel -- ``(forced, -1)``: -1 counts but cold rows'
    0 and synthetic draws, which match the target-deciding counts --
    and returns sampled requests' decisions unchanged; the verify-and-draft
    op commits the draft's count and bonus (its vector's) through
    ``DecodeOps._verify_pending``."""

    SCRIPT = """
        import os
        N = 4
        os.environ["XLA_FLAGS"] = f"--xla_force_host_platform_device_count={N}"
        os.environ["JAX_PLATFORMS"] = "cpu"
        import numpy as np, jax, jax.numpy as jnp
        from jax.experimental import pallas as pl
        from jax.experimental.pallas import tpu as pltpu
        from jax.sharding import Mesh, PartitionSpec as P
        from sglang_tpu.k3_programs.kimi_k3 import sampling
        from sglang_tpu.k3_programs.kimi_k3.kernels import token_kernels

        stock = pl.pallas_call  # the greedy decisions kernel in interpret mode
        token_kernels.pl.pallas_call = lambda *a, **k: stock(
            *a, **{"interpret": pltpu.InterpretParams(), **k})
        mesh = Mesh(np.asarray(jax.devices()), ("tp",))
        W, rows = 128, 8
        rng = np.random.default_rng(4)

        def decide(logits, tokens, modes, temperature, rates, decides):
            def body(logits, tokens, positions, modes, t, p, k, s):
                return sampling.verify_acceptance(logits[0], tokens, positions, modes, (t, p, k, s),
                                                  synthetic_rates=rates, single=True,
                                                  draft_decides=decides)[None]
            f = jax.jit(jax.shard_map(body, mesh=mesh, in_specs=(P("tp"),) + (P(),) * 7, out_specs=P("tp"),
                                      check_vma=False))
            shards = np.ascontiguousarray(logits.reshape(rows, N, W).transpose(1, 0, 2))
            args = (shards, tokens, np.array([1234], np.int32), modes, temperature, np.full(1, 0.9, np.float32),
                    np.zeros(1, np.int32), np.array([77], np.int32))
            out = np.asarray(f(*map(jnp.asarray, args)))
            assert all((out[r] == out[0]).all() for r in range(N))
            return out[0]

        rates = (0.9, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1)
        for trial in range(4):
            logits = rng.standard_normal((rows, N * W)).astype(np.float32)
            tokens = rng.integers(0, N * W, (1, rows)).astype(np.int32)
            greedy = np.zeros(1, np.float32)
            for mode in (0, 1):
                modes = np.array([mode], np.int32)
                got = decide(logits, tokens, modes, greedy, None, True)
                np.testing.assert_array_equal(got, [[0 if mode == 0 else -1, -1]])
                off = decide(logits, tokens, modes, greedy, rates, False)
                got = decide(logits, tokens, modes, greedy, rates, True)
                np.testing.assert_array_equal(got, [[off[0, 0], -1]])  # the draws, not the targets
            sampled = np.full(1, 0.7, np.float32)
            np.testing.assert_array_equal(decide(logits, tokens, np.array([1], np.int32), sampled, None, True),
                                          decide(logits, tokens, np.array([1], np.int32), sampled, None, False))
        print("OK")
    """

    def test_acceptance_leaves_greedy_targets_to_the_draft(self):
        _run_script(self, self.SCRIPT)

    def test_verify_pending_commits_the_draft_decisions(self):
        from unittest import mock

        import jax.numpy as jnp

        from sglang_tpu.k3_programs.kimi_k3 import decode_ops, sampling

        ops = object.__new__(decode_ops.DecodeOps)
        control = decode_ops.Control(3, 1, 64)
        seen = {}

        def acceptance(*args, **kwargs):
            seen["acceptance"] = kwargs
            return jnp.asarray([[-1, -1]], jnp.int32)

        def finish_verify(*args, pool=(), pending=None, decisions=None):
            seen["finish"] = (args, pool, pending, decisions)
            return decisions, args[3] + 1, args[4] + 2, tuple(p + 3 for p in pool)

        with (
            mock.patch.object(sampling, "verify_acceptance", acceptance),
            mock.patch.object(ops, "_finish_verify", finish_verify, create=True),
        ):
            logits = jnp.zeros((8, 16), jnp.float32)
            out = ops._verify_pending(
                control,
                "old_conv",
                "old_recurrent",
                jnp.zeros((2,)),
                jnp.zeros((3,)),
                logits,
                "aux",
                jnp.arange(8, dtype=jnp.int32),
                jnp.arange(8, dtype=jnp.int32) + 100,
                jnp.full((8,), 2, jnp.int32),
                jnp.zeros((1, control.FIELDS), jnp.int32),
                jnp.ones((1,), jnp.int32),
                None,
                (jnp.zeros((4,)),),
                "pending",
            )
            logits_out, aux, pending_decisions, finish = out
            self.assertEqual(logits_out.shape, (1, 8, 16))
            self.assertEqual(aux, "aux")
            self.assertTrue(seen["acceptance"]["draft_decides"])
            np.testing.assert_array_equal(np.asarray(pending_decisions), [[-1, -1]])
            final = jnp.asarray([[3, 4242]], jnp.int32)
            conv, recurrent, pool = finish(final)
        args, pool_in, pending, decisions = seen["finish"]
        self.assertEqual(args[1:3], ("old_conv", "old_recurrent"))
        self.assertEqual(pending, "pending")
        np.testing.assert_array_equal(np.asarray(decisions), [[3, 4242]])
        self.assertEqual(conv.shape, (1, 2))
        self.assertEqual(float(recurrent[0, 0]), 2.0)
        self.assertEqual(float(pool[0]), 3.0)


def _run_script(case, script):
    import os
    import subprocess
    import sys
    import textwrap

    from jax.experimental.pallas import tpu as pltpu

    if not hasattr(pltpu, "InterpretParams"):
        case.skipTest("Pallas TPU interpret mode unavailable")
    env = dict(os.environ, PYTHONPATH=os.pathsep.join(sys.path))
    result = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(script)],
        capture_output=True,
        text=True,
        env=env,
        timeout=1800,
    )
    case.assertIn("OK", result.stdout, result.stdout[-2000:] + result.stderr[-3000:])


class TestCopyFreeWeights(CustomTestCase):
    """``rank_loader.copy_free_families`` holds the norm stacks' BF16 values
    in FP32 and the KDA filter, decay rate and time-step bias as FP32
    [layers, 1, width] rows."""

    def _families(self, rng):
        import ml_dtypes

        bf16 = ml_dtypes.bfloat16
        return {
            "attn_norm": rng.standard_normal((5, 1, 7168)).astype(bf16),
            "ffn_norm": rng.standard_normal((5, 1, 7168)).astype(bf16),
            "m_qnorm": rng.standard_normal((2, 1, 1536)).astype(bf16),
            "m_knorm": rng.standard_normal((2, 1, 512)).astype(bf16),
            "final_norm": rng.standard_normal((1, 7168)).astype(bf16),
            "k_conv": rng.standard_normal((3, 4, 3, 3, 128)).astype(np.float32),
            "k_a_log": rng.uniform(-1, 1, (3, 3, 1)).astype(np.float32),
            "k_dt": rng.uniform(-2, 2, (3, 3, 128)).astype(np.float32),
            "k_norm": rng.standard_normal((3, 8, 128)).astype(bf16),
        }

    def test_families_hold_the_same_values(self):
        from sglang_tpu.k3_programs.kimi_k3.kernels import rank_loader

        families = self._families(np.random.default_rng(0))
        got = rank_loader.copy_free_families(families)
        self.assertEqual(
            set(got), set(rank_loader.COPY_FREE_NORMS + rank_loader.COPY_FREE_KDA)
        )
        for name in rank_loader.COPY_FREE_NORMS:
            self.assertEqual(got[name].dtype, np.float32)
            self.assertEqual(got[name].shape, families[name].shape)
            np.testing.assert_array_equal(got[name], families[name].astype(np.float32))
        self.assertEqual(got["k_conv"].shape, (3, 1, 4608))
        self.assertEqual(got["k_dt"].shape, (3, 1, 384))
        self.assertEqual(got["k_a_log"].shape, (3, 1, 384))
        for layer in range(3):
            for tap, part, head in np.ndindex(4, 3, 3):
                lanes = 128 * (9 * tap + 3 * part + head)
                np.testing.assert_array_equal(
                    got["k_conv"][layer, 0, lanes : lanes + 128],
                    families["k_conv"][layer, tap, part, head],
                )
            for head in range(3):
                lanes = slice(128 * head, 128 * (head + 1))
                np.testing.assert_array_equal(
                    got["k_dt"][layer, 0, lanes], families["k_dt"][layer, head]
                )
                np.testing.assert_array_equal(
                    got["k_a_log"][layer, 0, lanes],
                    np.full(128, families["k_a_log"][layer, head, 0]),
                )


class TestSeededWindowMath(CustomTestCase):
    """The seeded selection window's arithmetic against brute force:
    lane ``j`` of ``dsa_dcp.window_thresholds`` holds the ``(j + 1)``-th
    smallest of the 63 coarse and 64 fine thresholds (centres at the int32
    ends, garbage, a coarse threshold on, beside and between fine ones), a
    key's ``window_digit`` counts the thresholds at or below it, and the
    kernel's search (the seeded round's bin, one or two 7-bit rounds from
    its lower bound) finds the 20-bit prefix of the topk-th key whatever the
    centre (ties, int32 extremes, tiny and large selections). Also the decode
    step's centre gather and scatter (``gather_centres`` / ``scatter_centres``)."""

    INT_MIN = -(2**31)

    def _centres(self, rng, randoms):
        from sglang_tpu.k3_programs.kimi_k3.kernels import dsa_dcp

        INT_MIN = self.INT_MIN
        centres = [INT_MIN, INT_MIN + 1, -1, 0, 1, 2**31 - 1, 2**31 - 4096, 12345]
        centres += [dsa_dcp.CENTRE_LOW + d for d in (-4096, -1, 0, 1)]
        centres += [dsa_dcp.CENTRE_HIGH + d for d in (-1, 0, 1, 4096)]
        for c in range(1, 64):  # a coarse threshold inside, at and beside the window
            for off in (
                -(2**24),
                -(2**24) + 4096,
                -(2**24) - 4096,
                0,
                2**24 - 4096,
                -(2**19),
                2**19,
                -(2**25),
                2**25,
                5 * 2**19 + 4096,
            ):
                v = (c << 26) + INT_MIN + off
                if INT_MIN <= v < 2**31:
                    centres.append(v)
        centres += list(rng.integers(INT_MIN, 2**31, randoms, dtype=np.int64))
        return np.array(centres, np.int64).astype(np.int32)

    def _union(self, start):
        """The coarse and fine thresholds, sorted (unsigned bits, int64)."""
        first = int(start) + (1 << 19) - self.INT_MIN
        return np.array(
            sorted(
                [c << 26 for c in range(1, 64)] + [first + (k << 19) for k in range(64)]
            ),
            np.int64,
        )

    def test_thresholds_and_digits(self):
        import jax.numpy as jnp

        from sglang_tpu.k3_programs.kimi_k3.kernels import dsa_dcp

        rng = np.random.default_rng(0)
        centres = self._centres(rng, 300)
        starts = np.asarray(dsa_dcp.window_start(jnp.asarray(centres)))
        lane = jnp.arange(128, dtype=jnp.int32)
        table = np.asarray(
            dsa_dcp.window_thresholds(jnp.asarray(starts)[:, None], lane[None])
        )
        for i, start in enumerate(starts):
            first = int(start) + (1 << 19) - self.INT_MIN
            self.assertTrue((1 << 19) <= first <= (1 << 32) - (1 << 25), centres[i])
            self.assertEqual(first % 4096, 0)
            union = self._union(start)
            got = table[i, :127].astype(np.int64) - self.INT_MIN
            np.testing.assert_array_equal(got, union, err_msg=str(centres[i]))
            self.assertEqual(table[i, 127], self.INT_MIN)  # 2^32
            if i % 5:
                continue
            keys = np.concatenate(
                [
                    union - 1,
                    union,
                    union + 1,
                    [0, 1, 2**32 - 2, 2**32 - 1],
                    rng.integers(0, 2**32, 300),
                ]
            )
            keys = np.clip(keys, 0, 2**32 - 1)
            digit = dsa_dcp.window_digit(
                jnp.asarray((keys + self.INT_MIN).astype(np.int32)), jnp.int32(start)
            )
            np.testing.assert_array_equal(
                np.asarray(digit),
                np.searchsorted(union, keys, side="right"),
                err_msg=str(centres[i]),
            )

    def test_search_finds_the_prefix_for_any_centre(self):
        import jax.numpy as jnp

        from sglang_tpu.k3_programs.kimi_k3.kernels import dsa_dcp

        INT_MIN, lane = self.INT_MIN, jnp.arange(128, dtype=jnp.int32)
        rng = np.random.default_rng(1)

        def search(keys, topk, centre):
            """IndexSelect._window_update and _seeded_rounds, in numpy."""
            start = jnp.int32(np.asarray(dsa_dcp.window_start(jnp.int32(centre))))
            digit = np.asarray(dsa_dcp.window_digit(jnp.asarray(keys), start))
            counts = np.bincount(digit, minlength=128)[::-1].cumsum()[::-1][1:]
            d = int((counts >= topk).sum())
            table = np.asarray(dsa_dcp.window_thresholds(start, lane)).astype(np.int64)
            lo = INT_MIN if d == 0 else int(table[d - 1])
            fine = (int(table[d]) - lo) % 2**32 <= 2**19  # int32 differences wrap
            prefix, u = lo - INT_MIN, keys.astype(np.int64) - INT_MIN
            for shift in [12] if fine else [19, 12]:
                above = np.minimum((u[u >= prefix] - prefix) >> shift, 127)
                count = np.bincount(above, minlength=128)[::-1].cumsum()[::-1][1:]
                prefix += int((count >= topk).sum()) << shift
            return prefix, fine

        hits = misses = 0
        for trial in range(150):
            n = int(rng.integers(2, 5000))
            topk = int(rng.integers(1, n + 1)) if trial % 3 else min(n, 2048)
            kind = trial % 5
            if kind == 0:  # scores over a few binades
                keys = rng.lognormal(0, 1.5, n).astype(np.float32).view(np.int32)
            elif kind == 1:  # five distinct keys: ties
                keys = rng.choice(rng.integers(INT_MIN, 2**31, 5, dtype=np.int64), n)
            elif kind == 2:
                keys = rng.integers(INT_MIN, 2**31, n, dtype=np.int64)
            elif kind == 3:  # around a coarse threshold
                c = int(rng.integers(1, 64))
                keys = (c << 26) + INT_MIN + rng.integers(-(2**21), 2**21, n)
            else:  # int32 extremes
                keys = rng.choice(np.array([INT_MIN, INT_MIN + 1, -1, 0, 2**31 - 1]), n)
            keys = np.asarray(keys).astype(np.int32)
            kth = int(np.sort(keys.astype(np.int64) - INT_MIN)[::-1][topk - 1])
            want = (kth >> 12) << 12
            for centre in (
                want + INT_MIN,
                want + INT_MIN + (int(rng.integers(-40, 40)) << 19),
                int(rng.integers(INT_MIN, 2**31)),
                INT_MIN,
                2**31 - 1,
            ):
                got, fine = search(keys, topk, int(np.clip(centre, INT_MIN, 2**31 - 1)))
                self.assertEqual(got, want, (trial, kind, n, topk, centre))
                hits, misses = hits + fine, misses + (not fine)
        self.assertGreater(hits, 100)
        self.assertGreater(misses, 100)

    def test_centre_slots(self):
        import jax.numpy as jnp

        from sglang_tpu.k3_programs.kimi_k3.kernels import dsa_dcp

        centres = np.arange(5 * 3 * 4, dtype=np.int32).reshape(
            5, 3, 4
        )  # [slots, layers, rows]
        slots = np.array(
            [2, 2, 2, 2, 0, 0, 3, 3], np.int32
        )  # rows of 4: padding on slot 0
        got = np.asarray(
            dsa_dcp.gather_centres(jnp.asarray(centres), jnp.asarray(slots), 4)
        )
        want = [centres[slots[b], m, b % 4] for m in range(3) for b in range(8)]
        np.testing.assert_array_equal(got, want)
        new = 1000 + np.arange(24, dtype=np.int32)
        out = np.asarray(
            dsa_dcp.scatter_centres(
                jnp.asarray(centres), jnp.asarray(slots), 4, jnp.asarray(new)
            )
        )
        expect = centres.copy()
        for m in range(3):
            for b in range(8):
                if slots[b]:
                    expect[slots[b], m, b % 4] = new[m * 8 + b]
        np.testing.assert_array_equal(out, expect)  # slot 0 unchanged

    def test_centre_slot_slice(self):
        # One request's rows (B = R, a verify's rows sharing their slot) read
        # and write the slot's slice, row-major (row b's layer m at b L + m):
        # the per-row gather's and scatter's values, slot 0 unchanged.
        import jax
        import jax.numpy as jnp

        from sglang_tpu.k3_programs.kimi_k3.kernels import dsa_dcp

        rng = np.random.default_rng(5)
        L, B = 24, 8
        centres = rng.integers(-(2**31), 2**31 - 1, (5, L, B), dtype=np.int64)
        centres = jnp.asarray(centres.astype(np.int32))
        gather = jax.jit(dsa_dcp.gather_centres_slot)
        scatter = jax.jit(dsa_dcp.scatter_centres_slot)
        for slot in range(5):
            slots = jnp.full((B,), slot, jnp.int32)
            per_row = dsa_dcp.gather_centres(centres, slots, B)  # m B + b
            np.testing.assert_array_equal(
                np.asarray(gather(centres, jnp.int32(slot))),
                np.asarray(per_row).reshape(L, B).T.reshape(-1),
            )
            new = rng.integers(-(2**31), 2**31 - 1, L * B).astype(np.int32)
            np.testing.assert_array_equal(
                np.asarray(scatter(centres, jnp.int32(slot), jnp.asarray(new))),
                np.asarray(
                    dsa_dcp.scatter_centres(
                        centres, slots, B, jnp.asarray(new.reshape(B, L).T.reshape(-1))
                    )
                ),
            )
        for batch, rows, want in (
            (8, 8, True),
            (16, 8, False),  # two requests
            (8, 1, False),  # eight one-row requests
            (1, 1, False),  # a plain one-row step (its slot holds 8)
            (4, 4, False),  # a 4-row verify
        ):
            self.assertEqual(dsa_dcp.centres_slot_slice(batch, rows), want)


if __name__ == "__main__":
    unittest.main()
