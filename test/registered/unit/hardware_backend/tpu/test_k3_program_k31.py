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


if __name__ == "__main__":
    unittest.main()
