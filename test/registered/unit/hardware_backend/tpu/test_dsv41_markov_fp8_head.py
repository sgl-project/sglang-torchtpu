"""SGLANG_TPU_DSV41_MARKOV_FP8_HEAD: the sharded DSpark Markov drafts score their
gathered rows against the target's FP8 vocab slice with the target FP8 head's
numerics (rows quantized per row, FP8 x FP8 into FP32, both scales, rounded to
BF16). On CPU: every op form (plain, fewer collectives, dropped w1 slice) equals
the BF16 Markov op fed the FP8 head's scores, so only the base scores change; the
row quantizer equals the target head's; the public entry passes the FP8 slice and
scales only when the flag is on and the slice exists."""

import os
import subprocess
import sys
import textwrap
import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=120, suite="base-a-test-cpu")

_CHECK = textwrap.dedent(
    """
    import os, sys
    os.environ["JAX_PLATFORMS"] = "cpu"
    _flags = os.environ.get("XLA_FLAGS", "").split()
    os.environ["XLA_FLAGS"] = " ".join(
        [f for f in _flags if not f.startswith("--xla_force_host_platform_device_count")]
        + ["--xla_force_host_platform_device_count=16"]
    )
    import importlib.util
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    spec = importlib.util.spec_from_file_location("markov_shard", sys.argv[1])
    ms = importlib.util.module_from_spec(spec)
    sys.modules["torch"] = type(sys)("torch")  # the module only needs torch at call sites
    sys.modules["torch"].Tensor = object
    spec.loader.exec_module(ms)

    W, V, D, R, G = int(sys.argv[2]), 64, 32, 16, 3
    mesh = Mesh(np.array(jax.devices()[:W]), ("model",))
    shard = lambda a, s: jax.device_put(a, NamedSharding(mesh, s))
    rng = np.random.default_rng(3)

    def fp8_slice(w):
        # quantize_slice_fp8 / _quantize_rows_fp8 at load: per vocab row.
        return ms._rows_fp8(w)

    def target_scores(x, w8, ws):
        # make_head_fp8's per-rank formula on the full slice (rows x vocab).
        x8, xs = ms._rows_fp8(x)
        part = jax.lax.dot_general(x8, w8, (((1,), (1,)), ((), ())),
                                   preferred_element_type=jnp.float32)
        return (part * xs[:, None] * ws[None, :]).astype(jnp.bfloat16)

    for fewer, drop in ((False, False), (True, False), (True, True)):
        bf = jax.jit(ms.make_markov(mesh, W, V, G, fewer, drop))
        f8 = jax.jit(ms.make_markov(mesh, W, V, G, fewer, drop, fp8=True))
        for bs in (1, 2, 5):
            x = jnp.asarray(rng.standard_normal((W * bs * G, D)), jnp.bfloat16)
            w = jnp.asarray(rng.standard_normal((V, D)) * 0.1, jnp.bfloat16)
            w1 = jnp.asarray(rng.standard_normal((V, R)), jnp.bfloat16)
            w2 = jnp.asarray(rng.standard_normal((V, R)) * 0.1, jnp.float32)
            prev = jnp.asarray(rng.integers(0, V, W * bs), jnp.int32)
            w8, ws = fp8_slice(w)
            # An identity "head" reading the FP8 scores: feed the BF16 op rows that
            # are the one-hot of each row and a slice whose rows are the scores'
            # columns, so its base equals target_scores exactly (BF16 values,
            # FP32 accumulate of one nonzero term).
            n = W * bs * G
            scores = target_scores(x, w8, ws)  # [n, V] bf16 (every rank's rows)
            eye = jnp.eye(n, dtype=jnp.bfloat16)
            w_eq = scores.T  # [V, n]: vocab row v scores row r as scores[r, v]
            rank = shard(jnp.arange(W, dtype=jnp.int32), P("model"))
            tail_bf = (shard(w1, P("model", None)), shard(w2, P("model", None)))
            if fewer:
                tail_bf = tail_bf + (shard(w1, P()),)
            if drop:
                tail_bf = (tail_bf[1], tail_bf[2])
            # The rows each rank holds are its own slice of x; the identity rows
            # must be the same slice of eye so the gathered order matches.
            want = np.asarray(bf(shard(eye[:n], P("model", None)),
                                 shard(prev, P("model")), rank,
                                 shard(w_eq, P("model", None)), *tail_bf))
            got = np.asarray(f8(shard(x, P("model", None)), shard(prev, P("model")),
                                rank, (shard(w8, P("model", None)), shard(ws, P("model"))),
                                *tail_bf))
            np.testing.assert_array_equal(got, want, err_msg=f"{fewer} {drop} {bs}")
            assert got.dtype == np.int32 and got.shape == (W * bs, G)
            # And the FP8 head really differs from the BF16 one somewhere.
            base_bf = np.asarray(bf(shard(x, P("model", None)), shard(prev, P("model")),
                                    rank, shard(w, P("model", None)), *tail_bf))
            agree = float((base_bf == got).mean())
            if bs == 5:
                print("agree", fewer, drop, agree)
                assert agree < 1.0, (fewer, drop)  # FP8 scoring changes drafts here
    print("MARKOV_FP8_OK")
    """
)


def _module_path():
    return os.path.abspath(
        os.path.join(
            os.path.dirname(__file__),
            *([".."] * 5),
            "sglang_tpu",
            "models",
            "deepseek_v41",
            "markov_shard.py",
        )
    )


class MarkovFp8HeadTest(unittest.TestCase):
    def test_fp8_op_equals_bf16_op_on_the_fp8_head_scores(self):
        for world in (8, 16):  # EP8 (one host) and EP16 (2x2x2) ranks
            with self.subTest(world=world):
                proc = subprocess.run(
                    [sys.executable, "-c", _CHECK, _module_path(), str(world)],
                    capture_output=True,
                    text=True,
                    timeout=600,
                    stdin=subprocess.DEVNULL,
                )
                self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
                self.assertIn("MARKOV_FP8_OK", proc.stdout, proc.stderr[-3000:])

    def test_row_quantizer_equals_the_target_heads(self):
        import jax.numpy as jnp
        import numpy as np

        from sglang_tpu.models.deepseek_v41 import markov_shard as ms
        from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph

        rng = np.random.default_rng(0)
        x = jnp.asarray(rng.standard_normal((40, 96)) * 3, jnp.bfloat16)
        x = x.at[3].set(0.0)  # an all-zero row takes the scale floor
        a8, a_s = ms._rows_fp8(x)
        b8, b_s = vph._quantize_rows_fp8(x)
        np.testing.assert_array_equal(np.asarray(a_s), np.asarray(b_s))
        np.testing.assert_array_equal(
            np.asarray(a8.astype(jnp.float32)), np.asarray(b8.astype(jnp.float32))
        )
        self.assertEqual(a8.dtype, b8.dtype)

    def _model(self, *, fp8_slice: bool):
        import torch

        from sglang_tpu.models.deepseek_v41 import markov_shard as ms

        vocab, latent, width, world, gamma = 8, 4, 6, 2, 3
        model = torch.nn.Module()
        model.gamma = gamma
        head = model.markov_head = torch.nn.Module()
        head.vocab_size = vocab
        head.markov_w1 = torch.nn.Linear(latent, vocab, bias=False)
        head.markov_w2 = torch.nn.Linear(latent, vocab, bias=False)
        model.lm_head = torch.nn.Linear(width, vocab // world, bias=False)
        if fp8_slice:
            model.lm_head.register_buffer(
                "weight_fp8", torch.zeros(vocab // world, width)
            )
            model.lm_head.register_buffer(
                "weight_fp8_scale", torch.ones(vocab // world)
            )
        head.register_buffer(ms._W1, head.markov_w1.weight.data[:4].clone())
        head.register_buffer(ms._W2, head.markov_w2.weight.data[:4].clone())
        head.register_buffer(ms._RANK, torch.tensor([0], dtype=torch.int32))
        return model, (vocab, latent, width, world, gamma)

    def test_public_entry_passes_the_fp8_slice_only_when_used(self):
        import torch

        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import markov_shard as ms

        flag = tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_HEAD
        for on, has, used in (
            (False, True, False),
            (True, False, False),
            (True, True, True),
        ):
            for fewer, drop in ((False, False), (True, False), (True, True)):
                with self.subTest(on=on, has=has, fewer=fewer, drop=drop):
                    model, (vocab, latent, width, world, gamma) = self._model(
                        fp8_slice=has
                    )
                    head, lm = model.markov_head, model.lm_head
                    setattr(head, ms._FEWER, fewer)
                    setattr(head, ms._DROP, drop)
                    calls = []

                    def build(*key):
                        calls.append(key)
                        return lambda *a: (calls.append(a), torch.zeros(1, gamma))[1]

                    with (
                        flag.override(on),
                        mock.patch.object(ms, "_build_op", side_effect=build),
                        mock.patch(
                            "torch.distributed.get_world_size", return_value=world
                        ),
                    ):
                        ms.sharded_drafts(
                            model, torch.zeros(gamma, width), torch.zeros(1)
                        )
                    key, op_args = calls
                    self.assertEqual(
                        key, (world, vocab, width, latent, gamma, fewer, drop, used)
                    )
                    w2, full = getattr(head, ms._W2), head.markov_w1.weight
                    w1 = full if drop else getattr(head, ms._W1)
                    heads = (
                        [lm.weight_fp8, lm.weight_fp8_scale] if used else [lm.weight]
                    )
                    tail = [w2, w1] if drop else ([w1, w2, full] if fewer else [w1, w2])
                    self.assertEqual(len(op_args), 3 + len(heads) + len(tail))
                    for got, want in zip(op_args[3:], heads + tail, strict=True):
                        self.assertIs(got, want)

    def test_bf16_branch_refuses_a_dropped_slice(self):
        import torch

        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import markov_shard as ms

        # The post-drop state: FP8 slice present, BF16 op gone; the Markov flag off.
        model, (vocab, latent, width, world, gamma) = self._model(fp8_slice=True)
        model.lm_head.head_op = None
        setattr(model.markov_head, ms._FEWER, False)
        setattr(model.markov_head, ms._DROP, False)
        with (
            tpu_envs.SGLANG_TPU_DSV41_MARKOV_FP8_HEAD.override(False),
            mock.patch.object(ms, "_build_op") as build,
            mock.patch("torch.distributed.get_world_size", return_value=world),
            self.assertRaisesRegex(RuntimeError, "DROP_BF16"),
        ):
            ms.sharded_drafts(model, torch.zeros(gamma, width), torch.zeros(1))
        build.assert_not_called()  # refused before any op is built


if __name__ == "__main__":
    unittest.main()
