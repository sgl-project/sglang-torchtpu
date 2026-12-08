"""SGLANG_TPU_DSV41_DSPARK_MARKOV_FEWER_COLLECTIVES: the sharded DSpark Markov
drafts with the latent row read from the replicated w1 (no per-step psum) and one
packed (max, argmax) all-to-all per step are bitwise equal to the default sharded
drafts on CPU for finite tables (bf16 and fp32 w2), including ties, ids outside
the vocabulary and -0.0 table entries; the compiled program has no all-reduce and
half the per-step all-to-alls; a non-finite w1 keeps the psum path (where the two
differ); and the public entry routes the live w1 to the fewer-collectives op only
when load enabled it."""

import os
import subprocess
import sys
import textwrap
import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

_CHECK = textwrap.dedent(
    """
    import os, re, sys
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    os.environ["JAX_PLATFORMS"] = "cpu"  # the 8 fake devices are host CPU devices
    import importlib.util
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    spec = importlib.util.spec_from_file_location("markov_shard", sys.argv[1])
    ms = importlib.util.module_from_spec(spec)
    sys.modules["torch"] = type(sys)("torch")  # the module only needs torch at call sites
    sys.modules["torch"].Tensor = object
    spec.loader.exec_module(ms)

    W, V, D, R, G = 8, 64, 32, 16, 3
    mesh = Mesh(np.array(jax.devices()[:W]), ("model",))
    off = jax.jit(ms.make_markov(mesh, W, V, G))
    on = jax.jit(ms.make_markov(mesh, W, V, G, fewer=True))
    # SGLANG_TPU_DSV41_MARKOV_DROP_UNUSED_W1_SLICE: no w1 slice operand.
    on6 = jax.jit(ms.make_markov(mesh, W, V, G, fewer=True, drop=True))
    shard = lambda a, s: jax.device_put(a, NamedSharding(mesh, s))
    rng = np.random.default_rng(1)
    cases = [(1, ""), (2, ""), (3, "across"), (2, "within"), (2, "outside"), (2, "negzero"),
             (2, "w2_fp32"), (3, "w2_fp32_negzero")]
    for bs, case in cases:
        x = jnp.asarray(rng.standard_normal((W * bs * G, D)), jnp.bfloat16)
        w = jnp.asarray(rng.standard_normal((V, D)) * 0.1, jnp.bfloat16)
        w1 = jnp.asarray(rng.standard_normal((V, R)), jnp.bfloat16)
        w2 = jnp.asarray(rng.standard_normal((V, R)) * 0.1, jnp.bfloat16)
        prev = jnp.asarray(rng.integers(0, V, W * bs), jnp.int32)
        if case in ("across", "within"):
            w = jnp.zeros_like(w)
            w2 = jnp.zeros_like(w2)
            a, b = (5, 5 + 2 * (V // W)) if case == "across" else (V // W + 1, V // W + 3)
            w2 = w2.at[a].set(1.0).at[b].set(1.0)
            w1 = jnp.abs(w1)
        elif case == "outside":
            # Anchor ids no rank owns get the zero latent on both paths.
            prev = prev.at[0].set(-1).at[1].set(V).at[2].set(V + 7)
        if case.endswith("negzero"):
            w1 = w1.at[::3].set(-0.0)
            w2 = w2.at[::5].set(-0.0)
        if case.startswith("w2_fp32"):
            # The model's default w2 dtype (SGLANG_DSPARK_OPT_MARKOV_W2_BF16 off).
            w2 = w2.astype(jnp.float32) + jnp.asarray(
                rng.standard_normal((V, R)) * 1e-4, jnp.float32)
        args = (shard(x, P("model", None)), shard(prev, P("model")),
                shard(jnp.arange(W, dtype=jnp.int32), P("model")),
                shard(w, P("model", None)), shard(w1, P("model", None)),
                shard(w2, P("model", None)))
        want = np.asarray(off(*args))
        got = np.asarray(on(*args, shard(w1, P())))
        np.testing.assert_array_equal(got, want, err_msg=case)
        args6 = args[:4] + args[5:] + (shard(w1, P()),)
        got6 = np.asarray(on6(*args6))
        np.testing.assert_array_equal(got6, want, err_msg=case + " drop")
        assert got.dtype == want.dtype == np.int32
        if case in ("across", "within"):
            assert int(got[0, 0]) == min(a, b), (case, got[0])

    # Engagement in the compiled program: no all-reduce, one all-to-all per step
    # (plus the two input gathers) instead of two.
    def counts(fn, *a):
        text = fn.lower(*a).compile().as_text()
        ops = re.findall(r"\\s(all-reduce|all-reduce-start|all-to-all)\\(", text)
        return ops.count("all-reduce") + ops.count("all-reduce-start"), ops.count("all-to-all")
    ar_off, a2a_off = counts(off, *args)
    ar_on, a2a_on = counts(on, *args, shard(w1, P()))
    assert ar_off >= G and ar_on == 0, (ar_off, ar_on)
    assert a2a_off == 2 + 2 * G and a2a_on == 2 + G, (a2a_off, a2a_on)
    assert counts(on6, *args6) == (ar_on, a2a_on)
    assert len(on6.lower(*args6).args_info[0]) == 6
    assert len(on.lower(*args, shard(w1, P())).args_info[0]) == 7
    print("MARKOV_FEWER_OK", ar_off, a2a_off, ar_on, a2a_on)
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


class MarkovFewerCollectivesTest(unittest.TestCase):
    def test_bitwise_equal_to_default_sharded_drafts(self):
        proc = subprocess.run(
            [sys.executable, "-c", _CHECK, _module_path()],
            capture_output=True,
            text=True,
            timeout=600,
            stdin=subprocess.DEVNULL,
        )
        self.assertIn("MARKOV_FEWER_OK", proc.stdout, proc.stderr[-3000:])

    def test_non_finite_w1_keeps_the_psum_path(self):
        import torch

        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import markov_shard as ms

        w1 = torch.randn(16, 4, dtype=torch.bfloat16)
        flag = tpu_envs.SGLANG_TPU_DSV41_DSPARK_MARKOV_FEWER_COLLECTIVES
        with flag.override(False):
            self.assertFalse(ms._fewer_collectives(w1))
        with flag.override(True):
            self.assertTrue(ms._fewer_collectives(w1))
            for bad in (float("nan"), float("inf"), float("-inf")):
                w = w1.clone()
                w[7, 1] = bad
                self.assertFalse(ms._fewer_collectives(w), bad)
            self.assertFalse(ms._fewer_collectives(w1.float()))

    def test_public_entry_routes_the_live_w1_only_when_enabled(self):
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
        head.register_buffer(ms._W1, head.markov_w1.weight.data[:4].clone())
        head.register_buffer(ms._W2, head.markov_w2.weight.data[:4].clone())
        head.register_buffer(ms._RANK, torch.tensor([0], dtype=torch.int32))
        normed = torch.zeros(gamma, width)
        prev = torch.zeros(1, dtype=torch.int32)
        w1, w2, full = (
            getattr(head, ms._W1),
            getattr(head, ms._W2),
            head.markov_w1.weight,
        )
        # (fewer, drop) -> (op key's drop, the operands after the head weight)
        cases = {
            (False, False): (False, [w1, w2]),
            (False, True): (False, [w1, w2]),  # drop needs fewer
            (True, False): (False, [w1, w2, full]),  # today's 7-operand op
            (True, True): (True, [w2, full]),  # no slice
        }
        for (fewer, drop), (key_drop, tail) in cases.items():
            with self.subTest(fewer=fewer, drop=drop):
                calls = []

                def build(*key):
                    calls.append(key)
                    return lambda *a: (calls.append(a), torch.zeros(1, gamma))[1]

                setattr(head, ms._FEWER, fewer)
                setattr(head, ms._DROP, drop)
                with (
                    mock.patch.object(ms, "_build_op", side_effect=build),
                    mock.patch("torch.distributed.get_world_size", return_value=world),
                ):
                    out = ms.sharded_drafts(model, normed, prev)
                self.assertEqual(out.dtype, torch.int64)
                key, op_args = calls
                self.assertEqual(
                    key, (world, vocab, width, latent, gamma, fewer, key_drop)
                )
                self.assertIs(op_args[3], model.lm_head.weight)
                self.assertEqual(len(op_args), 4 + len(tail))
                for got, want in zip(op_args[4:], tail, strict=True):
                    self.assertIs(got, want)

    def test_drop_flag_needs_fewer_and_logs_once(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import markov_shard as ms

        flag = tpu_envs.SGLANG_TPU_DSV41_MARKOV_DROP_UNUSED_W1_SLICE
        ms._LOGGED.clear()
        for on, fewer, used, why in (
            (False, True, False, "flag_off"),
            (True, False, False, "no_fewer"),
            (True, True, True, "fewer_collectives"),
        ):
            with self.subTest(on=on, fewer=fewer), flag.override(on):
                with self.assertLogs(ms.logger, "INFO") as logs:
                    self.assertEqual(ms._drop_w1_slice(fewer), used)
                    ms._drop_w1_slice(fewer)
                    ms.logger.info("end")
                lines = [l for l in logs.output if "markov_drop_w1_slice" in l]
                self.assertEqual(len(lines), 1)
                self.assertIn(f"used={used} why={why}", lines[0])


if __name__ == "__main__":
    unittest.main()
