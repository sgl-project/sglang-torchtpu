"""SGLANG_TPU_DSV41_MARKOV_REPLICATED_ROWS: under the TP8 layout every rank holds the
same draft rows, and the sharded DSpark Markov drafts that score only the rank's own
rows (no row or anchor gather) are bitwise those of the gathered path on CPU: every
op form (psum / fewer / dropped, BF16 / FP8 head, row / step major, lean tail, the
row-gather variants), buckets 1-4, gamma 3 and 5, a 1024-wide row, and adversarial
scores (ties across and within ranks, NaN, -inf). Rows that differ across ranks still
give every rank the same drafts. The program has no row gather and scores bs * gamma
rows; op names gain ``_rr``; the flag engages only under the TP8 layout, and the public
entry and the load-time build pass the same keyword."""

import os
import subprocess
import sys
import textwrap
import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=240, suite="base-a-test-cpu")

_PRELUDE = textwrap.dedent(
    """
    import os, sys
    os.environ["JAX_PLATFORMS"] = "cpu"
    _flags = os.environ.get("XLA_FLAGS", "").split()
    os.environ["XLA_FLAGS"] = " ".join(
        [f for f in _flags if not f.startswith("--xla_force_host_platform_device_count")]
        + ["--xla_force_host_platform_device_count=8"]
    )
    import importlib.util
    import jax, jax.numpy as jnp, numpy as np
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P

    spec = importlib.util.spec_from_file_location("markov_shard", sys.argv[1])
    ms = importlib.util.module_from_spec(spec)
    sys.modules["torch"] = type(sys)("torch")
    sys.modules["torch"].Tensor = object
    spec.loader.exec_module(ms)
    """
)

_DRAFTS = _PRELUDE + textwrap.dedent(
    """
    W, V, R = 8, 64, 16
    S = V // W
    rng = np.random.default_rng(31)
    mesh = Mesh(np.array(jax.devices()[:W]), ("model",))
    put = lambda a, s: jax.device_put(a, NamedSharding(mesh, s))
    rank = put(jnp.arange(W, dtype=jnp.int32), P("model"))
    nan, inf = np.float32("nan"), np.float32("inf")

    def pattern(name):
        # Every row's score at every step is w2[v, 0] exactly (w = 0, w1 = e0).
        s = np.zeros(V, np.float32)
        if name == "random":
            return None
        if name == "tie_across":
            s[:] = -1; s[3] = s[2 * S + 1] = s[5 * S + 7] = 5
        elif name == "tie_within":
            s[:] = -1; s[4 * S + 2] = s[4 * S + 6] = 7
        elif name == "neg_inf":
            s[:] = -inf
        elif name == "nan_two":
            s[:] = rng.standard_normal(V); s[6 * S + 0] = nan; s[1 * S + 7] = nan
        return s

    def operands(bs, G, D, name, fewer, drop, fp8, same=True):
        s = pattern(name)
        one = rng.standard_normal((bs * G, D))
        x = np.tile(one, (W, 1)) if same else rng.standard_normal((W * bs * G, D))
        x = jnp.asarray(x, jnp.bfloat16)
        if s is None:
            w = jnp.asarray(rng.standard_normal((V, D)) * 0.1, jnp.bfloat16)
            w1 = jnp.asarray(rng.standard_normal((V, R)), jnp.bfloat16)
            w2 = jnp.asarray(rng.standard_normal((V, R)) * 0.1, jnp.float32)
        else:
            w = jnp.zeros((V, D), jnp.bfloat16)
            w1 = jnp.zeros((V, R), jnp.bfloat16).at[:, 0].set(1)
            w2 = jnp.zeros((V, R), jnp.float32).at[:, 0].set(s)
        prev = rng.integers(0, V, bs).astype(np.int32)
        prev[0] = -1  # an invalid anchor (zero latent) rides too
        prev = np.tile(prev, W)
        head = (put(w, P("model", None)),)
        if fp8:
            w8, ws = ms._rows_fp8(w)
            head = ((put(w8, P("model", None)), put(ws, P("model"))),)
        tail = (put(w1, P("model", None)), put(w2, P("model", None)))
        if fewer:
            tail = tail + (put(w1, P()),)
        if drop:
            tail = tail[1:]
        return (put(x, P("model", None)), put(jnp.asarray(prev), P("model")), rank) + head + tail

    forms = []
    for fewer, drop in ((False, False), (True, False), (True, True)):
        for fp8 in (False, True):
            for sm in (False, True):
                forms.append((fewer, drop, fp8, sm, {}))
    # The served form (fewer + drop + step major + lean tail) and the row variants.
    lean = dict(tail_lean_anchors=True, tail_lean_pick=True)
    for fp8, extra in ((False, lean), (True, lean), (False, dict(row_all_gather=True)),
                       (True, dict(fp8_pre_gather=True)), (True, dict(lean, fp8_pre_gather=True))):
        forms.append((True, True, fp8, True, extra))
    checked = 0
    for fewer, drop, fp8, sm, extra in forms:
        for G, D in ((3, 32), (5, 32), (5, 1024)):
            base = jax.jit(ms.make_markov(mesh, W, V, G, fewer, drop, fp8, sm, **extra))
            rr = jax.jit(ms.make_markov(mesh, W, V, G, fewer, drop, fp8, sm, replicated_rows=True, **extra))
            names = ("random", "tie_across", "tie_within", "neg_inf", "nan_two") if D == 32 else ("random",)
            for bs in (1, 2, 4):
                for name in names:
                    args = operands(bs, G, D, name, fewer, drop, fp8)
                    want = np.asarray(base(*args))
                    got = np.asarray(rr(*args))
                    msg = f"fewer={fewer} drop={drop} fp8={fp8} sm={sm} {extra} G={G} D={D} bs={bs} {name}"
                    assert got.dtype == want.dtype and got.shape == want.shape == (W * bs, G), msg
                    np.testing.assert_array_equal(got, want, err_msg=msg)
                    # Replicated inputs: every rank's drafts are the same.
                    np.testing.assert_array_equal(got.reshape(W, bs, G), np.broadcast_to(got[:bs], (W, bs, G)), err_msg=msg)
                    checked += 1
                # Rows that differ across ranks: the ranks still agree.
                args = operands(bs, G, D, "random", fewer, drop, fp8, same=False)
                got = np.asarray(rr(*args)).reshape(W, bs, G)
                np.testing.assert_array_equal(got, np.broadcast_to(got[0], (W, bs, G)))
            # Program structure: no row gather, and the scorer has bs * gamma rows.
            for bs in (1, 2):
                args = operands(bs, G, D, "random", fewer, drop, fp8)
                t_base = base.lower(*args).as_text()
                t_rr = rr.lower(*args).as_text()
                per_step = 1 if fewer else 2
                assert t_rr.count("all_to_all") == per_step * G, (fewer, G, t_rr.count("all_to_all"))
                assert t_base.count("all_to_all") + t_base.count("all_gather") > per_step * G
                assert "all_gather" not in t_rr
                assert f"tensor<{bs * G}x{S}xf32>" in t_rr, (bs, G)
                assert f"tensor<{W * bs * G}x{S}xf32>" not in t_rr, (bs, G)
                assert f"tensor<{W * bs * G}x{S}xf32>" in t_base, (bs, G)
    print("MARKOV_REPLICATED_ROWS_DRAFTS_OK", checked)
    """
)

_NAMES = textwrap.dedent(
    """
    import sys, types, importlib.util
    torch = types.ModuleType("torch"); torch.Tensor = object
    sys.modules["torch"] = torch
    names = []
    export = types.ModuleType("sglang_tpu.pallas_jax_op")
    export.cpu_export_jax_op = lambda name, fn, **kw: names.append(name) or (lambda *a: None)
    pallas = types.ModuleType("torch_tpu._internal.pallas")
    pallas.get_pallas_mesh = lambda *a: None
    check = types.ModuleType("sglang_tpu.models.deepseek_v41.fused_ep_mesh_check")
    check.check_pallas_mesh = lambda *a, **k: None
    for mod in ("sglang_tpu", "torch_tpu", "torch_tpu._internal", "sglang_tpu.models", "sglang_tpu.models.deepseek_v41"):
        sys.modules[mod] = types.ModuleType(mod)
    sys.modules["sglang_tpu.pallas_jax_op"] = export
    sys.modules["torch_tpu._internal.pallas"] = pallas
    sys.modules["sglang_tpu.models.deepseek_v41.fused_ep_mesh_check"] = check
    spec = importlib.util.spec_from_file_location("markov_shard", sys.argv[1])
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    seen = []
    ms.make_markov = lambda *a, **k: seen.append((a, k)) or (lambda *x: None)
    lean = dict(tail_lean_anchors=True, tail_lean_pick=True)
    for fp8 in (False, True):
        ms._build_op(8, 64, 32, 16, 3, True, True, fp8, True, **lean)
        ms._build_op(8, 64, 32, 16, 3, True, True, fp8, True, **lean, replicated_rows=True)
    want = ["_sm_la_lp_fc6", "_sm_la_lp_rr_fc6"] * 2
    assert [n.endswith(s) for n, s in zip(names, want)] == [True] * 4, names
    assert "_f8_" in names[2] and "_f8_" in names[3], names
    assert len(set(names)) == 4, names
    assert [k["replicated_rows"] for _, k in seen] == [False, True] * 2, seen
    assert all(a[-2:] == (True, True) for a, _ in seen), seen
    print("MARKOV_REPLICATED_ROWS_NAMES_OK")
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


def _run(code):
    return subprocess.run(
        [sys.executable, "-c", code, _module_path()],
        capture_output=True,
        text=True,
        timeout=1500,
        stdin=subprocess.DEVNULL,
    )


class MarkovReplicatedRowsTest(unittest.TestCase):
    def _check(self, code, marker):
        proc = _run(code)
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        self.assertIn(marker, proc.stdout, proc.stderr[-3000:])

    def test_drafts_bitwise_equal_to_the_gathered_path(self):
        self._check(_DRAFTS, "MARKOV_REPLICATED_ROWS_DRAFTS_OK")

    def test_op_names(self):
        self._check(_NAMES, "MARKOV_REPLICATED_ROWS_NAMES_OK")

    def test_engages_only_under_the_tp8_layout(self):
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import markov_shard as ms

        flag = tpu_envs.SGLANG_TPU_DSV41_MARKOV_REPLICATED_ROWS
        self.assertFalse(flag.get())
        self.assertEqual(ms._replicated_kwargs(), {})
        with (
            flag.override(True),
            mock.patch(
                "sglang_tpu.attn_tp_runtime.dsv41_tp8_layout_enabled",
                return_value=False,
            ),
        ):
            self.assertEqual(ms._replicated_kwargs(2), {})
        with (
            flag.override(True),
            mock.patch(
                "sglang_tpu.attn_tp_runtime.dsv41_tp8_layout_enabled",
                return_value=True,
            ),
            self.assertLogs(ms.logger, "INFO") as logs,
        ):
            ms._LOGGED.discard(("replicated_rows", True, 7))
            self.assertEqual(ms._replicated_kwargs(7), {"replicated_rows": True})
        self.assertIn(
            "site=markov_replicated_rows rows=7 used=True why=tp8_layout",
            "\n".join(logs.output),
        )

    def test_public_entry_and_load_pass_the_same_keyword(self):
        import torch

        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import markov_shard as ms

        seen = []

        def build(*key, **kw):
            seen.append(kw)
            return lambda x, prev, *rest: torch.zeros(
                prev.shape[0], 3, dtype=torch.int32
            )

        head = mock.Mock(vocab_size=64)
        setattr(head, ms._FEWER, False)
        setattr(head, ms._W1, torch.zeros(8, 4, dtype=torch.bfloat16))
        setattr(head, ms._W2, torch.zeros(8, 4, dtype=torch.bfloat16))
        setattr(head, ms._RANK, torch.zeros(1, dtype=torch.int32))
        model = mock.Mock(markov_head=head, gamma=3)
        model.lm_head.weight = torch.zeros(8, 6, dtype=torch.bfloat16)
        flag = tpu_envs.SGLANG_TPU_DSV41_MARKOV_REPLICATED_ROWS
        with (
            mock.patch.object(ms, "_build_op", side_effect=build),
            mock.patch.object(ms, "_fp8_head", return_value=False),
            mock.patch("torch.distributed.get_world_size", return_value=8),
            mock.patch(
                "sglang_tpu.attn_tp_runtime.dsv41_tp8_layout_enabled",
                return_value=True,
            ),
        ):
            for on in (False, True):
                with flag.override(on):
                    ms.sharded_drafts(
                        model, torch.zeros(6, 6), torch.zeros(2, dtype=torch.int32)
                    )
                    self.assertEqual(ms._replicated_kwargs(), seen[-1])
        self.assertEqual(seen, [{}, {"replicated_rows": True}])


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
