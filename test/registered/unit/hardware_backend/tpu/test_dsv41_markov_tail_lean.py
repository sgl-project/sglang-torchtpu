"""SGLANG_TPU_DSV41_MARKOV_TAIL_LEAN: the sharded DSpark Markov drafts with the
anchor ids riding the row gather (_ANCHORS) and the one-reduce global pick
(_PICK) are bitwise equal to the default drafts on CPU, and so are the gathered
per-rank (max, id) pairs each step picks from; at buckets 1-8 (and 16), every op
form, both row orders, adversarial scores (ties across and within ranks, all -inf,
NaN in one / two / all ranks, +-inf, huge and subnormal values). The pick matches
argmax + take_along_axis on adversarial columns including +-0 and several NaNs,
with ids not monotone in the axis position, and its reducer is argmax's own. Every
u16 half survives the anchor packing and the gather. _ANCHORS falls back to the default
program under FP8_PRE_GATHER (at its buckets) and ROW_ALL_GATHER; op names gain
``_la`` / ``_lp``; the public entry and the load-time build pass the same keywords,
only when on."""

import os
import subprocess
import sys
import textwrap
import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=300, suite="base-a-test-cpu")

_PRELUDE = textwrap.dedent(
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
    sys.modules["torch"] = type(sys)("torch")
    sys.modules["torch"].Tensor = object
    spec.loader.exec_module(ms)
    """
)

_DRAFTS = _PRELUDE + textwrap.dedent(
    """
    # Record each step's pick inputs (the gathered per-rank maxima and ids, the same
    # on every rank) through the argmax / take of the default path and through the
    # one-reduce pick of the lean one.
    REC = []

    def record(tag, a):
        jax.debug.callback(lambda v: REC.append((tag, str(v.dtype), np.asarray(v).tobytes())), a)

    _argmax, _take, _pick = jnp.argmax, jnp.take_along_axis, ms._pick_global

    def argmax(a, axis=None, **kw):
        if axis == 0:
            record("values", a)
        return _argmax(a, axis=axis, **kw)

    def take(a, i, axis=None, **kw):
        record("indices", a)
        return _take(a, i, axis=axis, **kw)

    def pick(values, indices):
        record("values", values)
        record("indices", indices)
        return _pick(values, indices)

    jnp.argmax, jnp.take_along_axis, ms._pick_global = argmax, take, pick

    W, V, D, R, G = 8, 64, 32, 16, 3
    S = V // W
    rng = np.random.default_rng(29)
    mesh = Mesh(np.array(jax.devices()[:W]), ("model",))
    put = lambda a, s: jax.device_put(a, NamedSharding(mesh, s))
    rank = put(jnp.arange(W, dtype=jnp.int32), P("model"))
    nan, inf = np.float32("nan"), np.float32("inf")

    def pattern(name):
        # The scores every row sees at every step (w = 0, w1 = e0, w2[:, 0] = them):
        # score = 0 + w2[v, 0], exactly.
        s = np.zeros(V, np.float32)
        if name == "random":
            return None
        if name == "tie_all":
            return s
        if name == "tie_across":
            s[:] = -1; s[3] = s[2 * S + 1] = s[5 * S + 7] = 5
        elif name == "tie_within":
            s[:] = -1; s[4 * S + 2] = s[4 * S + 6] = 7
        elif name == "neg_inf":
            s[:] = -inf
        elif name == "nan_one":
            s[:] = rng.standard_normal(V); s[3 * S + 5] = nan
        elif name == "nan_two":
            s[:] = rng.standard_normal(V); s[6 * S + 0] = nan; s[1 * S + 7] = nan
        elif name == "nan_all":
            s[:] = rng.standard_normal(V); s[np.arange(W) * S + rng.integers(0, S, W)] = nan
        elif name == "nan_inf":
            s[:] = -inf; s[2 * S + 3] = inf; s[7 * S + 1] = nan; s[7 * S + 2] = nan
        elif name == "huge":
            s[:] = -3e38; s[1 * S + 4] = 3e38; s[6 * S + 4] = 3e38
        elif name == "tiny":
            s[:] = 0; s[2 * S + 1] = 1e-45; s[5 * S + 6] = 1e-45; s[0] = -1e-45
        return s

    PATTERNS = ("random", "tie_all", "tie_across", "tie_within", "neg_inf", "nan_one",
                "nan_two", "nan_all", "nan_inf", "huge", "tiny")
    LEAN = {"la": dict(tail_lean_anchors=True), "lp": dict(tail_lean_pick=True),
            "la_lp": dict(tail_lean_anchors=True, tail_lean_pick=True)}
    checked = 0
    forms = []
    for fewer, drop in ((False, False), (True, False), (True, True)):
        for fp8 in (False, True):
            for sm in (False, True):
                forms.append((fewer, drop, fp8, sm, False, False, False))
    # The served row variants on the served form (fewer + drop + step major).
    for fp8, lr, pq, ag in ((False, False, False, True), (True, False, True, False),
                            (True, False, True, True), (True, True, False, False),
                            (False, True, False, False)):
        forms.append((True, True, fp8, True, lr, pq, ag))
    for form in forms:
        fewer, drop, fp8, sm, lr, pq, ag = form
        base = jax.jit(ms.make_markov(mesh, W, V, G, fewer, drop, fp8, sm, lr, pq, ag))
        arms = {k: jax.jit(ms.make_markov(mesh, W, V, G, fewer, drop, fp8, sm, lr, pq, ag, **kw))
                for k, kw in LEAN.items()}
        cases = [(bs, p) for bs in (1, 2, 4, 8) for p in PATTERNS] + [(16, "random"), (16, "nan_two")]
        if form[4:] != (False, False, False):
            cases = [(bs, p) for bs in (1, 8, 16) for p in ("random", "tie_across", "nan_two", "neg_inf")]
        for bs, name in cases:
            s = pattern(name)
            x = jnp.asarray(rng.standard_normal((W * bs * G, D)), jnp.bfloat16)
            if s is None:
                w = jnp.asarray(rng.standard_normal((V, D)) * 0.1, jnp.bfloat16)
                w1 = jnp.asarray(rng.standard_normal((V, R)), jnp.bfloat16)
                w2 = jnp.asarray(rng.standard_normal((V, R)) * 0.1, jnp.float32)
            else:
                w = jnp.zeros((V, D), jnp.bfloat16)
                w1 = jnp.zeros((V, R), jnp.bfloat16).at[:, 0].set(1)
                w2 = jnp.zeros((V, R), jnp.float32).at[:, 0].set(s)
            prev = rng.integers(0, V, W * bs).astype(np.int32)
            prev[0] = -1  # an invalid anchor (zero latent) rides too
            if lr and bs == 16:
                prev[1::2] = -1  # MARKOV_LIVE_ROWS: compact branch
            head = (put(w, P("model", None)),)
            if fp8:
                w8, ws = ms._rows_fp8(w)
                head = ((put(w8, P("model", None)), put(ws, P("model"))),)
            tail = (put(w1, P("model", None)), put(w2, P("model", None)))
            if fewer:
                tail = tail + (put(w1, P()),)
            if drop:
                tail = tail[1:]
            args = (put(x, P("model", None)), put(jnp.asarray(prev), P("model")), rank) + head + tail
            REC.clear()
            want = base(*args)
            jax.effects_barrier()
            want_rec = sorted(REC)
            assert want_rec, form
            for k, fn in arms.items():
                REC.clear()
                got = fn(*args)
                jax.effects_barrier()
                msg = f"{form} bs={bs} {name} {k}"
                assert got.dtype == want.dtype, msg
                np.testing.assert_array_equal(np.asarray(got), np.asarray(want), err_msg=msg)
                assert sorted(REC) == want_rec, msg
                checked += 1
            if bs == 8:
                args8 = args
            if bs == 16:
                args16 = args
        # Program structure: _ANCHORS drops one all-to-all where it engages and is the
        # default program where it falls back; _PICK changes the program.
        for bs_args, bs in ((args8, 8), (args16, 16)):
            t_base = base.lower(*bs_args).as_text()
            t_la = arms["la"].lower(*bs_args).as_text()
            t_lp = arms["lp"].lower(*bs_args).as_text()
            assert t_lp != t_base, (form, bs)
            if ag or (pq and bs >= 16):
                assert t_la == t_base, (form, bs)
            else:
                assert t_la.count("all_to_all") == t_base.count("all_to_all") - 1, (form, bs)
                assert "ui16" in t_la and "ui16" not in t_base, (form, bs)
    print("MARKOV_TAIL_LEAN_DRAFTS_OK", checked)
    """
)

_PICK = _PRELUDE + textwrap.dedent(
    """
    import re
    nan, inf = np.float32("nan"), np.float32("inf")
    pool = np.array([nan, -nan, inf, -inf, 0.0, -0.0, 1.0, -1.0, 2.0, 3e38, -3e38,
                     1e-45, -1e-45, 1.17549435e-38], np.float32)
    # A second NaN payload: argmax compares as floats, so payloads must not matter.
    nan2 = np.array([0x7FC12345], np.uint32).view(np.float32)[0]
    pool = np.concatenate([pool, [nan2]]).astype(np.float32)
    rng = np.random.default_rng(7)

    def today(values, indices):
        best = jnp.argmax(values, axis=0)
        return jnp.take_along_axis(indices, best[None], axis=0)[0]

    j_today, j_pick = jax.jit(today), jax.jit(ms._pick_global)
    checked = 0
    for W in (1, 2, 3, 8, 16):
        n = 50000
        values = pool[rng.integers(0, len(pool), (W, n))]
        # Columns with exact repeats of one value in several ranks.
        values[:, : n // 4] = pool[rng.integers(0, len(pool), (1, n // 4))]
        values[:, n // 4 : n // 2] = np.where(rng.random((W, n // 4)) < 0.5, values[:1, n // 4 : n // 2], -inf)
        for ids in ("monotone", "scrambled"):
            if ids == "monotone":
                indices = (np.arange(W)[:, None] * 1000 + rng.integers(0, 1000, (W, n))).astype(np.int32)
            else:
                # Not monotone in the axis position (a rank buffer out of mesh order):
                # the pick must still follow the axis position, as argmax does.
                indices = rng.integers(-2**31, 2**31 - 1, (W, n), dtype=np.int64).astype(np.int32)
            v, i = jnp.asarray(values), jnp.asarray(indices)
            want = np.asarray(j_today(v, i))
            for got in (j_pick(v, i), ms._pick_global(v, i)):
                assert got.dtype == jnp.int32, got.dtype
                np.testing.assert_array_equal(np.asarray(got), want, err_msg=f"{W} {ids}")
            # Under shard_map, as the op calls it (values/indices replicated per rank).
            checked += n
    # Hand cases: two NaNs pick the first; +-0 tie to the first; all -inf -> the first.
    for col, want in (([nan, nan2], 0), ([1.0, nan, nan], 1), ([-0.0, 0.0], 0), ([0.0, -0.0], 0),
                      ([-inf, -inf, -inf], 0), ([1.0, 2.0, 2.0], 1), ([inf, nan], 1)):
        v = jnp.asarray(np.array(col, np.float32)[:, None])
        i = jnp.asarray(np.arange(len(col), dtype=np.int32)[:, None] * 10 + 3)
        assert int(ms._pick_global(v, i)[0]) == want * 10 + 3, col
        assert int(today(v, i)[0]) == want * 10 + 3, col

    # The reducer is argmax's: the same comparisons and selects, in order, plus the
    # id select under argmax's position predicate.
    def region_ops(text):
        body = text[text.index("reducer("):]
        body = body[: body.index("stablehlo.return")]
        return re.findall(r"stablehlo\\.(compare\\s+\\w+|or|and|select)", body)

    v = jnp.zeros((8, 4), jnp.float32); i = jnp.zeros((8, 4), jnp.int32)
    a_ops = region_ops(jax.jit(lambda v: jnp.argmax(v, axis=0)).lower(v).as_text())
    p_ops = region_ops(jax.jit(ms._pick_global).lower(v, i).as_text())
    assert a_ops == ["compare GT", "compare NE", "or", "compare EQ", "compare LT", "and", "or",
                     "select", "select"], a_ops
    assert p_ops == a_ops + ["select"], p_ops
    print("MARKOV_TAIL_LEAN_PICK_OK", checked)
    """
)

_PACK = _PRELUDE + textwrap.dedent(
    """
    u = np.arange(65536, dtype=np.uint16)
    # Every u16 value as a low half and as a high half (ids with NaN, subnormal and
    # sign-bit halves among them), plus the signed extrema and -1.
    halves = np.stack([u, np.roll(u[::-1], 12345)], -1).reshape(-1)
    ids = np.concatenate([halves.view(np.int32), np.array([-1, -2**31, 2**31 - 1, 0], np.int32)])
    row = jax.jit(ms._pack_anchor_row, static_argnums=1)(jnp.asarray(ids), 2 * len(ids) + 6)
    assert row.dtype == jnp.uint16 and row.shape == (1, 2 * len(ids) + 6)
    assert not np.asarray(row)[0, 2 * len(ids):].any()
    back = jax.jit(ms._unpack_anchor_row, static_argnums=1)(row, len(ids))
    assert back.dtype == jnp.int32
    np.testing.assert_array_equal(np.asarray(back)[0].view(np.uint32), ids.view(np.uint32))
    np.testing.assert_array_equal(np.asarray(back)[0, : len(halves) // 2].view(np.uint16), halves)

    # Through the _ANCHORS gather itself: each rank packs its bs ids beside its bf16 rows,
    # the u16 rows travel in one all_to_all, and every rank recovers every rank's ids
    # (and rows) bit for bit. Record the ids the op unpacks from its own gather.
    REC = []
    _unpack = ms._unpack_anchor_row

    def unpack(row, bs):
        out = _unpack(row, bs)
        jax.debug.callback(lambda a: REC.append(np.asarray(a).copy()), out)
        return out

    ms._unpack_anchor_row = unpack
    W, V, D, R, G = 8, 64, 512, 16, 1
    bs = 256  # 2 * bs <= D
    mesh = Mesh(np.array(jax.devices()[:W]), ("model",))
    put = lambda a, s: jax.device_put(a, NamedSharding(mesh, s))
    fn = jax.jit(ms.make_markov(mesh, W, V, G, True, True, tail_lean_anchors=True))
    base = jax.jit(ms.make_markov(mesh, W, V, G, True, True))
    rng = np.random.default_rng(3)
    w = jnp.asarray(rng.standard_normal((V, D)) * 0.1, jnp.bfloat16)
    w1 = jnp.asarray(rng.standard_normal((V, R)), jnp.bfloat16)
    w2 = jnp.asarray(rng.standard_normal((V, R)) * 0.1, jnp.bfloat16)
    # Rows holding NaN / subnormal / -0 bf16 patterns travel as u16 too.
    xb = rng.integers(0, 65536, (W * bs * G, D)).astype(np.uint16)
    x = jax.lax.bitcast_convert_type(jnp.asarray(xb), jnp.bfloat16)
    total = 0
    for start in range(0, len(ids), W * bs):
        chunk = ids[start : start + W * bs]
        if len(chunk) < W * bs:
            chunk = np.concatenate([chunk, np.zeros(W * bs - len(chunk), np.int32)])
        args = (put(x, P("model", None)), put(jnp.asarray(chunk), P("model")),
                put(jnp.arange(W, dtype=jnp.int32), P("model")), put(w, P("model", None)),
                put(w2, P("model", None)), put(w1, P()))
        REC.clear()
        got = fn(*args)
        jax.effects_barrier()
        assert len(REC) == W, len(REC)
        for rec in REC:
            np.testing.assert_array_equal(rec.reshape(-1).view(np.uint32), chunk.view(np.uint32))
        np.testing.assert_array_equal(np.asarray(got), np.asarray(base(*args)))
        total += len(chunk)
    print("MARKOV_TAIL_LEAN_PACK_OK", total)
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
    for fp8 in (False, True):
        ms._build_op(8, 64, 32, 16, 3, True, True, fp8, True)
        ms._build_op(8, 64, 32, 16, 3, True, True, fp8, True, tail_lean_anchors=True)
        ms._build_op(8, 64, 32, 16, 3, True, True, fp8, True, tail_lean_pick=True)
        ms._build_op(8, 64, 32, 16, 3, True, True, fp8, True, tail_lean_anchors=True, tail_lean_pick=True)
    assert [n.endswith(s) for n, s in zip(names, ["_sm_fc6", "_sm_la_fc6", "_sm_lp_fc6", "_sm_la_lp_fc6"] * 2)] == [True] * 8, names
    assert len(set(names)) == 8, names
    assert [a[-2:] for a, _ in seen] == [(False, False), (True, False), (False, True), (True, True)] * 2, seen
    print("MARKOV_TAIL_LEAN_NAMES_OK")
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


class MarkovTailLeanTest(unittest.TestCase):
    def _check(self, code, marker):
        proc = _run(code)
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        self.assertIn(marker, proc.stdout, proc.stderr[-3000:])

    def test_drafts_and_pick_inputs_bitwise_equal(self):
        self._check(_DRAFTS, "MARKOV_TAIL_LEAN_DRAFTS_OK")

    def test_pick_equals_argmax_take_on_adversarial_columns(self):
        self._check(_PICK, "MARKOV_TAIL_LEAN_PICK_OK")

    def test_anchor_packing_round_trips_every_u16_half(self):
        self._check(_PACK, "MARKOV_TAIL_LEAN_PACK_OK")

    def test_op_names(self):
        self._check(_NAMES, "MARKOV_TAIL_LEAN_NAMES_OK")

    def test_public_entry_and_load_pass_the_same_keywords(self):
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
        main = tpu_envs.SGLANG_TPU_DSV41_MARKOV_TAIL_LEAN
        anchors = tpu_envs.SGLANG_TPU_DSV41_MARKOV_TAIL_LEAN_ANCHORS
        pick = tpu_envs.SGLANG_TPU_DSV41_MARKOV_TAIL_LEAN_PICK
        self.assertFalse(main.get())
        self.assertTrue(anchors.get())
        self.assertTrue(pick.get())
        states = [
            (False, True, True),
            (False, False, False),
            (True, True, True),
            (True, False, True),
            (True, True, False),
            (True, False, False),
        ]
        with (
            mock.patch.object(ms, "_build_op", side_effect=build),
            mock.patch.object(ms, "_fp8_head", return_value=False),
            mock.patch("torch.distributed.get_world_size", return_value=8),
        ):
            for m, a, p in states:
                with main.override(m), anchors.override(a), pick.override(p):
                    ms.sharded_drafts(
                        model, torch.zeros(6, 6), torch.zeros(2, dtype=torch.int32)
                    )
                    load = ms._tail_lean_kwargs()
                    self.assertEqual(load, seen[-1])
        self.assertEqual(
            seen,
            [
                {},
                {},
                {"tail_lean_anchors": True, "tail_lean_pick": True},
                {"tail_lean_pick": True},
                {"tail_lean_anchors": True},
                {},
            ],
        )


def test_tail_lean_logs_under_the_direct_tracer():
    """direct_compile sets torch.compiler._is_compiling_flag while tracing but runs
    Python: the per-bucket engagement line must still print (only Dynamo skips)."""
    import logging
    from unittest import mock

    import torch

    from sglang_tpu.models.deepseek_v41 import markov_shard

    markov_shard._LOGGED.discard(("tail_lean", "pick", True, "on", 3))
    records = []
    handler = logging.Handler()
    handler.emit = records.append
    markov_shard.logger.addHandler(handler)
    old = markov_shard.logger.level
    markov_shard.logger.setLevel(logging.INFO)
    try:
        with mock.patch.object(torch.compiler, "_is_compiling_flag", True):
            assert torch.compiler.is_compiling()
            markov_shard._log_tail("pick", True, "on", 3)
    finally:
        markov_shard.logger.removeHandler(handler)
        markov_shard.logger.setLevel(old)
    assert any(
        "site=markov_tail_lean part=pick used=True" in r.getMessage() for r in records
    )


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
