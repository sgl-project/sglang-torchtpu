"""SGLANG_TPU_DSV41_MARKOV_LIVE_ROWS: the sharded DSpark Markov drafts that score
only the DP-global live rows (dead rows marked by anchor id -1) are bitwise equal to
the default drafts on every live row, on CPU, for every op form (default, fewer
collectives, fewer + dropped w1 slice), both heads (BF16, FP8 slice) and both row
orders (row-major, STEP_MAJOR), in both branches (live rows fit in half the gathered
rows / they do not) and with ties; the compact branch really runs (dead rows outside
the selection come back zero) and only at buckets >= 16; a live row's input moves its
drafts while an unselected dead row's input moves none; the op name gains ``_lr``; and
the public entries mask dead rows only when the flag is on."""

import os
import subprocess
import sys
import textwrap
import unittest
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=240, suite="base-a-test-cpu")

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
    assert ms._LIVE_ROWS_MIN_BS == 16

    W, V, D, R, G = int(sys.argv[2]), 64, 32, 16, 3
    mesh = Mesh(np.array(jax.devices()[:W]), ("model",))
    shard = lambda a, s: jax.device_put(a, NamedSharding(mesh, s))
    rng = np.random.default_rng(11)
    checked = compact_seen = 0

    def live_mask(counts, bs):
        if counts == "strided":
            # Not a per-rank prefix: every third row (slot 0 of rank 0 dead).
            return np.array([k % 3 == 2 for k in range(W * bs)])
        return np.array([i < c for c in counts for i in range(bs)])

    # (bs, per-rank live counts, case); bs 16 -> cap 64 of 128 gathered rows.
    CASES = (
        (16, [16, 10, 8, 6, 8, 5, 7, 4], "compact"),   # 64 live: compact branch
        (16, [16, 3, 0, 1, 0, 2, 0, 9], "compact"),    # 31 live, idle ranks
        (16, "strided", "compact"),                    # 42 live, scattered slots
        (16, [0] * 8, "compact"),                      # no live row at all
        (16, [16, 16, 16, 16, 1, 0, 0, 0], "full"),    # 65 live: full branch
        (16, [16] * 8, "full"),
        (16, [9, 9, 9, 9, 9, 9, 9, 9], "tie"),         # 72 live, equal scores
        (16, [8, 8, 8, 8, 8, 8, 8, 8], "tie"),         # 64 live, equal scores
        (8, [3, 1, 0, 2, 0, 0, 1, 0], "small"),        # below the bucket floor
    )
    # Counts are per rank at W = 8; repeating them keeps every case on its side of nb // 2.
    CASES = tuple((bs, c if isinstance(c, str) else c * (W // 8), case) for bs, c, case in CASES)
    if W == 16:  # odd and host-skewed counts the repetition can't make (cap = 128 at bs 16)
        CASES += (
            (16, [0] * 15 + [1], "compact"),          # 1 live, only rank 15
            (16, [16] * 8 + [0] * 8, "compact"),      # 128 live = cap, upper host dead
            (16, [16] * 8 + [1] + [0] * 7, "full"),   # 129 live = cap + 1
        )
    for fewer, drop in ((False, False), (True, False), (True, True)):
        for fp8 in (False, True):
            for sm in (False, True):
                off = jax.jit(ms.make_markov(mesh, W, V, G, fewer, drop, fp8, sm))
                on = jax.jit(ms.make_markov(mesh, W, V, G, fewer, drop, fp8, sm, True))
                for bs, counts, case in CASES:
                    x = np.asarray(rng.standard_normal((W * bs * G, D)), np.float32)
                    w = jnp.asarray(rng.standard_normal((V, D)) * 0.1, jnp.bfloat16)
                    w1 = jnp.asarray(rng.standard_normal((V, R)), jnp.bfloat16)
                    w2 = jnp.asarray(rng.standard_normal((V, R)) * 0.1, jnp.float32)
                    prev = rng.integers(0, V, W * bs).astype(np.int32)
                    if case == "tie":
                        w = jnp.zeros_like(w)
                        w2 = jnp.zeros_like(w2)
                    live = live_mask(counts, bs)
                    head = (shard(w, P("model", None)),)
                    if fp8:
                        w8, ws = ms._rows_fp8(w)
                        head = ((shard(w8, P("model", None)), shard(ws, P("model"))),)
                    tail = (shard(w1, P("model", None)), shard(w2, P("model", None)))
                    if fewer:
                        tail = tail + (shard(w1, P()),)
                    if drop:
                        tail = tail[1:]
                    rank = shard(jnp.arange(W, dtype=jnp.int32), P("model"))
                    def run(fn, xs, ids):
                        return np.asarray(fn(shard(jnp.asarray(xs, jnp.bfloat16), P("model", None)),
                                             shard(jnp.asarray(ids), P("model")), rank, *head, *tail))
                    masked = np.where(live, prev, -1).astype(np.int32)
                    want = run(off, x, prev)
                    got = run(on, x, masked)
                    tag = f"{fewer} {drop} {fp8} {sm} {bs} {counts}"
                    np.testing.assert_array_equal(got[live], want[live], err_msg=tag)
                    if case == "tie":
                        assert (got[live] == 0).all(), tag
                    n_live, nb = int(live.sum()), W * bs
                    if case == "compact":
                        # The compact branch scatters into zeros: exactly the dead rows
                        # outside the selection (live rows, then dead rows in row order,
                        # up to nb // 2) come back zero, while the full path scores them.
                        dead = np.flatnonzero(~live)
                        unselected = dead[nb // 2 - n_live:]
                        assert len(unselected) == nb - nb // 2, tag
                        assert (got[unselected] == 0).all(), tag
                        full = run(off, x, masked)
                        assert (full[unselected] != 0).any(), tag
                        compact_seen += 1
                        if n_live:
                            # A live row's input moves its drafts, for the last live
                            # row too (its selection slot is not its row index) ...
                            for r in (int(np.flatnonzero(live)[0]), int(np.flatnonzero(live)[-1])):
                                x2 = x.copy(); x2[r * G:(r + 1) * G] *= -3.0
                                moved = run(on, x2, masked)
                                assert not np.array_equal(moved[r], got[r]), (tag, r)
                            # ... a selected dead row (scored, then unused) moves no
                            # live draft ...
                            if n_live < nb // 2:
                                hot = int(dead[0])
                                x4 = x.copy(); x4[hot * G:(hot + 1) * G] *= -3.0
                                np.testing.assert_array_equal(run(on, x4, masked)[live], got[live], err_msg=tag)
                            # ... an unselected dead row's input moves no live draft
                            # (selection: live rows, then dead rows in row order).
                            cold = int(unselected[0])
                            x3 = x.copy(); x3[cold * G:(cold + 1) * G] *= -3.0
                            still = run(on, x3, masked)
                            np.testing.assert_array_equal(still[live], got[live], err_msg=tag)
                            assert (still[cold] == 0).all(), tag
                    checked += 1
                args = (shard(jnp.zeros((W * 16 * G, D), jnp.bfloat16), P("model", None)),
                        shard(jnp.zeros((W * 16,), jnp.int32), P("model")), rank, *head, *tail)
                small = (shard(jnp.zeros((W * 8 * G, D), jnp.bfloat16), P("model", None)),
                         shard(jnp.zeros((W * 8,), jnp.int32), P("model")), rank, *head, *tail)
                # Engagement: the cond is in the bucket-16 program only.
                assert on.lower(*args).as_text() != off.lower(*args).as_text()
                assert on.lower(*small).as_text() == off.lower(*small).as_text()
    print("MARKOV_LIVE_ROWS_OK", checked, compact_seen)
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
    mesh_obj = object()
    pallas.get_pallas_mesh = lambda *a: mesh_obj
    checked = []
    mesh_check = types.ModuleType("sglang_tpu.models.deepseek_v41.fused_ep_mesh_check")
    # Same keyword-only signature as the real check; records (exports so far, mesh, site, chips).
    mesh_check.check_pallas_mesh = lambda mesh, *, site, whole_chips: checked.append(
        (len(names), mesh, site, whole_chips)
    )
    for mod in ("sglang_tpu", "sglang_tpu.models", "sglang_tpu.models.deepseek_v41",
                "torch_tpu", "torch_tpu._internal"):
        sys.modules[mod] = types.ModuleType(mod)
    sys.modules["sglang_tpu.pallas_jax_op"] = export
    sys.modules[mesh_check.__name__] = mesh_check
    sys.modules["sglang_tpu.models.deepseek_v41"].fused_ep_mesh_check = mesh_check
    sys.modules["torch_tpu._internal.pallas"] = pallas
    spec = importlib.util.spec_from_file_location("markov_shard", sys.argv[1])
    ms = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(ms)
    built = []
    real = ms.make_markov
    ms.make_markov = lambda *a, **k: built.append(a[8]) or real(*a, **k)
    forms = [(f, d, f8, sm) for f, d in ((False, False), (True, False), (True, True))
             for f8 in (False, True) for sm in (False, True)]
    for f, d, f8, sm in forms:
        ms._build_op(8, 64, 32, 16, 3, f, d, f8, *((True,) if sm else ()))
        ms._build_op(8, 64, 32, 16, 3, f, d, f8, *((True,) if sm else ()), live_rows=True)
    assert built == [False, True] * len(forms), built
    assert ["_lr" in n for n in names] == [False, True] * len(forms), names
    for off, on in zip(names[::2], names[1::2]):
        stem = off.rsplit("_fc", 1)[0] if off.endswith(("_fc", "_fc6")) else off
        assert on == stem + "_lr" + off[len(stem):], (off, on)
    assert len(set(names)) == 2 * len(forms), names
    # One check per built op, on its mesh, before that op's export.
    assert checked == [(i, mesh_obj, "markov", False) for i in range(len(names))], checked
    print("MARKOV_LIVE_ROWS_NAMES_OK")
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


def _run(code, *args):
    return subprocess.run(
        [sys.executable, "-c", code, _module_path(), *args],
        capture_output=True,
        text=True,
        timeout=900,
        stdin=subprocess.DEVNULL,
    )


class MarkovLiveRowsTest(unittest.TestCase):
    def test_live_drafts_bitwise_equal_in_both_branches(self):
        for world in (8, 16):  # EP8 (one host) and EP16 (2x2x2) ranks
            with self.subTest(world=world):
                proc = _run(_CHECK, str(world))
                self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
                # 3 op forms x 2 heads x 2 orders x 9 cases (12 at W 16); 4 (6) compact.
                want = "108 48" if world == 8 else "144 72"
                self.assertIn(
                    f"MARKOV_LIVE_ROWS_OK {want}", proc.stdout, proc.stderr[-3000:]
                )

    def test_op_name_carries_the_flag(self):
        proc = _run(_NAMES)
        self.assertEqual(proc.returncode, 0, proc.stderr[-3000:])
        self.assertIn("MARKOV_LIVE_ROWS_NAMES_OK", proc.stdout, proc.stderr[-3000:])

    def _model(self, ms):
        import torch

        head = mock.Mock(vocab_size=64)
        setattr(head, ms._FEWER, False)
        setattr(head, ms._W1, torch.zeros(8, 4, dtype=torch.bfloat16))
        setattr(head, ms._W2, torch.zeros(8, 4, dtype=torch.bfloat16))
        setattr(head, ms._RANK, torch.zeros(1, dtype=torch.int32))
        model = mock.Mock(markov_head=head, gamma=3)
        model.lm_head.weight = torch.zeros(8, 6, dtype=torch.bfloat16)
        return model

    def test_public_entry_masks_dead_rows_only_when_on(self):
        import torch

        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import markov_shard as ms

        calls = []

        def build(*key, **kw):
            def op(x, prev, *rest):
                calls.append((key, kw, prev.clone()))
                return torch.zeros(prev.shape[0], 3, dtype=torch.int32)

            return op

        model = self._model(ms)
        prev = torch.arange(16, dtype=torch.int32) + 5
        live = torch.arange(16) % 2 == 0
        flag = tpu_envs.SGLANG_TPU_DSV41_MARKOV_LIVE_ROWS
        with (
            mock.patch.object(ms, "_build_op", side_effect=build),
            mock.patch.object(ms, "_fp8_head", return_value=False),
            mock.patch("torch.distributed.get_world_size", return_value=8),
        ):
            with flag.override(False):
                ms.sharded_drafts(model, torch.zeros(48, 6), prev, live=live)
            with flag.override(True):
                ms.sharded_drafts(model, torch.zeros(48, 6), prev, live=live)
                ms.sharded_drafts(model, torch.zeros(48, 6), prev)
                # Below the bucket floor the op does not compact: ids stay plain.
                ms.sharded_drafts(model, torch.zeros(24, 6), prev[:8], live=live[:8])
        (k0, kw0, p0), (k1, kw1, p1), (k2, kw2, p2), (k3, kw3, p3) = calls
        self.assertEqual(kw0, {})
        self.assertEqual(kw1, {"live_rows": True})
        self.assertEqual(k0, k1)
        plain = list(range(5, 21))
        self.assertEqual(p0.tolist(), plain)
        self.assertEqual(
            p1.tolist(), [v if i % 2 == 0 else -1 for i, v in enumerate(plain)]
        )
        # No mask handed in: every row counts as live.
        self.assertEqual(p2.tolist(), plain)
        self.assertEqual(p3.tolist(), plain[:8])

    def test_dspark_forward_hands_the_block_live_rows_to_the_drafts(self):
        import torch

        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import dspark, markov_shard

        bs, width, hidden_size, gamma = 4, 3, 8, 2
        seen = []

        def drafts(model, normed, prev, *, out_dtype=None, live=None):
            seen.append(None if live is None else live.tolist())
            return torch.zeros(prev.shape[0], gamma, dtype=torch.int32)

        model = mock.Mock(gamma=gamma, sample_from_anchor=False)
        model.collapse_hc_head = lambda rows: rows
        model.stages = [mock.Mock(norm=lambda rows: rows)]
        setattr(model, dspark.EMITS_VERIFY_TOKENS_ATTR, False)
        out = mock.Mock(hidden_states=torch.ones(bs * width, hidden_size))
        batch = mock.Mock(
            forward_mode=ForwardMode.TARGET_VERIFY,
            extend_seq_lens=torch.tensor([width, 0, width, 0], dtype=torch.int32),
            batch_size=bs,
        )
        batch.spec_info.draft_token_num = width
        ids = torch.zeros(bs * width, dtype=torch.int64)
        flag = tpu_envs.SGLANG_TPU_DSV41_MARKOV_LIVE_ROWS
        with (
            mock.patch.object(markov_shard, "applies", return_value=True),
            mock.patch.object(markov_shard, "sharded_drafts", side_effect=drafts),
        ):
            for on in (False, True):
                with flag.override(on):
                    dspark.dspark_forward(lambda *a, **k: out, model, ids, None, batch)
        self.assertEqual(seen, [None, [True, False, True, False]])

    def test_block_live_rows(self):
        import torch

        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.models.deepseek_v41 import dspark

        lens = torch.tensor([4, 0, 4, 0], dtype=torch.int32)
        verify = mock.Mock(
            forward_mode=ForwardMode.TARGET_VERIFY, extend_seq_lens=lens, batch_size=4
        )
        flag = tpu_envs.SGLANG_TPU_DSV41_MARKOV_LIVE_ROWS
        with flag.override(False):
            self.assertIsNone(dspark._block_live_rows(verify))
        with flag.override(True):
            self.assertEqual(
                dspark._block_live_rows(verify).tolist(), [True, False, True, False]
            )
            extend = mock.Mock(
                forward_mode=ForwardMode.EXTEND, extend_seq_lens=lens, batch_size=4
            )
            self.assertIsNone(dspark._block_live_rows(extend))
            unset = mock.Mock(
                forward_mode=ForwardMode.TARGET_VERIFY,
                extend_seq_lens=None,
                batch_size=4,
            )
            self.assertIsNone(dspark._block_live_rows(unset))
            short = mock.Mock(
                forward_mode=ForwardMode.TARGET_VERIFY,
                extend_seq_lens=lens,
                batch_size=8,
            )
            self.assertIsNone(dspark._block_live_rows(short))


if __name__ == "__main__":
    unittest.main()
