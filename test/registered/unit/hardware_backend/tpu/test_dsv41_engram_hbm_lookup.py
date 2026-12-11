"""The HBM-sharded Engram lookup (MXFP4: int32 word shard and word exchange;
FP8: uint8 shard and byte exchange) produces, on every rank, the int32 words
pack_rows builds from the full host byte table: ids on each rank's range
boundaries and in the last column, ids past the table and single -1 ids (zero
payload, invalid scale), ranks with fewer real tokens (-1 hash rows), padded
token buckets, 6 to 2048 tokens (both sides of the FP8 merged-exchange bound),
FP8 rows with a scale tail, and plans where some ranks own no column. The shard
plan gives every row exactly one owner and all ranks equal rows; an MXFP4
column whose scales are not whole words is refused. The boot self-test
passes on intact shards and names the owner of a corrupted shard row."""

import os
import subprocess
import sys
import textwrap
import unittest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=90, suite="base-a-test-cpu")

_CHECK = textwrap.dedent(
    """
    import os
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    import jax, numpy as np, torch
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    from sglang_tpu.models.deepseek_v41 import engram_hbm
    from sglang_tpu.models.deepseek_v41.engram_host import pack_rows

    W, BLOCK = 8, 32
    mesh = Mesh(np.array(jax.devices()[:W]), ("model",))
    rng = np.random.default_rng(0)

    def table(bounds, dim, mxfp4):
        n = bounds[-1]
        width = dim // 2 if mxfp4 else dim
        weight = torch.from_numpy(rng.integers(0, 256, (n, width), dtype=np.uint8))
        # Scales avoid 255, so a wrongly invalidated row cannot pass.
        scale = torch.from_numpy(rng.integers(0, 255, (n, dim // BLOCK), dtype=np.uint8))
        return (weight if mxfp4 else weight.view(torch.float8_e4m3fn)), scale

    def hashes(plan, tokens):
        bounds = plan.column_bounds
        lo, hi = np.array(bounds[:-1]), np.array(bounds[1:])
        ids = rng.integers(lo, hi, size=(W, tokens, plan.num_cols))
        # Every rank's first and last row, in the column that holds it.
        edges = []
        for r in range(W):
            a, b = plan.col_starts[r], plan.col_starts[r + 1]
            if b > a:
                edges += [(a, bounds[a]), (b - 1, bounds[b] - 1)]
        for k, (col, row) in enumerate(edges):
            ids[k % W, (k // W) % tokens, col] = row
        ids[:, 0, -1] = bounds[-1] - 1
        # Ids past the table and single padding ids: zero rows, invalid scales.
        cells = rng.integers(0, tokens * plan.num_cols, size=(W, max(1, tokens // 8)))
        for r in range(W):
            flat = ids[r].reshape(-1)
            flat[cells[r][::2]] = bounds[-1] + 5
            flat[cells[r][1::2]] = -1
        return ids

    def check(bounds, dim, tokens, padded, counts, mxfp4, packed=False, sc=False,
              spread=False):
        plan = engram_hbm.plan_shards(bounds, W)
        weight, scale = table(bounds, dim, mxfp4)
        ids = hashes(plan, tokens)
        shards = [engram_hbm.upload_shard(weight, scale, plan=plan, rank=r,
                                          device="cpu", mxfp4=mxfp4, chunk_bytes=1000,
                                          packed=packed)
                  for r in range(W)]
        if packed:
            # The same words as the unpacked shard, rows laid out lane-dense.
            plain = [engram_hbm.upload_shard(weight, scale, plan=plan, rank=r,
                                             device="cpu", mxfp4=True, chunk_bytes=1000)
                     for r in range(W)]
            for (pt, ps), (ut, us) in zip(shards, plain):
                assert pt.shape == engram_hbm.packed_shape(plan.rows, ut.shape[1])
                assert ps.shape == engram_hbm.packed_shape(plan.rows, us.shape[1])
                assert torch.equal(pt.reshape(-1)[: ut.numel()], ut.reshape(-1))
                assert torch.equal(ps.reshape(-1)[: us.numel()], us.reshape(-1))
                assert (pt.reshape(-1)[ut.numel():] == 0).all()
                assert (ps.reshape(-1)[us.numel():] == -1).all()
        dtype = torch.int32 if mxfp4 else torch.uint8
        assert shards[0][0].dtype == shards[0][1].dtype == dtype
        sent = ids.copy()
        for r, n in enumerate(counts):
            sent[r, n:] = -1
        put = lambda a, s: jax.device_put(a, NamedSharding(mesh, s))
        fn = jax.jit(engram_hbm.make_lookup(
            mesh, plan, dim=dim, padded_tokens=padded, mxfp4=mxfp4, packed=packed,
            sparse_core=sc, spread_pad=spread))
        got = fn(
            put(sent.reshape(W * tokens, -1).astype(np.int32), P("model", None)),
            put(np.concatenate([s[0].numpy() for s in shards]), P("model", None)),
            put(np.concatenate([s[1].numpy() for s in shards]), P("model", None)),
            put(np.arange(W, dtype=np.int32)[:, None], P("model", None)),
        )
        got = np.asarray(got).reshape(W, -1)
        raw_words = (dim // 2 if mxfp4 else dim) // 4
        for r, n in enumerate(counts):
            want = pack_rows(weight, scale, torch.from_numpy(ids[r, :n]),
                             row_start=0, padded_tokens=padded, mxfp4=mxfp4).numpy()
            # pack_rows keeps a clipped row's payload under the invalid scale; the
            # lookup writes zero payload words for an id no rank owns.
            words = want.reshape(padded, -1)
            for t, c in zip(*np.nonzero((ids[r, :n] < 0) | (ids[r, :n] >= bounds[-1]))):
                words[t, c * raw_words : (c + 1) * raw_words] = 0
            np.testing.assert_array_equal(got[r], want, err_msg=f"rank {r}")

    def bounds_of(sizes):
        return tuple(int(x) for x in np.concatenate([[0], np.cumsum(sizes)]))

    # Uneven split (ranks 0 and 4 own nothing).
    uneven = bounds_of([211, 199, 223, 197, 227, 193])
    # Three columns per rank, as DSV4.1's 24 columns over 8 ranks.
    even = bounds_of(rng.integers(150, 300, 24))
    # dim 256 is DSV4.1's (8 scale bytes per column); MXFP4 rows are dim / 2
    # bytes of E2M1 pairs, same scales. FP8 dim 96: 18 scale bytes, a 2-byte tail.
    for mxfp4, dims in ((False, (96, 256)), (True, (128, 256))):
        for bounds, dim in zip((uneven, even), dims):
            for tokens, padded, counts in (
                (6, 6, [6] * W),
                (12, 16, [12, 0, 5, 12, 1, 12, 7, 3]),
                (48, 48, [48] * W),
                (64, 64, [60, 0, 5, 64, 1, 64, 7, 3]),
                (65, 72, [65, 65, 0, 65, 9, 65, 65, 65]),
                (512, 512, [512, 300, 512, 9, 512, 512, 0, 512]),
                (2048, 2048, [2048] * W),
            ):
                check(bounds, dim, tokens, padded, counts, mxfp4)
                if mxfp4:
                    check(bounds, dim, tokens, padded, counts, mxfp4, packed=True)
                    # Off TPU the SparseCore gather falls back to an XLA gather:
                    # this checks the plumbing; the kernel runs on TPU.
                    check(bounds, dim, tokens, padded, counts, mxfp4, packed=True,
                          sc=True)
                    # Spread pad rows read other rows, which stay masked, on
                    # every gather path.
                    for packed, sc in ((False, False), (True, False), (True, True)):
                        check(bounds, dim, tokens, padded, counts, mxfp4,
                              packed=packed, sc=sc, spread=True)

    plan = engram_hbm.plan_shards(uneven, W)
    try:
        engram_hbm.make_lookup(mesh, plan, dim=256, mxfp4=True, sparse_core=True)
        raise AssertionError("a SparseCore gather on unpacked shards was accepted")
    except ValueError as e:
        assert "packed" in str(e)
    try:
        engram_hbm.make_lookup(mesh, plan, dim=256, packed=True)
        raise AssertionError("a packed FP8 lookup was accepted")
    except ValueError as e:
        assert "MXFP4" in str(e)
    try:
        engram_hbm.make_lookup(mesh, plan, dim=96, mxfp4=True)
        raise AssertionError("MXFP4 dim 96 (3 scale bytes per column) was accepted")
    except ValueError as e:
        assert "whole words" in str(e)

    for bounds in (uneven, even, bounds_of([5, 1, 1, 7])):
        plan = engram_hbm.plan_shards(bounds, W)
        owners = np.zeros(bounds[-1], np.int64)
        for r in range(W):
            a, b = plan.row_range(r)
            assert b - a <= plan.rows, (r, a, b, plan.rows)
            owners[a:b] += 1
        assert (owners == 1).all(), owners
        assert plan.rows == max(plan.row_range(r)[1] - plan.row_range(r)[0]
                                for r in range(W))

    # Boot self-test: every owner's first and last rows through the lookup equal
    # the host table on every rank; a corrupted shard row names its owner.
    def sentinel(bounds, dim, mxfp4, corrupt=None, packed=False, tokens=2):
        plan = engram_hbm.plan_shards(bounds, W)
        weight, scale = table(bounds, dim, mxfp4)
        shards = [engram_hbm.upload_shard(weight, scale, plan=plan, rank=r,
                                          device="cpu", mxfp4=mxfp4, packed=packed)
                  for r in range(W)]
        if corrupt is not None:
            shards[corrupt][0][0, 0] += 1  # that owner's first owned row
        ids = engram_hbm.sentinel_ids(plan, tokens)
        assert ids.shape == (max(2, tokens), plan.num_cols)
        put = lambda a, s: jax.device_put(a, NamedSharding(mesh, s))
        fn = jax.jit(engram_hbm.make_lookup(mesh, plan, dim=dim, mxfp4=mxfp4,
                                            packed=packed, sparse_core=packed))
        got = fn(
            put(np.tile(ids, (W, 1)), P("model", None)),
            put(np.concatenate([s[0].numpy() for s in shards]), P("model", None)),
            put(np.concatenate([s[1].numpy() for s in shards]), P("model", None)),
            put(np.arange(W, dtype=np.int32)[:, None], P("model", None)),
        )
        got = np.asarray(got).reshape(W, -1)
        for r in range(W):
            engram_hbm.check_sentinel_rows(
                torch.from_numpy(got[r].copy()), ids=ids, weight=weight, scale=scale,
                plan=plan, mxfp4=mxfp4, layer=1)

    for mxfp4, dim in ((False, 96), (True, 256)):
        sentinel(uneven, dim, mxfp4)
        # Rank 3 owns column 2 of the uneven plan (ranks 0 and 4 own none).
        try:
            sentinel(uneven, dim, mxfp4, corrupt=3)
            raise AssertionError("a corrupted shard passed the self-test")
        except RuntimeError as e:
            # 410 = 211 + 199, column 2's first row; its last row is intact.
            assert str(e).endswith("owner 3 column 2 row 410"), str(e)
    # The SparseCore path's boot check: packed shards, sentinels padded to the
    # SC threshold (repeated rows; a corrupted row is reported at each repeat).
    sentinel(uneven, 256, True, packed=True, tokens=256)
    try:
        sentinel(uneven, 256, True, corrupt=3, packed=True, tokens=256)
        raise AssertionError("a corrupted packed shard passed the self-test")
    except RuntimeError as e:
        assert "owner 3 column 2 row 410" in str(e), str(e)
    print("ENGRAM_HBM_OK")
    """
)


_SC_SELECT_CHECK = textwrap.dedent(
    """
    import os
    os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count=8"
    # With a TPU lowering target (as during the served op's CPU export) the
    # SparseCore path is chosen even though JAX's default backend is the CPU.
    import sys, types
    import jax, jax.numpy as jnp, numpy as np
    from unittest import mock
    calls = []
    stub = types.ModuleType("sglang_tpu.moe.pallas.sparse_core.ragged_gather_v2")
    def ragged_gather_v2(x, idx, start, end):
        calls.append(int(idx.shape[0]))
        return jnp.take(x, idx, axis=0)
    stub.ragged_gather_v2 = ragged_gather_v2
    sys.modules[stub.__name__] = stub
    from sglang_tpu.models.deepseek_v41 import engram_hbm
    table = jnp.arange(40 * 128, dtype=jnp.int32).reshape(40, 128)
    row = jnp.array([0, 5, 159, 77], jnp.int32)
    plain = engram_hbm.gather_packed(table, row, 32, sparse_core=False)
    SC = types.SimpleNamespace(sparse_core=object())
    with mock.patch("sglang_tpu.pallas_export.get_tpu_info_or_none", return_value=SC):
        got = engram_hbm.gather_packed(table, row, 32, sparse_core=True)
    assert calls == [4], calls
    assert np.array_equal(np.asarray(got), np.asarray(plain))
    assert np.array_equal(np.asarray(plain), np.asarray(table).reshape(-1, 32)[np.asarray(row)])
    with mock.patch("sglang_tpu.pallas_export.get_tpu_info_or_none", return_value=None):
        engram_hbm.gather_packed(table, row, 32, sparse_core=True)
    assert calls == [4], calls
    # A target without SparseCores, and an empty lookup, keep the XLA gather.
    with mock.patch("sglang_tpu.pallas_export.get_tpu_info_or_none",
                    return_value=types.SimpleNamespace(sparse_core=None)):
        engram_hbm.gather_packed(table, row, 32, sparse_core=True)
    with mock.patch("sglang_tpu.pallas_export.get_tpu_info_or_none", return_value=SC):
        engram_hbm.gather_packed(table, jnp.zeros((0,), jnp.int32), 32, sparse_core=True)
    assert calls == [4], calls

    # The threshold: programs with fewer hash rows per rank than sc_min_tokens
    # keep the TensorCore gather (payload and scales: 2 gathers per program).
    from jax.sharding import Mesh, NamedSharding, PartitionSpec as P
    W = 8
    mesh = Mesh(np.array(jax.devices()[:W]), ("model",))
    bounds = tuple(int(x) for x in np.concatenate([[0], np.cumsum([64] * 24)]))
    plan = engram_hbm.plan_shards(bounds, W)
    words = engram_hbm.packed_shape(plan.rows, 32)
    swords = engram_hbm.packed_shape(plan.rows, 2)
    put = lambda a: jax.device_put(a, NamedSharding(mesh, P("model", None)))
    tab = put(np.zeros((W * words[0], 128), np.int32))
    sc = put(np.zeros((W * swords[0], 128), np.int32))
    rk = put(np.arange(W, dtype=np.int32)[:, None])
    for tokens, want in ((4, 0), (8, 2)):
        calls.clear()
        fn = engram_hbm.make_lookup(mesh, plan, dim=256, mxfp4=True, packed=True,
                                    sparse_core=True, sc_min_tokens=8)
        with mock.patch("sglang_tpu.pallas_export.get_tpu_info_or_none",
                        return_value=types.SimpleNamespace(sparse_core=object())):
            jax.jit(fn).lower(put(np.zeros((W * tokens, 24), np.int32)), tab, sc, rk)
        assert len(calls) == want, (tokens, calls)

    # Spread pad: an all-idle program (every hash row -1) sends the SparseCore
    # N copies of lane row 0 unspread; spread, no lane row repeats more often
    # than the wrap of N slots at the spread stride over the table forces.
    seen = []
    def ragged_gather_v2(x, idx, start, end):
        calls.append(int(idx.shape[0]))
        jax.debug.callback(lambda i: seen.append(np.asarray(i)), idx)
        return jnp.take(x, idx, axis=0)
    stub.ragged_gather_v2 = ragged_gather_v2
    tokens = 16
    # Nonzero, valid-looking shard words: every row a spread slot reads would
    # leak into the output if the mask missed it.
    tab_nz = put((np.arange(W * words[0] * 128, dtype=np.int32) % 997 + 1).reshape(-1, 128))
    sc_nz = put((np.arange(W * swords[0] * 128, dtype=np.int32) % 97 + 1).reshape(-1, 128))
    for spread in (False, True):
        seen.clear()
        fn = engram_hbm.make_lookup(mesh, plan, dim=256, mxfp4=True, packed=True,
                                    sparse_core=True, spread_pad=spread)
        with mock.patch("sglang_tpu.pallas_export.get_tpu_info_or_none",
                        return_value=types.SimpleNamespace(sparse_core=object())):
            out = jax.block_until_ready(jax.jit(fn)(
                put(np.full((W * tokens, 24), -1, np.int32)), tab_nz, sc_nz, rk))
        # Idle-rank -1 rows stay masked: zero payload words, invalid scale words.
        out = np.asarray(out).reshape(W * tokens, 24 * (32 + 2))
        assert (out[:, : 24 * 32] == 0).all() and (out[:, 24 * 32 :] == -1).all(), spread
        assert len(seen) == 2 * W, len(seen)
        n = seen[0].size
        for idx in seen:
            top = np.bincount(idx).max()
            if spread:
                stride = 128 // 2  # the scale table's rows per lane row
                assert top <= -(-n * stride // plan.rows), (top, n, plan.rows)
            else:
                assert top == n and idx.max() == 0, (top, n)
    print("SC_SELECT_OK")
    """
)


class EngramHbmLookupTest(unittest.TestCase):
    def test_sparse_core_selected_by_lowering_target(self):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))
        env = dict(os.environ, JAX_PLATFORMS="cpu")
        env["PYTHONPATH"] = os.pathsep.join(
            [os.path.join(root, "python"), root, env.get("PYTHONPATH", "")]
        )
        proc = subprocess.run(
            [sys.executable, "-c", _SC_SELECT_CHECK],
            capture_output=True,
            text=True,
            timeout=300,
            env=env,
        )
        self.assertIn("SC_SELECT_OK", proc.stdout, proc.stderr[-3000:])

    def test_sharded_lookup_equals_pack_rows(self):
        root = os.path.abspath(os.path.join(os.path.dirname(__file__), *[".."] * 5))
        env = dict(os.environ, JAX_PLATFORMS="cpu")
        env["PYTHONPATH"] = os.pathsep.join(
            [os.path.join(root, "python"), root, env.get("PYTHONPATH", "")]
        )
        proc = subprocess.run(
            [sys.executable, "-c", _CHECK],
            capture_output=True,
            text=True,
            timeout=600,
            env=env,
        )
        self.assertIn("ENGRAM_HBM_OK", proc.stdout, proc.stderr[-3000:])


if __name__ == "__main__":
    unittest.main()
