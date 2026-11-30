"""The HBM-sharded Engram lookup (MXFP4: int32 word shard and word exchange;
FP8: uint8 shard and byte exchange) produces, on every rank, the int32 words
pack_rows builds from the full host byte table: ids on each rank's range
boundaries and in the last column, ids past the table and single -1 ids (zero
payload, invalid scale), ranks with fewer real tokens (-1 hash rows), padded
token buckets, 6 to 2048 tokens (both sides of the FP8 merged-exchange bound),
FP8 rows with a scale tail, and plans where some ranks own no column. The shard
plan gives every row exactly one owner and all ranks equal rows; an MXFP4
column whose scales are not whole words is refused."""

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

    def check(bounds, dim, tokens, padded, counts, mxfp4):
        plan = engram_hbm.plan_shards(bounds, W)
        weight, scale = table(bounds, dim, mxfp4)
        ids = hashes(plan, tokens)
        shards = [engram_hbm.upload_shard(weight, scale, plan=plan, rank=r,
                                          device="cpu", mxfp4=mxfp4, chunk_bytes=1000)
                  for r in range(W)]
        dtype = torch.int32 if mxfp4 else torch.uint8
        assert shards[0][0].dtype == shards[0][1].dtype == dtype
        sent = ids.copy()
        for r, n in enumerate(counts):
            sent[r, n:] = -1
        put = lambda a, s: jax.device_put(a, NamedSharding(mesh, s))
        fn = jax.jit(engram_hbm.make_lookup(
            mesh, plan, dim=dim, padded_tokens=padded, mxfp4=mxfp4))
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

    plan = engram_hbm.plan_shards(uneven, W)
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
    print("ENGRAM_HBM_OK")
    """
)


class EngramHbmLookupTest(unittest.TestCase):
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
