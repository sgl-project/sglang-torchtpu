"""kernels/mla_shard_gather.py in Pallas TPU interpret mode on CPU devices.

The scratch gather must leave every live page of the batch on every device, with
no race between its remote copies, for 4 and 8 devices and these page layouts:
scattered pages, a shared prefix, a cached prefix far from the new pages, a
window-limited look-back, one page (roles owning nothing) and long runs of
consecutive pages; also with an ordering operand (``order=``, never read). Each
device count runs in a child process, since the CPU
device count is fixed when JAX starts. On hardware:
test/registered/tpu/unit/test_dsa_kv_shard.py.
"""

import os
import subprocess
import sys
import unittest

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

_PAGE = 128
_LOCAL_PAGES = 24
_CHILD_FLAG = "--interpret-child"


def _batch(page_lists, kv_lens, q_lens):
    """Page table, lengths and distribution of a batch plus one padding row."""
    import numpy as np

    pages_per_seq = max(len(p) for p in page_lists) + 2
    n = len(page_lists)
    table = np.zeros((n + 1, pages_per_seq), np.int32)
    cu = np.zeros(n + 2, np.int32)
    for s, pages in enumerate(page_lists):
        table[s, : len(pages)] = pages
        cu[s + 1] = cu[s] + q_lens[s]
    table[-1] = table[0]
    cu[-1] = cu[-2] + 1
    return dict(
        page_indices=table.reshape(-1),
        kv_lens=np.asarray(list(kv_lens) + [1], np.int32),
        cu_q_lens=cu,
        distribution=np.asarray([0, 0, n], np.int32),
        requests=list(zip(page_lists, kv_lens, q_lens)),
    )


def _live_pages(b, window):
    out = set()
    for pages, kv, q in b["requests"]:
        first = max(0, kv - q - (window - 1)) // _PAGE if window else 0
        out |= set(pages[first : -(-kv // _PAGE)])
    return sorted(out)


def _cases(world):
    import numpy as np

    pool = world * _LOCAL_PAGES
    perm = [int(v) for v in 1 + np.random.default_rng(0).permutation(pool - 1)]
    prefix = list(range(1, 9))
    return {
        "scattered": (_batch([perm[:10], perm[10:13]], [1200, 300], [100, 40]), 0),
        "shared prefix": (
            _batch([prefix + [40, 41], prefix + [60]], [1200, 1100], [50, 30]),
            0,
        ),
        "cached prefix, far new pages": (
            _batch([prefix + list(range(pool - 3, pool))], [1400], [300]),
            0,
        ),
        "window": (_batch([perm[:12], perm[20:22]], [1500, 200], [5, 3]), 256),
        "one page, roles owning nothing": (_batch([[7]], [100], [100]), 0),
        "long runs": (
            _batch(
                [list(range(1, 1 + 13 * world)), list(range(4 * world, 10 * world))],
                [13 * world * _PAGE, 6 * world * _PAGE],
                [64, 32],
            ),
            0,
        ),
    }


def _child(world):
    """Gather every case on ``world`` CPU devices; exit non-zero on a mismatch or race."""
    import functools

    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import NamedSharding
    from jax.sharding import PartitionSpec as P

    assert jax.device_count() == world, jax.devices()
    interpret = pltpu.InterpretParams(detect_races=True)
    pl.pallas_call = functools.partial(pl.pallas_call, interpret=interpret)
    from sglang_tpu.kernels import mla_shard_gather as msg

    pool = world * _LOCAL_PAGES
    rng = np.random.default_rng(1)
    nope = rng.integers(0, 255, (pool, _PAGE, 4, 128), dtype=np.uint8)
    rope = rng.integers(0, 255, (pool, _PAGE // 4, 4, 128), dtype=np.uint8)
    index = rng.integers(0, 255, (pool, _PAGE // 4, 4, 256), dtype=np.uint8)
    local = [np.stack([x[r::world] for r in range(world)]) for x in (nope, rope, index)]
    roles = np.arange(world, dtype=np.int32)[:, None]
    mesh = jax.make_mesh((world,), ("model",))
    shard = NamedSharding(mesh, P("model"))
    failures = []
    for name, (b, window) in _cases(world).items():
        meta = [
            np.stack([b[k]] * world)
            for k in ("page_indices", "kv_lens", "cu_q_lens", "distribution")
        ]

        def per_device(n_, r_, i_, pt, kv, cu, dist, role, window=window):
            pages, counts = msg.live_shard_pages(
                pt[0], kv[0], cu[0], dist[0], role[0], shards=world,
                page_size=_PAGE, local_pages=_LOCAL_PAGES, window=window,
            )  # fmt: skip
            outs = msg.shard_page_gather(
                (n_[0], r_[0]), pages, counts, role[0], shards=world
            )
            outs += msg.shard_page_gather(
                (i_[0],), pages, counts, role[0], shards=world, collective_id=11
            )
            outs += msg.shard_page_gather(
                (n_[0], r_[0]), pages, counts, role[0], shards=world,
                order=role[0].astype(jnp.float32),
            )  # fmt: skip
            return tuple(o[None] for o in outs)

        fn = jax.jit(
            jax.shard_map(
                per_device,
                mesh=mesh,
                in_specs=(P("model"),) * 8,
                out_specs=(P("model"),) * 5,
                check_vma=False,
            )
        )
        got = fn(*(jax.device_put(x, shard) for x in (*local, *meta, roles)))
        live = np.asarray(_live_pages(b, window), np.int64)
        at = msg.scratch_page_indices(live, shards=world, local_pages=_LOCAL_PAGES)
        for k, src in enumerate((nope, rope, index, nope, rope)):
            out = np.asarray(got[k])
            for d in range(world):
                if not np.array_equal(out[d][at], src[live]):
                    failures.append(f"{name}: buffer {k} on device {d}")
    races = interpret_pallas_call.races
    if races is not None and races.races_found:
        failures.append("race detector reported a race")
    if failures:
        print("FAILED: " + "; ".join(failures), flush=True)
        sys.exit(1)
    print(f"OK: {world} devices", flush=True)


class TestShardPageGatherInterpret(CustomTestCase):
    def _run(self, world):
        env = dict(
            os.environ,
            JAX_PLATFORMS="cpu",
            XLA_FLAGS=f"--xla_force_host_platform_device_count={world}",
        )
        proc = subprocess.run(
            [sys.executable, __file__, _CHILD_FLAG, str(world)],
            env=env,
            capture_output=True,
            text=True,
            timeout=900,
        )
        output = proc.stdout + proc.stderr
        self.assertEqual(proc.returncode, 0, output[-6000:])
        self.assertNotIn("RACE DETECTED", output)
        self.assertIn(f"OK: {world} devices", proc.stdout)

    def test_4_devices(self):
        self._run(4)

    def test_8_devices(self):
        self._run(8)


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == _CHILD_FLAG:
        _child(int(sys.argv[2]))
    else:
        unittest.main()
