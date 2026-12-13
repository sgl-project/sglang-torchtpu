# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_IDX_SCORER_V382 (Perf Lab K-8 V-382): verify calls of the dense
index scorer take 32768-key tiles, 6 K buffers and issue depth 12, fold their block
maxima in registers, and keep each fragment's head-sum path (MXU or VPU) where
today's 65536-key tile puts it.
- On CPU (Pallas interpret mode, TPU7x tiling), 18 rows of three requests whose
  longest rows end in the first half of a 65536-key tile (an even 32768-key tile
  closes the run), in its second half (an odd one closes it) and at the full
  131072-key width: scores and maxima equal the flag-off ones bitwise, and the
  maxima are the 8-key block maxima of the scores.
- Only verify calls (block maxima) of at most 24 rows whose tiles divide today's
  take it: prefill, resident-K and other calls keep today's program.
- The flag is off by default and keyed in the TPU compile cache."""

import json
import os
import subprocess
import sys
import textwrap
import unittest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=240, suite="base-a-test-cpu")

_COMMON = textwrap.dedent(
    """
    import functools, json, logging, os, re
    os.environ["JAX_PLATFORMS"] = "cpu"
    import jax, jax.numpy as jnp, ml_dtypes, numpy as np
    from jax.experimental import pallas as pl
    from jax.experimental.pallas import tpu as pltpu
    from sglang_tpu import pallas_export as pe
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kernels.deepseek_v41.index_selection.fp8 import dense_logits as dl
    from sglang_tpu.kernels.deepseek_v41.index_selection.fp8 import cache

    pe.get_pallas_tpu_device_kind = lambda: "TPU7x"
    FLAG = tpu_envs.SGLANG_TPU_DSV41_IDX_SCORER_V382
    LINES = []

    class Lines(logging.Handler):
        def emit(self, record):
            LINES.append(record.getMessage())

    logging.getLogger(dl.__name__).addHandler(Lines())
    logging.getLogger(dl.__name__).setLevel(logging.INFO)
    """
)

_INTERPRET = _COMMON + textwrap.dedent(
    """
    from jax._src.interpreters import mlir
    from jax._src.pallas.mosaic import primitives as prims

    # Interpret mode has no CPU rules for the head sum's packing: f32 -> bf16
    # (round to nearest even) packed low to high, and back. Both arms share them.
    def pack(*xs, packed_dtype):
        words = [
            jax.lax.bitcast_convert_type(x.astype(jnp.bfloat16), jnp.uint16)
            .astype(jnp.uint32) for x in xs
        ]
        return words[0] | (words[1] << 16)

    def unpack(x, *, index, packed_dtype, unpacked_dtype):
        bits = ((x.astype(jnp.uint32) >> (16 * index)) & 0xFFFF).astype(jnp.uint16)
        return jax.lax.bitcast_convert_type(bits, jnp.bfloat16).astype(unpacked_dtype)

    for prim, rule in (
        (prims.pack_elementwise_p, pack),
        (prims.unpack_elementwise_p, unpack),
    ):
        rule = mlir.lower_fun(rule, multiple_results=False)
        mlir.register_lowering(prim, rule, platform="cpu")
    interpret = pltpu.InterpretParams()
    pl.pallas_call = functools.partial(pl.pallas_call, interpret=interpret)
    # A compiler hint the interpreter cannot read through.
    pltpu.annotate = lambda ref, **kwargs: ref

    PER, WIDTH, BLOCK, TILE = 6, 131072, 8, 32768
    # Longest rows: second half of path tile 0 then 4464 keys into path tile 1;
    # first half of path tile 0 past its quarter; every key of the width.
    ends = (70000, 30000, 131072)
    rows = PER * len(ends)
    rng = np.random.default_rng(0)
    lengths = np.asarray([e - PER + 1 + i for e in ends for i in range(PER)], np.int32)
    live_pages = [-(-e // 128) for e in ends]
    pages = sum(live_pages) + 8
    values = rng.standard_normal((pages * 128, 128), dtype=np.float32) * 64
    fp8 = np.clip(values, -448, 448).astype(ml_dtypes.float8_e4m3fn)
    words = np.ascontiguousarray(fp8).view(np.uint8).reshape(pages, 128, 32, 4)
    words = np.ascontiguousarray(words).view("<i4").reshape(pages, 128, 32)
    pool = np.empty((pages, 33, 128), np.int32)
    pool[:, :32] = words.transpose(0, 2, 1)
    scales = rng.uniform(2.0**-7, 2.0**-4, (pages, 128)).astype(np.float32)
    pool[:, 32] = scales.view(np.int32)
    table = np.full((len(ends), WIDTH // 128), -1, np.int32)
    order = rng.permutation(pages)
    used = 0
    for b, n in enumerate(live_pages):
        table[b, :n] = order[used : used + n]
        used += n
    q = rng.standard_normal((rows, 32, 128), dtype=np.float32)
    q = q.astype(ml_dtypes.float8_e4m3fn)
    # Signed head weights, as weights_proj gives them.
    weights = (rng.standard_normal((rows, 32)) * 0.05).astype(np.float32)
    args = [jnp.asarray(x) for x in (q, pool.reshape(-1, 128), weights, lengths, table)]
    args.append(jnp.asarray(np.arange(len(ends) + 1) * PER, jnp.int32))
    layout = cache.PackedFP8Layout(pages, 33, 0, 128)

    def scorer(q, pool, weights, lengths, table, offsets):
        return dl.fp8_paged_mqa_logits.__wrapped__(
            q, pool, weights, lengths, table, query_start_loc=offsets,
            max_model_len=WIDTH, q_scale=jnp.ones_like(weights), query_size=6,
            cache_layout=layout, query_count=rows, block_maxima=BLOCK,
        )

    def run(on):
        with FLAG.override(on), pe.tpu_info_for_cpu_export():
            jax.clear_caches()
            return [np.asarray(x) for x in jax.jit(scorer)(*args)]

    (old, old_maxima), (new, maxima) = run(False), run(True)
    out = dict(score_bits=0, maxima_bits=0, own_maxima=0, past_length=0, compared=0)
    bits = lambda x: x.view(np.int32)
    for row, length in enumerate(lengths):
        length = int(length)
        # Both tilings write the 32768-key tiles covering a row's keys.
        defined = min(-(-length // TILE) * TILE, WIDTH)
        live = -(-length // BLOCK)
        a, b = old[row, :defined], new[row, :defined]
        out["score_bits"] += int((bits(a) != bits(b)).sum())
        a, b = old_maxima[row, : defined // BLOCK], maxima[row, : defined // BLOCK]
        out["maxima_bits"] += int((bits(a) != bits(b)).sum())
        want = new[row, : live * BLOCK].reshape(live, BLOCK).max(-1)
        out["own_maxima"] += int((bits(maxima[row, :live]) != bits(want)).sum())
        out["past_length"] += int((~np.isneginf(new[row, length:defined])).sum())
        out["compared"] += defined
    out["lines"] = LINES
    print("RESULT " + json.dumps(out))
    """
)

_GATES = _COMMON + textwrap.dedent(
    """
    def gate(rows, width, block, resident=False):
        return dl._scorer_v382(rows, width, block, resident, 128, 65536, 256)

    with pe.tpu_info_for_cpu_export():
        with FLAG.override(False):
            off = gate(24, 524288, 8)
        with FLAG.override(True):
            out = {
                "off": off,
                "verify_6": gate(6, 524288, 8),
                "verify_24_1m": gate(24, 1048576, 8),
                "rows_30": gate(30, 524288, 8),
                "no_maxima": gate(12, 524288, 0),
                "resident": gate(12, 65536, 8, resident=True),
            }
        # A width whose 32768-cap tile does not divide today's half run.
        with FLAG.override(True):
            path = dl.paged_mqa_key_tile(100000, 128, 65536)
            out["tile"] = dl._scorer_v382(12, 100000, 8, False, 128, path, 256)
    out["lines"] = LINES
    print("RESULT " + json.dumps(out))
    """
)

_LOWERED = _COMMON + textwrap.dedent(
    """
    def lowered(on, rows, width, block, reuse_keys=False):
        layout = cache.PackedFP8Layout(8192, 33, 0, 128)
        avals = (
            jax.ShapeDtypeStruct((rows, 32, 128), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((8192 * 33, 128), jnp.int32),
            jax.ShapeDtypeStruct((rows, 32), jnp.float32),
            jax.ShapeDtypeStruct((rows,), jnp.int32),
            jax.ShapeDtypeStruct((1, width // 128), jnp.int32),
            jax.ShapeDtypeStruct((2,), jnp.int32),
        )
        extra = {"block_maxima": block} if block else {}

        def scorer(q, pool, weights, lengths, table, offsets):
            return dl.fp8_paged_mqa_logits.__wrapped__(
                q, pool, weights, lengths, table, query_start_loc=offsets,
                max_model_len=width, q_scale=jnp.ones_like(weights), query_size=6,
                cache_layout=layout, query_count=rows, reuse_keys=reuse_keys,
                **extra,
            )

        with FLAG.override(on), pe.tpu_info_for_cpu_export():
            exported = jax.export.export(jax.jit(scorer), platforms=["tpu"])(*avals)
        text = exported.mlir_module()
        # Locations differ between two lowerings of one program.
        text = re.sub(r" loc\\([^()]*(\\([^()]*\\)[^()]*)*\\)", "", text)
        return [line for line in text.splitlines() if not line.startswith("#loc")]

    forms = {
        "verify_12": (12, 524288, 8),
        "verify_24_1m": (24, 1048576, 8),
        "prefill": (256, 524288, 0),
        "resident": (256, 65536, 0, True),
    }
    out = {name: lowered(True, *f) == lowered(False, *f) for name, f in forms.items()}
    print("RESULT " + json.dumps(out))
    """
)


def _run(script):
    root = os.path.abspath(
        os.path.join(os.path.dirname(__file__), *[os.pardir] * 5)
    )
    env = dict(os.environ)
    env.pop("SGLANG_TPU_DSV41_IDX_SCORER_V382", None)
    paths = [root, os.path.join(root, "python"), env.get("PYTHONPATH", "")]
    env["PYTHONPATH"] = os.pathsep.join(p for p in paths if p)
    proc = subprocess.run(
        [sys.executable, "-c", script],
        env=env,
        capture_output=True,
        text=True,
        timeout=1200,
    )
    lines = [l for l in proc.stdout.splitlines() if l.startswith("RESULT ")]
    if proc.returncode or not lines:
        raise AssertionError(proc.stdout[-4000:] + proc.stderr[-4000:])
    return json.loads(lines[-1][len("RESULT ") :])


class TestScorerV382(unittest.TestCase):
    def test_scores_and_maxima_bitwise_on_cpu_interpret(self):
        out = _run(_INTERPRET)
        self.assertGreater(out["compared"], 0)
        self.assertEqual(out["score_bits"], 0, out)
        self.assertEqual(out["maxima_bits"], 0, out)
        self.assertEqual(out["own_maxima"], 0, out)
        self.assertEqual(out["past_length"], 0, out)
        self.assertIn(
            "site=idx_scorer_v382 rows=18 width=131072 maxima=8 used=True",
            "\n".join(out["lines"]),
        )

    def test_only_verify_calls_whose_tiles_divide_todays_take_it(self):
        out = _run(_GATES)
        self.assertEqual(out["off"], 0)
        self.assertEqual(out["verify_6"], 32768)
        self.assertEqual(out["verify_24_1m"], 32768)
        for name in ("rows_30", "no_maxima", "resident", "tile"):
            self.assertEqual(out[name], 0, name)
        lines = "\n".join(out["lines"])
        for line in (
            "rows=6 width=524288 maxima=8 used=True",
            "rows=30 width=524288 maxima=8 used=False why=rows",
            "rows=12 width=524288 maxima=0 used=False why=not_verify",
            "rows=12 width=65536 maxima=8 used=False why=resident_keys",
            "rows=12 width=100000 maxima=8 used=False why=tile",
        ):
            self.assertIn("site=idx_scorer_v382 " + line, lines)

    def test_prefill_and_resident_calls_lower_as_with_the_flag_off(self):
        out = _run(_LOWERED)
        self.assertFalse(out["verify_12"], out)
        self.assertFalse(out["verify_24_1m"], out)
        self.assertTrue(out["prefill"], out)
        self.assertTrue(out["resident"], out)

    def test_off_by_default_and_keyed_in_the_compile_cache(self):
        from sglang_tpu import compile_cache
        from sglang_tpu.envs import envs as tpu_envs

        flag = tpu_envs.SGLANG_TPU_DSV41_IDX_SCORER_V382
        self.assertFalse(flag.default)
        # Read at trace time inside the Pallas call's wrapper (F-0086).
        _, fields = compile_cache._scan_kernel_sources(
            compile_cache.kernel_source_roots()
        )
        self.assertIn(flag.name, fields)
        self.assertNotIn(flag.name, compile_cache._ENV_FIELDS_NOT_KEYED)


if __name__ == "__main__":
    unittest.main()
