"""SGLANG_TPU_DSV41_CSA2_MAX_RESIDENT_ROWS: CSA2 launches above the row cap stream
their RoPE rows and main scales per tile instead of keeping them in VMEM.

- the gate: only launches with more rows than the cap stream;
- attend_gathered (one launch over all rows with gathered main KV) forwards it to
  the kernel; the SWA-only bridges keep their programs (they fit at 4096 rows);
- inertness: at or below the cap (and with the gate off) the lowered TPU program is
  the program without the option; above it the program differs.
"""

import contextlib
import unittest
from unittest import mock

import jax
import jax.numpy as jnp
from jax.experimental.pallas import tpu as pltpu

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase
from sglang_tpu.envs import envs as tpu_envs
from sglang_tpu.models.deepseek_v41.ops import csa2 as ops_csa2

register_cpu_ci(est_time=240, suite="base-a-test-cpu")

HEADS = 8
CAP = tpu_envs.SGLANG_TPU_DSV41_CSA2_MAX_RESIDENT_ROWS


@contextlib.contextmanager
def _tpu7x_info():
    """Lower TPU7x Pallas kernels on the CPU: the kernel reads get_tpu_info."""
    from jax._src.pallas.mosaic import tpu_info

    info = tpu_info.get_tpu_info_for_chip(
        tpu_info.chip_version_from_device_kind("TPU7x"), 1
    )
    saved = pltpu.get_tpu_info, tpu_info.get_tpu_info
    pltpu.get_tpu_info = tpu_info.get_tpu_info = lambda: info
    try:
        yield
    finally:
        pltpu.get_tpu_info, tpu_info.get_tpu_info = saved


def _inputs(rows, has_main):
    batch = 2
    starts = jnp.array([0, rows // 2, rows], jnp.int32)
    positions = jnp.arange(rows, dtype=jnp.int32) + 300
    columns = ops_csa2.swa_metadata_columns(rows) + 2
    args = dict(
        q=jnp.zeros((rows, HEADS, 512), jnp.bfloat16),
        swa=jnp.zeros((16, 64, 512), jnp.bfloat16),
        starts=starts,
        positions=positions,
        sink=jnp.zeros((HEADS,), jnp.float32),
        cos_sin=jnp.zeros((1024, 64), jnp.float32),
        metadata=jnp.zeros((batch, columns), jnp.int32),
    )
    if has_main:
        args.update(
            gathered_words=jnp.zeros((rows, 512, 128), jnp.int32),
            gathered_scales=jnp.zeros((rows, 512), jnp.float32),
            counts=jnp.zeros((rows,), jnp.int32),
        )
    return args


def _call_bridge(name, rows):
    a = _inputs(rows, has_main=name == "gathered")
    if name == "swa":
        return ops_csa2._attend_swa(
            a["q"],
            a["swa"],
            a["starts"],
            a["positions"],
            a["sink"],
            a["cos_sin"],
            a["metadata"],
            0.1,
        )
    if name == "swa_non_causal":
        return ops_csa2._attend_swa_non_causal(
            a["q"],
            a["swa"],
            a["starts"],
            a["positions"],
            a["sink"],
            a["cos_sin"],
            a["metadata"],
            jnp.zeros((2, 2), jnp.int32),
            0.1,
        )
    return ops_csa2._attend_gathered(
        a["q"],
        a["gathered_words"],
        a["gathered_scales"],
        a["counts"],
        a["swa"],
        a["starts"],
        a["positions"],
        a["sink"],
        a["cos_sin"],
        a["metadata"],
        4,
        0.1,
    )


class Csa2StreamMetadataGateTest(CustomTestCase):
    def test_streams_only_above_the_cap(self):
        with CAP.override(2048):
            for rows, used in ((1, False), (2048, False), (2049, True), (4096, True)):
                with self.subTest(rows=rows):
                    self.assertIs(ops_csa2._stream_metadata("gathered", rows), used)


class Csa2StreamMetadataBridgeTest(CustomTestCase):
    """attend_gathered forwards the gate; the SWA-only bridges never stream."""

    def _forwarded(self, name, rows, cap):
        seen = []

        def fake(q, *args, **kwargs):
            seen.append(kwargs.get("stream_metadata", False))
            return q

        with mock.patch.object(ops_csa2, "csa2", fake), CAP.override(cap):
            _call_bridge(name, rows)
        self.assertEqual(len(seen), 1)
        return seen[0]

    def test_gathered_forwards_the_gate(self):
        self.assertFalse(self._forwarded("gathered", 16, 0))
        self.assertFalse(self._forwarded("gathered", 16, 16))
        self.assertTrue(self._forwarded("gathered", 16, 8))

    def test_swa_bridges_never_stream(self):
        for name in ("swa", "swa_non_causal"):
            with self.subTest(name=name):
                self.assertFalse(self._forwarded(name, 16, 8))


@unittest.skipUnless(hasattr(pltpu, "ACC"), "CSA2 lowers on JAX with pltpu.ACC only")
class Csa2StreamMetadataProgramTest(CustomTestCase):
    """At or below the cap the TPU program is unchanged; above it, it differs."""

    def _lowered(self, name, rows, cap):
        a = _inputs(rows, has_main=name == "gathered")
        bridge = {
            "gathered": ops_csa2._attend_gathered,
            "swa": ops_csa2._attend_swa,
        }[name]
        if name == "gathered":
            args = (
                a["q"],
                a["gathered_words"],
                a["gathered_scales"],
                a["counts"],
                a["swa"],
                a["starts"],
                a["positions"],
                a["sink"],
                a["cos_sin"],
                a["metadata"],
            )
            static = (4, 0.1)
        else:
            args = (
                a["q"],
                a["swa"],
                a["starts"],
                a["positions"],
                a["sink"],
                a["cos_sin"],
                a["metadata"],
            )
            static = (0.1,)
        specs = [jax.ShapeDtypeStruct(x.shape, x.dtype) for x in args]
        with _tpu7x_info(), CAP.override(cap):
            traced = jax.jit(lambda *xs: bridge(*xs, *static)).trace(*specs)
            return traced.lower(lowering_platforms=("tpu",)).as_text()

    def test_program_unchanged_at_or_below_the_cap(self):
        base = self._lowered("gathered", 32, 0)
        self.assertEqual(self._lowered("gathered", 32, 32), base)
        self.assertEqual(self._lowered("gathered", 32, 4096), base)
        self.assertNotEqual(self._lowered("gathered", 32, 16), base)

    def test_swa_program_unchanged_by_the_gate(self):
        self.assertEqual(self._lowered("swa", 32, 16), self._lowered("swa", 32, 0))


if __name__ == "__main__":
    unittest.main()
