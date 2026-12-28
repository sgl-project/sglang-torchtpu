# SPDX-License-Identifier: Apache-2.0
"""CPU tests of the MiniMax-H3 megakernel's vouched heads
(``op.local_vouched_stack``, ``SGLANG_TPU_OPT_H3_MEGAKERNEL_VOUCH``).

A step tries at a fixed max the heads its request's previous step vouched
for, checks its own peaks on device and, when a tried head left the
fixed-max bound, recomputes itself with the proven layers only. The kernel
runs in Pallas TPU interpret mode on the kernel tests' small model with three
layers: layer 0's q/k norm weights prove its bound; layer 1's do not, but its
peaks keep every score inside it; layer 2's scores reach ~170 log2 units,
where ``exp2(s - 17)`` overflows f32.

- A step that tries layer 1's heads returns the kernel's result with those
  heads at a fixed max, bit for bit, and vouches for them again.
- A step that also tries layer 2's (whose unguarded kernel result is not
  finite) returns the proven-only result, bit for bit.
- No heads to try is the plain op's call, bit for bit.
- The same on two devices with the race detector, the recomputation too.
- The call differs from the plain op's only in ``fixed_heads`` and
  ``return_peaks``; lowered for v7x, both ops hold the same Mosaic kernel,
  once (libtpu's compile-only client).
- With the static-structure option too (``op.stack_kwargs``), each branch
  is the structured kernel's call bit for bit (no heads to try: the
  structured op's), on one device and on two with the race detector, and
  the vouched program holds the structured op's Mosaic kernel, once.
- sum_vouch (sum_bounds) in the walk serving runs it in (a static
  structure's dense walk with split items, zero-ahead state, masked scores
  and online key groups): the rows are unchanged, the certificate is the
  plain walk's bit for bit and the reference's sums, and each branch of a
  vouched step is a kernel call bit for bit.

Outside CI, skipped where JAX is unavailable; in CI a missing JAX fails.
"""

import dataclasses
import functools
import json
import os
import subprocess
import sys
import textwrap
import unittest
from unittest.mock import patch

# Host-CPU tests: in the TPU image the diffusion platform and JAX would
# otherwise select the TPU.
os.environ.setdefault("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci

register_tpu_ci(
    est_time=400,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "diffusion"],
)

_HERE = os.path.dirname(os.path.abspath(__file__))
_REPO_ROOT = os.path.abspath(os.path.join(_HERE, *[os.pardir] * 4))
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)
if _HERE not in sys.path:
    sys.path.insert(0, _HERE)

try:
    import jax
    import jax.numpy as jnp
    from jax import lax
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import PartitionSpec as P

    _HAS_JAX = True
except ImportError:  # pragma: no cover - depends on JAX availability
    if is_in_ci():
        raise
    _HAS_JAX = False

if _HAS_JAX:
    # Outside the guard: an error in the kernel package fails the tests.
    # The kernel tests' small model, request and tiling.
    import test_diffusion_tpu_h3_megakernel_kernel as kt

    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import kernel as mk
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import reference as ref

_SKIP = "Requires JAX with Pallas TPU interpret mode"

# Per layer, the factor on the q/k norm weights: 0 is proven by them (bound
# 21 log2 units), 1 is not (151) though its peaks bound its scores by ~90,
# 2 is not (1,572) and its scores reach ~170.
_SCALES = (0.3, 1.25, 3.0)
_MARGIN = 1.1


@functools.lru_cache(maxsize=None)
def _case(sp: int):
    """The small model on ``sp`` devices, 256 rows each, all but 37 real:
    (config, mesh, operands, weights, used, reference rows)."""
    config = dataclasses.replace(kt._CONFIG, layers=len(_SCALES))
    weights = kt._weights(config, _SCALES)
    total = 256 * sp
    used = total - 37
    fixture = kt._request(config, total)
    operands = tuple(fixture[name] for name in ("x", "onehot", "cos", "sin"))
    operands += (fixture["tables"], jnp.asarray([used], jnp.int32))
    reference = np.asarray(
        ref.reference_stack(
            fixture["x"],
            weights,
            fixture["tables"],
            *operands[1:4],
            used,
            config,
            fixed=kt._fixed_heads(weights, config),
        ),
        np.float32,
    )[:used]
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:sp]), ("sp",))
    return config, mesh, operands, weights, used, reference


@functools.lru_cache(maxsize=None)
def _reference(sp: int, tried=()) -> np.ndarray:
    """``_case(sp)``'s reference rows, with every head of layers ``tried``
    also at a fixed max, as a call that tries them rounds."""
    config, _, operands, weights, used, reference = _case(sp)
    if not tried:
        return reference
    fixed = kt._fixed_heads(weights, config, _heads(config, tried).astype(bool))
    rows = ref.reference_stack(
        operands[0], weights, operands[4], *operands[1:4], used, config, fixed=fixed
    )
    return np.asarray(rows, np.float32)[:used]


def _interpret(races: bool):
    return pltpu.InterpretParams(
        detect_races=races, dma_execution_mode="eager" if races else "on_wait"
    )


def _weight_list(weights):
    return tuple(weights[name] for name in op.pack.WEIGHT_ORDER)


def _structure(sp: int) -> int:
    """The static structure the hook passes for ``_case(sp)``'s live length:
    the first live length of its loop structure at the tests' tiling (193 for
    219 live rows on one device, 449 for 475 on two)."""
    config, _, _, _, used, _ = _case(sp)

    def shape(value):
        return mk.loop_structure(value, 256, sp, config, kt._TILING)

    first = used
    while first > 1 and shape(first - 1) == shape(used):
        first -= 1
    return first


def _options(sp: int, structure=None) -> dict:
    """The op's kernel options: the plain op's, or with ``structure`` the
    structured op's (``op.stack_kwargs``)."""
    options = op.STACK_KWARGS if structure is None else op.stack_kwargs(sp, structure)
    return dict(options)


def _heads(config, layers=()) -> np.ndarray:
    """``[L, heads]`` int32: every head of ``layers``."""
    heads = np.zeros((config.layers, config.heads), np.int32)
    heads[list(layers)] = 1
    return heads


@functools.lru_cache(maxsize=None)
def _vouched_fn(sp, margin, races, structure=None):
    """The vouched op's JAX function, jitted once a configuration;
    ``structure``: with the structured op's kernel options."""
    config, mesh = _case(sp)[:2]
    return jax.jit(
        op.sharded_vouched_stack(
            mesh,
            config,
            kt._TILING,
            margin,
            _interpret(races),
            options=_options(sp, structure),
        )
    )


def _vouched(sp, vouch, tally=(0, 0), margin=_MARGIN, races=False, structure=None):
    """The vouched op's JAX function: (rows, next heads, tally) as numpy."""
    _, _, operands, weights, _, _ = _case(sp)
    out, heads, counts = _vouched_fn(sp, margin, races, structure)(
        *operands,
        jnp.asarray(vouch, jnp.int32),
        jnp.asarray(tally, jnp.int32),
        *_weight_list(weights),
    )
    return np.asarray(out), np.asarray(heads), np.asarray(counts)


@functools.lru_cache(maxsize=None)
def _plain_fn(sp, races, structure=None):
    """The plain op's kernel call with ``fixed_heads`` as an operand (all
    false: the plain op's own call, bit for bit) and the peaks maxed over
    devices, jitted once a configuration; ``structure``: the structured
    op's call."""
    config, mesh = _case(sp)[:2]

    def local(x, onehot, cos, sin, tables, used, fixed, *flat):
        out, peaks = mk.stack(
            x,
            dict(zip(op.pack.WEIGHT_ORDER, flat)),
            tables,
            onehot,
            cos,
            sin,
            used[0],
            config=config,
            tiling=kt._TILING,
            axis="sp",
            interpret=_interpret(races),
            **dict(_options(sp, structure), fixed_heads=fixed, return_peaks=True),
        )
        return out, lax.pmax(peaks, "sp")

    shard = P("sp")
    return jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(shard,) * 4 + (P(),) * (3 + len(op.pack.WEIGHT_ORDER)),
            out_specs=(shard, P()),
            check_vma=False,
        )
    )


def _plain(sp, fixed_heads=None, races=False, structure=None):
    """The kernel's result with ``fixed_heads`` at a fixed max besides the
    proven layers, and its peaks: (rows, peaks) as numpy."""
    config, _, operands, weights, _, _ = _case(sp)
    if fixed_heads is None:
        fixed_heads = _heads(config)
    out, peaks = _plain_fn(sp, races, structure)(
        *operands, jnp.asarray(fixed_heads, jnp.bool_), *_weight_list(weights)
    )
    return np.asarray(out), np.asarray(peaks)


def _plain_op(sp, structure=None):
    """The plain op's JAX function (``op.sharded_stack``), as served;
    ``structure``: the structured op's for that static structure."""
    config, mesh, operands, weights, _, _ = _case(sp)
    fn = op.sharded_stack(
        mesh, config, kt._TILING, _interpret(False), options=_options(sp, structure)
    )
    return np.asarray(jax.jit(fn)(*operands, *_weight_list(weights)))


def _vouched_by(sp, peaks, margin=_MARGIN) -> np.ndarray:
    """What a step whose accepted peaks are ``peaks`` vouches for next."""
    config, _, _, weights, _, _ = _case(sp)
    unproven = ~np.asarray(mk.fixed_max_layers(weights, config))[:, None]
    safe = np.asarray(mk.safe_heads(jnp.asarray(peaks), margin))[:, : config.heads]
    return (safe & unproven).astype(np.int32)


def _vouch_checks(sp: int, races: bool, structure=None) -> dict:
    """Both branches of a step on ``sp`` devices, as JSON-able results;
    ``structure``: both ops with the static-structure option's options."""
    config, _, _, _, used, reference = _case(sp)
    run = dict(races=races, structure=structure)
    proven, proven_peaks = _plain(sp, **run)
    inside, outside = _heads(config, (1,)), _heads(config, (1, 2))
    out, heads, tally = _vouched(sp, inside, **run)
    want, want_peaks = _plain(sp, inside, **run)
    redo, redo_heads, redo_tally = _vouched(sp, outside, tally=(2, 5), **run)
    return {
        "vouched_by_proven": _vouched_by(sp, proven_peaks).tolist(),
        "inside_same": kt._same_bits(out, want),
        "inside_differs_from_proven": not kt._same_bits(want, proven),
        "inside_next": heads.tolist(),
        "inside_next_want": _vouched_by(sp, want_peaks).tolist(),
        "inside_tally": tally.tolist(),
        "inside_errors": list(kt._errors(out[:used], _reference(sp, (1,)))),
        "proven_errors": list(kt._errors(proven[:used], reference)),
        "redo_same": kt._same_bits(redo, proven),
        "redo_next": redo_heads.tolist(),
        "redo_next_want": _vouched_by(sp, proven_peaks).tolist(),
        "redo_tally": redo_tally.tolist(),
        "races": kt._races_found(),
    }


def _in_fresh_process(devices: int, code: str, timeout: int) -> str:
    """Runs ``code`` (this module imported as ``t``) with ``devices`` CPU
    devices; returns its stdout."""
    prelude = textwrap.dedent(
        f"""
        import os, sys
        sys.path.append({_REPO_ROOT!r})
        sys.path.insert(0, {_HERE!r})
        import types, unittest
        try:
            import sglang.test.ci.ci_register, sglang.test.test_utils  # noqa: F401
        except Exception:  # only this module's helpers are needed here
            for name in ("sglang", "sglang.test", "sglang.test.ci"):
                sys.modules.setdefault(name, types.ModuleType(name))
            ci = types.ModuleType("sglang.test.ci.ci_register")
            ci.register_tpu_ci = lambda *a, **k: None
            tu = types.ModuleType("sglang.test.test_utils")
            tu.CustomTestCase = unittest.TestCase
            tu.is_in_ci = lambda: False
            sys.modules["sglang.test.ci.ci_register"] = ci
            sys.modules["sglang.test.test_utils"] = tu
        import json, jax
        jax.config.update("jax_platforms", "cpu")
        import test_diffusion_tpu_h3_megakernel_vouch as t
        """
    )
    env = dict(
        os.environ,
        XLA_FLAGS=f"--xla_force_host_platform_device_count={devices}",
        JAX_PLATFORMS="cpu",
        # A compile-only libtpu client beside other processes using libtpu.
        ALLOW_MULTIPLE_LIBTPU_LOAD="1",
    )
    result = subprocess.run(
        [sys.executable, "-c", prelude + textwrap.dedent(code)],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode:
        raise AssertionError(result.stdout[-2000:] + result.stderr[-4000:])
    return result.stdout


def _assert_checks(test, checks: dict, config) -> None:
    """``_vouch_checks``'s results, as each branch must give them."""
    inside = _heads(config, (1,)).tolist()
    # The proven-only step's peaks vouch for layer 1's heads, not 2's.
    test.assertEqual(checks["vouched_by_proven"], inside)
    # Tried heads inside the bound: the kernel with them at a fixed max (a
    # different rounding from the proven-only call), vouched for again by
    # this step's own peaks.
    test.assertTrue(checks["inside_same"])
    test.assertTrue(checks["inside_differs_from_proven"])
    test.assertEqual(checks["inside_next"], checks["inside_next_want"])
    test.assertEqual(checks["inside_next"], inside)
    test.assertEqual(checks["inside_tally"], [0, config.heads])
    # Each call as close to the reference that rounds as it does (the tried
    # call's runs layer 1 at a fixed max too) as the other, within 1.25x:
    # layer 2's ~170-unit scores make its attention near one-hot, which
    # magnifies any kernel's rounding past the kernel tests' absolute bounds.
    (l2, worst), (proven_l2, proven_worst) = (
        checks["inside_errors"],
        checks["proven_errors"],
    )
    test.assertLess(l2, 1.25 * proven_l2)
    test.assertLess(worst, 1.25 * proven_worst)
    test.assertLess(proven_l2, 5 * kt._L2)
    # A tried head outside it: the proven-only call, bit for bit, one
    # recomputation counted, the next heads from the proven-only peaks.
    test.assertTrue(checks["redo_same"])
    test.assertEqual(checks["redo_next"], checks["redo_next_want"])
    test.assertEqual(checks["redo_tally"], [3, 5])
    test.assertFalse(checks["races"])


# --------------------------------------------------------------------- tests


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestVouchedStep(CustomTestCase):
    """One device: each branch of a step is a kernel call bit for bit."""

    def test_each_branch_is_a_kernel_call_bit_for_bit(self):
        _assert_checks(self, _vouch_checks(1, races=False), _case(1)[0])

    def test_the_heads_outside_the_bound_break_an_unguarded_fixed_max(self):
        # The negative control for the recomputation: with layer 2's heads
        # at a fixed max the kernel overflows (or lands far off).
        config, _, _, _, used, reference = _case(1)
        unguarded, peaks = _plain(1, _heads(config, (1, 2)))
        bounds = np.asarray(mk.layer_bounds(jnp.asarray(peaks)))[:, : config.heads]
        self.assertTrue((bounds[2] * mk._BOUND_SLACK > mk._FIXED_BOUND).all())
        l2, _ = kt._errors(unguarded[:used], reference)
        self.assertGreater(l2, 10 * kt._L2)

    def test_no_heads_to_try_is_the_plain_op(self):
        config = _case(1)[0]
        none = _heads(config)
        out, heads, tally = _vouched(1, none)
        self.assertTrue(kt._same_bits(out, _plain_op(1)))
        self.assertEqual(heads.tolist(), _heads(config, (1,)).tolist())
        self.assertEqual(tally.tolist(), [0, 0])
        # Margin 0 vouches for every head of the layers the norm weights
        # leave online (the recomputation's check); norm-proven ones never.
        _, every, _ = _vouched(1, none, margin=0.0)
        self.assertEqual(every.tolist(), _heads(config, (1, 2)).tolist())
        # Heads of norm-proven layers are ignored: nothing to try.
        out, _, tally = _vouched(1, _heads(config, (0,)))
        self.assertTrue(kt._same_bits(out, _plain_op(1)))
        self.assertEqual(tally.tolist(), [0, 0])

    def test_the_vouched_call_is_pinned(self):
        # The kernel call of each attempt is the plain op's (STACK_KWARGS)
        # with the heads to try and the peaks: nothing else changes.
        config, _, operands, weights, _, _ = _case(1)
        calls = []

        def stack(x, named, tables, onehot, cos, sin, used, **kwargs):
            calls.append((list(named), kwargs))
            return x, jnp.zeros((config.layers, 2, 8, mk.TABLE_LANES), jnp.float32)

        fn = functools.partial(
            op.local_vouched_stack,
            config=config,
            tiling=kt._TILING,
            axis=None,
            margin=_MARGIN,
        )
        with patch.object(op.kernel, "stack", stack):
            jax.make_jaxpr(fn)(
                *operands,
                jnp.zeros((config.layers, config.heads), jnp.int32),
                jnp.zeros(2, jnp.int32),
                *_weight_list(weights),
            )
        ((names, kwargs),) = calls  # one kernel call site, in the loop body
        self.assertEqual(names, list(op.pack.WEIGHT_ORDER))
        fixed = kwargs.pop("fixed_heads")
        self.assertEqual((fixed.shape, fixed.dtype), ((3, 4), jnp.bool_))
        want = dict(op.STACK_KWARGS, return_peaks=True)
        del want["fixed_heads"]
        want.update(config=config, tiling=kt._TILING, axis=None, interpret=False)
        self.assertEqual(kwargs, want)


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestVouchedStructuredStep(CustomTestCase):
    """Both options, one device: the vouched op's kernel call takes the
    structured op's options, so each branch of a step is the structured
    kernel's call bit for bit. The static structure (193) shapes the loops
    of the traced live length (219): the dense walk, the last key tile cut
    in its first fixed-max sub-block."""

    def test_each_branch_is_the_structured_kernel_call_bit_for_bit(self):
        checks = _vouch_checks(1, races=False, structure=_structure(1))
        _assert_checks(self, checks, _case(1)[0])

    def test_no_heads_to_try_is_the_structured_op(self):
        config, _, _, _, used, _ = _case(1)
        structure = _structure(1)
        self.assertEqual((structure, used), (193, 219))
        out, heads, tally = _vouched(1, _heads(config), structure=structure)
        self.assertTrue(kt._same_bits(out, _plain_op(1, structure)))
        self.assertEqual(heads.tolist(), _heads(config, (1,)).tolist())
        self.assertEqual(tally.tolist(), [0, 0])

    def test_the_vouched_call_takes_the_structured_options(self):
        # Each attempt's kernel call is the structured op's (stack_kwargs; at
        # four devices', without the down-weight prefetch) with the heads to
        # try and the peaks.
        config, _, operands, weights, _, _ = _case(1)
        calls = []

        def stack(x, named, tables, onehot, cos, sin, used, **kwargs):
            calls.append(kwargs)
            return x, jnp.zeros((config.layers, 2, 8, mk.TABLE_LANES), jnp.float32)

        options = op.stack_kwargs(4, _structure(1))
        fn = functools.partial(
            op.local_vouched_stack,
            config=config,
            tiling=kt._TILING,
            axis=None,
            margin=_MARGIN,
            options=options,
        )
        with patch.object(op.kernel, "stack", stack):
            jax.make_jaxpr(fn)(
                *operands,
                jnp.zeros((config.layers, config.heads), jnp.int32),
                jnp.zeros(2, jnp.int32),
                *_weight_list(weights),
            )
        (kwargs,) = calls
        fixed = kwargs.pop("fixed_heads")
        self.assertEqual((fixed.shape, fixed.dtype), ((3, 4), jnp.bool_))
        want = dict(options, return_peaks=True)
        del want["fixed_heads"]
        want.update(config=config, tiling=kt._TILING, axis=None, interpret=False)
        self.assertEqual(kwargs, want)
        self.assertEqual(
            (
                kwargs["static_structure"],
                kwargs["narrow_tail"],
                kwargs["prefetch_down"],
            ),
            (193, True, False),
        )


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestVouchedStepMultiDevice(CustomTestCase):
    """Two devices, two heads each, race detector on: the loop runs the
    kernel's remote copies and barrier once or twice, the peaks and the heads
    to try agree across devices."""

    def test_two_devices(self):
        code = """
            print(json.dumps(t._vouch_checks(2, races=True)))
        """
        stdout = _in_fresh_process(2, code, timeout=5400)
        self.assertNotIn("RACE DETECTED", stdout)
        _assert_checks(self, json.loads(stdout.splitlines()[-1]), _case(1)[0])

    def test_two_devices_structured(self):
        # Both options: the static structure 449 shapes the loops of the
        # traced 475 on every device.
        code = """
            print(json.dumps(t._vouch_checks(2, races=True, structure=t._structure(2))))
        """
        stdout = _in_fresh_process(2, code, timeout=5400)
        self.assertNotIn("RACE DETECTED", stdout)
        _assert_checks(self, json.loads(stdout.splitlines()[-1]), _case(1)[0])


def _reference_sums(config, operands, weights, used) -> tuple[np.ndarray, np.ndarray]:
    """Layer 1's fixed-max row sums from the reference's own bf16 q and k
    (q with the softmax scale, scores in log2 units, as the kernel's): per
    head, the largest real row's sum of exp2(s - 17) over the real keys and
    the largest reciprocal (f64)."""
    x, onehot, cos, sin, tables = operands[:5]
    layers = [{name: value[i] for name, value in weights.items()} for i in range(2)]
    fixed = kt._fixed_heads(weights, config)
    captured = {}

    def capture(q, k, v):
        captured["qk"] = (q, k)
        return ref.dense_attention(q, k, v, used)

    x = ref.reference_layer(
        x, layers[0], tables[0], onehot, cos, sin, used, config, fixed=fixed[0]
    )
    ref.reference_layer(
        x, layers[1], tables[1], onehot, cos, sin, used, config, capture
    )
    q, k = (np.asarray(a, np.float64)[:used] for a in captured["qk"])
    scores = np.einsum("qgd,kgd->gqk", q, k)
    sums = np.exp2(scores - 17.0).sum(axis=-1)
    return sums.max(axis=1), (1.0 / sums).max(axis=1)


def _written_end(used: int, structure: int, block_q: int) -> int:
    """The rows the walk computes: every query tile before the last real one,
    then that tile's real rows rounded up to 128 (narrow_tail, from the static
    structure as kernel.stack takes it; the whole tile when that is not
    narrower)."""
    start = (used - 1) // block_q * block_q
    in_last = structure - (structure - 1) // block_q * block_q
    return start + min(-(-in_last // 128) * 128, block_q)


def _kernel_rows_attention(used: int, written_end: int, fixed=None):
    """``ref.dense_attention`` with the kernel's padding rows: the rows it
    computes (``written_end``) attend the real keys, as rows of a real query
    tile do, and the rows it never writes hold zeros."""

    def attend(q, k, v):
        rows = jnp.arange(q.shape[0])
        scores = jnp.einsum("qgd,kgd->gqk", q, k, preferred_element_type=jnp.float32)
        scores = jnp.where((rows < used)[None, None, :], scores, -jnp.inf)
        offset = scores.max(axis=-1, keepdims=True)
        if fixed is not None:
            offset = jnp.where(jnp.asarray(fixed)[:, None, None], ref.FIXED_M, offset)
        probs = jnp.exp2(scores - offset)
        out = jnp.einsum(
            "gqk,kgd->qgd", probs.astype(jnp.bfloat16), v,
            preferred_element_type=jnp.float32,
        )  # fmt: skip
        out = out / jnp.moveaxis(probs.sum(axis=-1), 0, 1)[..., None]
        return jnp.where((rows < written_end)[:, None, None], out, 0.0).astype(
            jnp.bfloat16
        )

    return attend


def _row_sum_peaks(config, operands, weights, used, written_end, tried, layer):
    """Per head, log2 of the largest fixed-max row sum (exp2(s - 17) over the
    real keys) at ``layer``, over the real rows and over every row the walk
    computes, from the reference with the kernel's padding rows (f64)."""
    x, onehot, cos, sin, tables = operands[:5]
    proven = kt._fixed_heads(weights, config)
    captured = {}
    for i in range(layer + 1):
        fixed = np.asarray(proven[i]) | (np.asarray(tried)[i] > 0)
        attend = _kernel_rows_attention(used, written_end, fixed)
        if i == layer:

            def attend(q, k, v, inner=attend):
                captured["qk"] = (q, k)
                return inner(q, k, v)

        layer_weights = {name: value[i] for name, value in weights.items()}
        x = ref.reference_layer(
            x, layer_weights, tables[i], onehot, cos, sin, used, config, attend
        )
    q, k = (np.asarray(a, np.float64) for a in captured["qk"])
    scores = np.einsum("qgd,kgd->gqk", q, k[:used])
    peak = scores.max(axis=-1, keepdims=True)
    sums = np.log2(np.exp2(scores - peak).sum(axis=-1)) + peak[..., 0] - 17.0
    return sums[:, :used].max(axis=1), sums[:, :written_end].max(axis=1)


# sum_vouch's walk: what op.stack_kwargs gives every served cell's structured
# call besides sum_bounds (split items, zero-ahead state, masked scores and
# two-tile online key groups), with the kernel levers' case (a static
# structure's dense walk, the last query tile narrowed to 128 rows, the lean
# cut); "plain": the same structure without those four.
_SERVED_WALK = dict(
    split_items=True, zero_ahead=True, mask_scores=True, kv_group=(1, 2)
)


@functools.lru_cache(maxsize=None)
def _served_case(sp: int):
    """The levers' case on ``sp`` devices (512 rows in all, 280 real) with
    ``_SCALES``' three layers: (config, mesh, operands, weights, used,
    tiling, options without sum_bounds)."""
    case = kt._lever_case(16, rows=512 // sp, devices=sp)
    config = dataclasses.replace(kt._CONFIG, layers=len(_SCALES), heads=case["heads"])
    weights = kt._weights(config, _SCALES)
    fixture = kt._request(config, 512)
    operands = tuple(fixture[name] for name in ("x", "onehot", "cos", "sin"))
    operands += (fixture["tables"], jnp.asarray([case["used"]], jnp.int32))
    options = dict(
        op.STACK_KWARGS,
        narrow_tail=True,
        static_structure=case["static_structure"],
        cut_kv_compute=case["cut_kv_compute"],
    )
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:sp]), ("sp",))
    return config, mesh, operands, weights, case["used"], case["tiling"], options


@functools.lru_cache(maxsize=None)
def _served_fns(sp: int, races: bool):
    """(the kernel call with fixed_heads and peaks, keyed by (sums, walk); the
    vouched op with sum_bounds), jitted once a device count."""
    config, mesh, _, _, _, tiling, options = _served_case(sp)
    shard = P("sp")

    def plain(sums: bool, walk: bool):
        call = dict(options, sum_bounds=sums, **(_SERVED_WALK if walk else {}))

        def local(x, onehot, cos, sin, tables, used, fixed, *flat):
            out, peaks = mk.stack(
                x,
                dict(zip(op.pack.WEIGHT_ORDER, flat)),
                tables,
                onehot,
                cos,
                sin,
                used[0],
                config=config,
                tiling=tiling,
                axis="sp",
                interpret=_interpret(races),
                **dict(call, fixed_heads=fixed, return_peaks=True),
            )
            return out, lax.pmax(peaks, "sp")

        return jax.jit(
            jax.shard_map(
                local,
                mesh=mesh,
                in_specs=(shard,) * 4 + (P(),) * (3 + len(op.pack.WEIGHT_ORDER)),
                out_specs=(shard, P()),
                check_vma=False,
            )
        )

    vouched = jax.jit(
        op.sharded_vouched_stack(
            mesh,
            config,
            tiling,
            _MARGIN,
            _interpret(races),
            options=dict(options, sum_bounds=True, **_SERVED_WALK),
        )
    )
    return plain, vouched


def _served_sum_checks(sp: int, races: bool) -> dict:
    """sum_vouch in the served walk on ``sp`` devices, as JSON-able results:
    the rows with and without sum_bounds; the certificate (layer 1's and 2's
    recorded sums) against the plain walk's, bit for bit, and the
    reference's sums; both branches of a vouched step against kernel calls."""
    config, _, operands, weights, used, _, _ = _served_case(sp)
    plain_fn, vouched_fn = _served_fns(sp, races)
    flat = _weight_list(weights)

    def plain(fixed, sums=True, walk=True):
        fixed = _heads(config) if fixed is None else fixed
        out, peaks = plain_fn(sums, walk)(
            *operands, jnp.asarray(fixed, jnp.bool_), *flat
        )
        return np.asarray(out), np.asarray(peaks)

    def vouched(vouch, tally=(0, 0)):
        out, heads, counts = vouched_fn(
            *operands,
            jnp.asarray(vouch, jnp.int32),
            jnp.asarray(tally, jnp.int32),
            *flat,
        )
        return np.asarray(out), np.asarray(heads), np.asarray(counts)

    inside, outside = _heads(config, (1,)), _heads(config, (1, 2))
    rows, peaks = plain(inside)
    rows_without, _ = plain(inside, sums=False)
    _, peaks_plain = plain(inside, walk=False)
    proven, proven_peaks = plain(None)
    out, heads, tally = vouched(inside)
    redo, redo_heads, redo_tally = vouched(outside, tally=(2, 5))
    unproven = ~np.asarray(mk.fixed_max_layers(weights, config))[:, None]

    def vouched_by(peaks):
        safe = mk.sum_safe_heads(jnp.asarray(peaks), op.SUM_VOUCH_MARGIN)
        return (np.asarray(safe)[:, : config.heads] & unproven).astype(np.int32)

    top, inv = _reference_sums(config, operands, weights, used)
    structure = _served_case(sp)[6]["static_structure"]
    written_end = _written_end(used, structure, _served_case(sp)[5].block_q)
    real_peak, written_peak = _row_sum_peaks(
        config, operands, weights, used, written_end, inside, layer=2
    )
    n = config.heads
    return {
        "rows_same": kt._same_bits(rows, rows_without),
        "certificate_same": bool(np.array_equal(peaks, peaks_plain)),
        "proven_zero": float(np.abs(peaks[0, :, 0, :n]).max()),
        "top": peaks[1, 0, 0, :n].tolist(),
        "inv": peaks[1, 1, 0, :n].tolist(),
        "layer2_top": peaks[2, 0, 0, :n].tolist(),
        "layer2_real_peak": real_peak.tolist(),
        "layer2_written_peak": written_peak.tolist(),
        "reference_top": top.tolist(),
        "reference_inv": inv.tolist(),
        "inside_same": kt._same_bits(out, rows),
        "inside_next": heads.tolist(),
        "inside_next_want": vouched_by(peaks).tolist(),
        "inside_tally": tally.tolist(),
        "redo_same": kt._same_bits(redo, proven),
        "redo_next": redo_heads.tolist(),
        "redo_next_want": vouched_by(proven_peaks).tolist(),
        "redo_tally": redo_tally.tolist(),
        "heads": n,
        "races": kt._races_found(),
    }


def _step_outputs(used: int, first: int, count: int):
    """The vouched op's outputs (rows, next heads, tally) for ``used`` live rows
    of 512 under ``static_structure=first`` and ``structure_rows=count``, with
    256-row query and key tiles and the served levers."""
    config, mesh, operands, weights, _, tiling, options = _served_case(1)
    tiling = dataclasses.replace(
        tiling, block_kv=256, block_kv_compute=64, block_kv_compute_online=32
    )
    options = dict(
        options, static_structure=first, structure_rows=count, sum_bounds=True
    )
    levers = dict(split_items=True, zero_ahead=True, mask_scores=True)
    fn = op.sharded_vouched_stack(
        mesh, config, tiling, _MARGIN, _interpret(False), options=options | levers
    )
    vouch = jnp.asarray(_heads(config, (1, 2)), jnp.int32)
    operands = (*operands[:-1], jnp.asarray([used], jnp.int32))
    out = jax.jit(fn)(*operands, vouch, jnp.zeros(2, jnp.int32), *_weight_list(weights))
    return [np.asarray(value) for value in jax.device_get(out)]


def _assert_served_sums(test, checks: dict) -> None:
    # sum_bounds changes only the peaks; the certificate is a max over each
    # head's rows, so the walk's order (split items, key groups) leaves it.
    test.assertTrue(checks["rows_same"])
    test.assertTrue(checks["certificate_same"])
    test.assertEqual(checks["proven_zero"], 0.0)
    # Layer 1's sums are the reference's fixed-max sums (log2 units, within
    # its q-rounding difference); layer 2's ~170-unit scores pass the
    # window's top on every head.
    for stat in ("top", "inv"):
        np.testing.assert_allclose(
            np.log2(checks[stat]), np.log2(checks[f"reference_{stat}"]), atol=1.0
        )
    test.assertTrue(
        bool((np.asarray(checks["layer2_top"]) > 2.0**mk._SUM_HI).all()),
        checks["layer2_top"],
    )
    # The certificate covers every row the walk computes, padding rows too:
    # their keys and values reach the real rows of the next layer's cut key
    # tile. Layer 2's head 2 peaks at 2^122 on its real rows, but padding row
    # 299 (the last tile's 128 computed rows run to 384) passes 2^128, so its
    # f32 sum is +inf; a certificate over the real rows would read 2^122.
    top2 = np.asarray(checks["layer2_top"])
    real, written = (
        np.asarray(checks[f"layer2_{w}_peak"]) for w in ("real", "written")
    )
    test.assertLess(real[2], 127.0, real)
    test.assertGreater(written[2], 129.0, written)
    for head in range(checks["heads"]):
        if written[head] > 129.0:
            test.assertEqual(top2[head], np.inf, (head, top2))
        elif written[head] < 127.0:
            np.testing.assert_allclose(np.log2(top2[head]), written[head], atol=1.0)
    # Tried heads inside the window: the kernel call with them at a fixed
    # max, vouched for again by its own sums; a tried head outside it: the
    # proven-only call, one recomputation counted.
    test.assertTrue(checks["inside_same"])
    test.assertEqual(checks["inside_next"], checks["inside_next_want"])
    test.assertEqual(checks["inside_tally"], [0, checks["heads"]])
    test.assertTrue(checks["redo_same"])
    test.assertEqual(checks["redo_next"], checks["redo_next_want"])
    test.assertEqual(checks["redo_tally"], [3, 5])
    test.assertFalse(checks["races"])


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestSumVouchedStep(CustomTestCase):
    """sum_vouch (sum_bounds) in the walk serving runs it: each tried head is
    certified by its softmax's row sums, recorded per head over its items
    whatever their order; each branch of a step is a kernel call bit for
    bit."""

    def test_served_walk(self):
        _assert_served_sums(self, _served_sum_checks(1, races=False))

    def test_a_step_of_live_lengths_keeps_the_certificate(self):
        # One program for live lengths 257-512 (structure_rows) runs padding
        # rows their own programs do not. Those rows' sums (+inf at some, see
        # _assert_served_sums) must not reach the certificate, nor their
        # attention the rows: the step's rows, next heads and tally are the
        # live length's own program's.
        for used in (280, 390):
            with self.subTest(used=used):
                own = _step_outputs(used, used, 1)
                for mine, theirs in zip(_step_outputs(used, 257, 256), own):
                    self.assertEqual(mine.tobytes(), theirs.tobytes())
                self.assertTrue(own[1].any())

    def test_sum_vouch_margin_narrows_next_heads_only(self):
        # sum_vouch_margin narrows only the next step's vouched heads; the
        # current step's certificate stays the full [2^-60, 2^104] window.
        config, _, operands, weights, _, _ = _case(1)
        peaks = np.zeros((config.layers, 2, 8, mk.TABLE_LANES), dtype=np.float32)
        # Layer 1 (unproven): head 0 in [-36, 80], head 1 hi=2^90 and head 2
        # lo=2^-45 (in [-52, 96], out of [-36, 80]), head 3 hi=2^105 (out).
        peaks[1, 0, 0, :4] = [2.0**70, 2.0**90, 2.0**10, 2.0**105]
        peaks[1, 1, 0, :4] = [2.0**10, 2.0**10, 2.0**45, 2.0**10]
        peaks_j = jnp.asarray(peaks)
        proven = jnp.asarray([True, False, True])

        def stack(x, named, tables, onehot, cos, sin, used, **kwargs):
            return x, peaks_j

        def run(tried_l1, sum_margin):
            vouch = np.zeros((config.layers, config.heads), dtype=np.int32)
            vouch[1, :4] = tried_l1
            with (
                patch.object(op.kernel, "stack", stack),
                patch.object(op.kernel, "fixed_max_layers", return_value=proven),
            ):
                _, nxt, tally = op.local_vouched_stack(
                    *operands,
                    jnp.asarray(vouch),
                    jnp.zeros(2, jnp.int32),
                    *_weight_list(weights),
                    config=config,
                    tiling=kt._TILING,
                    axis=None,
                    margin=_MARGIN,
                    options=dict(op.STACK_KWARGS, sum_bounds=True),
                    sum_vouch_margin=sum_margin,
                )
            return np.asarray(nxt)[1].tolist(), np.asarray(tally).tolist()

        self.assertEqual(run([1, 1, 1, 0], 8.0), ([1, 1, 1, 0], [0, 3]))
        self.assertEqual(run([1, 1, 1, 0], 24.0), ([1, 0, 0, 0], [0, 3]))
        self.assertEqual(run([1, 1, 1, 0], 82.0), ([0, 0, 0, 0], [0, 3]))
        self.assertEqual(run([1, 1, 1, 0], 100.0), ([0, 0, 0, 0], [0, 3]))
        self.assertEqual(run([1, 1, 1, 1], 0.0), ([1, 1, 1, 0], [1, 0]))
        self.assertEqual(run([1, 1, 1, 1], 24.0), ([1, 0, 0, 0], [1, 0]))

        # op_name stays unchanged at the default and gets a distinct, valid
        # identifier suffix otherwise (-0.0 normalized to 0.0).
        base = op.op_name(config, 8, structured=True, vouched=True)
        self.assertEqual(
            op.op_name(config, 8, structured=True, vouched=True, sum_vouch_margin=8.0),
            base,
        )
        n24 = op.op_name(
            config, 8, structured=True, vouched=True, sum_vouch_margin=24.0
        )
        n12 = op.op_name(
            config, 8, structured=True, vouched=True, sum_vouch_margin=12.5
        )
        self.assertEqual(len({base, n24, n12}), 3)
        for name in (n24, n12):
            self.assertTrue(name.split("::", 1)[1].isidentifier(), name)
        self.assertEqual(
            op.op_name(config, 8, sum_vouch_margin=-0.0),
            op.op_name(config, 8, sum_vouch_margin=0.0),
        )

        # Env option, validation, and hook._op_for keying/forwarding.
        from sglang_tpu.envs import envs as tpu_envs
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import hook

        flag = tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_SUM_VOUCH_MARGIN
        self.assertEqual(hook.Options().sum_vouch_margin, op.SUM_VOUCH_MARGIN)
        for bad in (-1.0, float("nan"), float("inf"), float("-inf")):
            with self.subTest(bad=bad):
                with self.assertRaises(ValueError):
                    run([0, 0, 0, 0], bad)
                with flag.override(bad), self.assertRaises(ValueError):
                    hook.read_options()
        with (
            flag.override(24.0),
            patch.dict(hook._OPS, clear=True),
            patch.object(op, "build_stack_op", side_effect=lambda *a, **k: k) as build,
        ):
            opts = hook.read_options()
            self.assertEqual(opts.sum_vouch_margin, 24.0)
            self.assertEqual(hook._op_for(config, 8, opts)["sum_vouch_margin"], 24.0)
            self.assertEqual(
                hook._op_for(config, 8, hook.Options())["sum_vouch_margin"], 8.0
            )
            self.assertEqual(build.call_count, 2)

    def test_two_devices(self):
        code = """
            print(json.dumps(t._served_sum_checks(2, races=True)))
        """
        stdout = _in_fresh_process(2, code, timeout=5400)
        self.assertNotIn("RACE DETECTED", stdout)
        _assert_served_sums(self, json.loads(stdout.splitlines()[-1]))


_LOWER = r"""
    import hashlib, re
    from jax.experimental import topologies
    from jax.sharding import NamedSharding, PartitionSpec as P
    import jax.numpy as jnp
    import numpy as np
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import reference as ref
    import importlib.util
    if importlib.util.find_spec("libtpu") is None:
        print("SKIP no libtpu")
        raise SystemExit(0)
    devices = topologies.get_topology_desc("tpu7x:1x1x1", "tpu").devices
    mesh = jax.sharding.Mesh(np.asarray(devices), ("sp",))
    config = ref.Config(layers=2)
    rows = 2 * 2048
    packed = {"norm1": (2, 1, config.hidden), "norm2": (2, 1, config.hidden),
              "q_norm": (2, 1, 128), "k_norm": (2, 1, 128),
              "wqkv": (2, 28, config.hidden, 768), "wo": (2, 7, config.width, 768),
              "w13": (2, 56, config.hidden, 512), "w2": (2, 21, config.ffn, 256)}
    def spec(shape, partition, dtype=jnp.bfloat16):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, partition))
    shard = P("sp")
    head = [spec((rows, config.hidden), shard), spec((rows, 128), shard),
            spec((rows, 128), shard), spec((rows, 128), shard),
            spec((2, 6, 16, config.hidden), P()), spec((1,), P(), jnp.int32)]
    weights = [spec(packed[name], P()) for name in op.pack.WEIGHT_ORDER]
    extra = [spec((2, config.heads), P(), jnp.int32), spec((2,), P(), jnp.int32)]
    # The static-structure option's options for a live length 37 rows short
    # of the rows (no query tile of padding: the dense walk).
    options = op.stack_kwargs(2, rows - 37)
    texts = {
        "plain": jax.jit(op.sharded_stack(mesh, config, op.STACK_TILING)).lower(
            *head, *weights).as_text(),
        "vouched": jax.jit(op.sharded_vouched_stack(mesh, config, op.STACK_TILING, 1.1)).lower(
            *head, *extra, *weights).as_text(),
        "structured": jax.jit(op.sharded_stack(
            mesh, config, op.STACK_TILING, options=options)).lower(*head, *weights).as_text(),
        "vouched_structured": jax.jit(op.sharded_vouched_stack(
            mesh, config, op.STACK_TILING, 1.1, options=options)).lower(
            *head, *extra, *weights).as_text(),
    }
    body = re.compile(r'(?:\\22|\\"|")body(?:\\22|\\"|"):\s*(?:\\22|\\"|")([A-Za-z0-9+/=]+)')
    out = {}
    for name, text in texts.items():
        # Each Mosaic kernel body's digest: equal digests, equal bytes.
        bodies = [hashlib.sha256(b.encode()).hexdigest() for b in body.findall(text)]
        out[name] = {"calls": text.count("tpu_custom_call"), "bodies": bodies,
                     "while": text.count("stablehlo.while")}
    print("LOWERED " + json.dumps(out))
"""


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestLoweredForTpu(CustomTestCase):
    """Lowered for two v7x cores at H3's widths: the vouched op's program
    holds the plain op's Mosaic kernel, byte for byte, once (in its loop):
    the heads to try reach the kernel as data. With the static-structure
    option's options, it holds the structured op's kernel."""

    def test_same_kernel_once(self):
        stdout = _in_fresh_process(2, _LOWER, timeout=1800)
        if "SKIP" in stdout:
            if is_in_ci():
                self.fail(f"CI needs libtpu's compile-only client: {stdout.strip()}")
            self.skipTest(f"no compile-only v7x client: {stdout.strip()}")
        line = [line for line in stdout.splitlines() if line.startswith("LOWERED ")]
        lowered = json.loads(line[-1][len("LOWERED ") :])
        plain, vouched = lowered["plain"], lowered["vouched"]
        self.assertEqual((plain["calls"], vouched["calls"]), (1, 1))
        self.assertEqual(len(plain["bodies"]), 1)
        self.assertEqual(vouched["bodies"], plain["bodies"])
        self.assertEqual((plain["while"], vouched["while"]), (0, 1))
        # Both options: the structured op's kernel, once; the structure gives
        # another kernel than the plain op's.
        structured, both = lowered["structured"], lowered["vouched_structured"]
        self.assertEqual((structured["calls"], both["calls"]), (1, 1))
        self.assertEqual(len(structured["bodies"]), 1)
        self.assertEqual(both["bodies"], structured["bodies"])
        self.assertNotEqual(structured["bodies"], plain["bodies"])
        self.assertEqual((structured["while"], both["while"]), (0, 1))


if __name__ == "__main__":
    unittest.main()
