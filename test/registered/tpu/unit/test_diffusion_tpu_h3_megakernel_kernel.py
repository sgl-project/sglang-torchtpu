# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the MiniMax-H3 megakernel
(sglang_tpu.multimodal_gen.minimax_h3.megakernel: kernel, reference, tiling, op).

The kernel runs in Pallas TPU interpret mode, which simulates its DMAs,
semaphores and remote copies, against ``reference`` at a small size, in the
configuration the sglang hook calls: a traced live length, the fixed-max
softmax only on the layers the norm weights prove, bf16. Multi-device cases run
in a fresh process with 2, 4 or 8 CPU devices and the race detector; libtpu's
compile-only client compiles every served configuration for v7x at H3's
widths, from op's own tables. Outside CI, skipped where JAX or libtpu is
unavailable; in CI (SGLANG_IS_IN_CI) a missing one fails.
"""

import dataclasses
import json
import os
import re
import subprocess
import sys
import textwrap
import types
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

# Host-CPU tests: in the TPU image the diffusion platform and JAX would
# otherwise select the TPU.
os.environ.setdefault("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
os.environ.setdefault("JAX_PLATFORMS", "cpu")
# XLA:CPU runs reductions of 4,096 or more elements as YNNPACK kernels, whose
# summation order the host CPU and the size pick. XLA's own reductions sum a
# row in one order at every row count, as the bit-for-bit checks of programs
# of two query widths need (a 128-row narrowed tail against 256 rows).
_XLA_CPU_FLAGS = "--xla_cpu_experimental_ynn_fusion_type="
os.environ["XLA_FLAGS"] = f"{os.environ.get('XLA_FLAGS', '')} {_XLA_CPU_FLAGS}"

import numpy as np

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci

register_tpu_ci(
    est_time=2600,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "diffusion"],
)

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir, os.pardir)
)
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

from sglang_tpu.multimodal_gen.minimax_h3.megakernel import bounds  # noqa: E402

try:
    import jax
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import PartitionSpec as P

    _HAS_JAX = True
except ImportError:  # pragma: no cover - depends on JAX availability
    if is_in_ci():
        raise
    _HAS_JAX = False

if _HAS_JAX:
    # Outside the guard: an error in the kernel package fails the tests.
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import kernel as mk
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import reference as ref
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import tiling as tl

try:
    import torch

    _HAS_TORCH = True
except Exception:  # pragma: no cover
    _HAS_TORCH = False

_SKIP = "Requires JAX with Pallas TPU interpret mode"

if _HAS_JAX:
    # Two heads a device on up to two devices, the real head and RoPE widths.
    _CONFIG = ref.Config(hidden=256, heads=4, head_dim=128, ffn=512, layers=2)
    # Packing of the tiny config: two heads a QKV tile, 128-column tiles.
    _PACK = {"qkv_heads": 2, "out_cols": 128, "ffn_cols": 128, "down_cols": 128}
    # Two query tiles a device at 256 rows, two compute steps a key tile.
    _TILING = tl.Tiling(
        qkv_rows=64,
        mlp_rows=64,
        block_q=128,
        block_kv=64,
        block_kv_compute=32,
        sub_rows=32,
        n_chunk=128,
        chunk_rows=16,
        epilogue_rows=32,
        stage_slots=3,
    )
    # static_structure cases: 256-row query tiles, so a 512-row device can
    # end its real rows in either one; a cut key tile of two fixed-max and
    # four online sub-blocks.
    _STRUCTURE_TILING = dataclasses.replace(
        _TILING, block_q=256, block_kv_compute_online=16
    )
# Relative L2 and max errors a correct kernel stays under. The reference
# rounds where the kernel rounds (q with the softmax scale, the fixed-max
# offset), so what is left is the online softmax's running max and the
# accumulation order: 1.3-1.6e-3 L2 with one online layer of 4 heads, 2.5e-3
# of 8 heads; a padding key leaked into the fixed-max layer alone gives
# 5.2e-3, a swapped weight or a stale buffer ~10x.
_L2, _MAX = 3.5e-3, 1e-2
# The wide paths' tests (test_wide_phase_c_match_reference,
# test_wide_phase_a_db_match_reference) use 8 heads, and their 512-row, 2-layer
# inputs are over _L2 on main's kernel too (073578b59e, which has neither
# path): 3.75e-3 (phase C) and 3.54e-3 (phase A) L2 there, the wide paths
# 3.84e-3 and 3.53e-3 (interpret mode on the CPU). A padding key leaked into
# the fixed-max heads exceeds their bound on the same inputs (6.6e-3 to
# 7.7e-3); their max errors (6.14e-3 at most) stay under _MAX.
_L2_WIDE = 4.5e-3
# What the sglang hook passes besides the operands: the kernel derives the
# fixed-max layers from the norm weights (nothing vouched), no peaks.
_LOSSLESS = dict(fixed_heads=None, return_peaks=False)
# The released FL2VA transformer/config.json.
_RELEASED = {
    "hidden_size": 5376,
    "num_layers": 50,
    "num_attention_heads": 56,
    "attention_head_dim": 128,
    "ffn_hidden_size": 14336,
    "rope_inv_freq_len": 16,
    "norm_eps": 1e-05,
    "qk_norm_eps": 1e-05,
}


# The six served cells (the verification jobs' server environments): per
# chip count (g4 / g2 / g1: 8, 4 and 2 devices) the base options and the
# adopted ones; devices, rows a device, the structured calls' levers and
# tiling bounds (the adopted ones: benchmark/tpu/diffusion/minimax_h3.sh's).
# Every cell runs the vouched, structured op.
_COMMON_LEVERS = frozenset(
    {
        "lean_cut",
        "split_items",
        "modulate_pieces",
        "uniform_adaln",
        "zero_ahead",
        "mask_scores",
    }
)
_ADOPTED_LEVERS = frozenset({"sum_vouch", "cast_first", "step_tables", "slab_modulate"})
_CELLS = {
    ("g4", "base"): (8, 4864, _COMMON_LEVERS | {"wide_kv", "epilogue_chunks"}, ""),
    ("g2", "base"): (
        4,
        9600,
        _COMMON_LEVERS | {"wide_kv_online", "prefetch_down"},
        "block_q=3840+split_q_tiles=1",
    ),
    ("g1", "base"): (
        2,
        19200,
        _COMMON_LEVERS | {"wide_kv_online"},
        "key_tile=0+block_q=3840",
    ),
    ("g4", "adopted"): (
        8,
        4864,
        _COMMON_LEVERS | {"epilogue_chunks"} | _ADOPTED_LEVERS,
        "block_q=4864+key_tile=4608+block_kv_compute=512+block_kv_compute_online=512",
    ),
    ("g2", "adopted"): (
        4,
        9600,
        _COMMON_LEVERS | {"wide_kv_online", "prefetch_down"} | _ADOPTED_LEVERS,
        "block_q=3840+key_tile=4096+block_kv_compute=1024+block_kv_compute_online=512"
        "+split_q_tiles=1+epilogue_rows=160+qkv_rows=480+mlp_rows=480",
    ),
    ("g1", "adopted"): (
        2,
        19200,
        _COMMON_LEVERS | {"wide_kv_online"} | _ADOPTED_LEVERS,
        "key_tile=4096+block_q=3840+block_kv_compute=1024+block_kv_compute_online=512"
        "+epilogue_rows=160+qkv_rows=480+mlp_rows=480",
    ),
}


# ------------------------------------------------------------------ fixtures


def _blocks(config, seed=0):
    """Checkpoint-layout blocks with weights scaled like a trained DiT's."""
    rng = np.random.default_rng(seed)
    hidden, width, ffn, dim = config.hidden, config.width, config.ffn, config.head_dim

    def normal(*shape, scale):
        return (rng.standard_normal(shape) * scale).astype(np.float32)

    return [
        {
            "attn.qkv_proj.weight": normal(3 * width, hidden, scale=0.06),
            "attn.out_proj.weight": normal(hidden, width, scale=0.04),
            "mlp.fc1.weight": normal(2 * ffn, hidden, scale=0.06),
            "mlp.fc2.weight": normal(hidden, ffn, scale=0.04),
            "norm1.weight": 1 + normal(hidden, scale=0.1),
            "norm2.weight": 1 + normal(hidden, scale=0.1),
            # A score sees the q and k norms almost only as their product;
            # RoPE's cross terms, w_q[i] w_k[i + 48], tell them apart once
            # each dim's weight differs, as a log-normal spread does.
            "attn.q_norm.weight": np.exp(normal(dim, scale=0.6)),
            "attn.k_norm.weight": np.exp(normal(dim, scale=0.6)),
        }
        for _ in range(config.layers)
    ]


def _request(config, tokens, seed=1):
    """A packed request: rows, AdaLN tables, one-hot, RoPE tables."""
    rng = np.random.default_rng(seed)
    steps, time_dim = 2, 64
    adaln_input = rng.standard_normal((steps, time_dim)).astype(np.float32)
    weights = rng.standard_normal((config.layers, 18 * config.hidden, time_dim))
    biases = rng.standard_normal((config.layers, 18 * config.hidden))
    rows = rng.integers(0, 3 * steps, size=tokens)
    # Long runs of one row, as [text | keyframes | audio | video] packs.
    rows[: tokens // 3] = 1
    rows[tokens // 3 : tokens // 2] = 3
    positions = np.stack(
        (np.arange(tokens) % 17, np.arange(tokens) % 5, np.arange(tokens) % 7),
        axis=-1,
    ).astype(np.float32)
    inv_freq = 10000.0 ** (-np.arange(0, 32, 2) / 32)
    cos, sin = ref.rope_tables(
        jnp.asarray(positions), jnp.asarray(inv_freq, jnp.float32), config
    )
    return {
        "x": jnp.asarray(rng.standard_normal((tokens, config.hidden)), jnp.bfloat16),
        "tables": ref.adaln_tables(
            jnp.asarray(adaln_input),
            jnp.asarray(weights * 0.05, jnp.float32),
            jnp.asarray(biases * 0.05, jnp.float32),
        ),
        "rows": rows,
        "onehot": ref.table_onehot(jnp.asarray(rows)),
        "cos": cos,
        "sin": sin,
        "positions": positions,
        "inv_freq": inv_freq,
    }


def _relative_error(got, want):
    return float(np.abs(got - want).max() / np.abs(want).max())


def _errors(got, want):
    """(relative L2, max relative) error of ``got``'s real rows, both
    infinite if any of them is not finite."""
    got = np.asarray(got, np.float32)[: want.shape[0]]
    if not np.isfinite(got).all():
        return float("inf"), float("inf")
    return (
        float(np.linalg.norm(got - want) / np.linalg.norm(want)),
        _relative_error(got, want),
    )


def _weights(config, norm_scale=None, pack=None):
    """Packed blocks; ``norm_scale``: per layer, a factor on the q and k norm
    weights (small ones put a layer's softmax at a fixed max)."""
    weights = dict(ref.pack_weights(_blocks(config), config, **(pack or _PACK)))
    if norm_scale is not None:
        factor = np.asarray(norm_scale, np.float32)[:, None, None]
        for name in ("q_norm", "k_norm"):
            weights[name] = (weights[name].astype(np.float32) * factor).astype(
                weights[name].dtype
            )
    return weights


def _run(
    sp=1,
    *,
    rows=256,
    used=None,
    layers=2,
    heads=None,
    traced=True,
    races=False,
    norm_scale=None,
    tiling=None,
    fixture_rows=None,
    pad_seed=None,
    weights=None,
    config=None,
    pack=None,
    **kwargs,
):
    """The kernel on ``sp`` devices of ``rows`` rows, as the hook calls it.

    Args:
      used: Real rows of the sequence; default all but the last 37.
      traced: Pass ``used`` as a traced ``[1]`` int32 operand (the hook's
        ``cu_seqlens[1:2]``), else as a Python int.
      races: Run the interpreter's race detector, with eager DMAs.
      fixture_rows: Cut the operands from a request of this many rows (the
        same real rows at another row count).
      pad_seed: Replace the padding rows of ``x`` (rows ``used`` on) with
        other finite values drawn from this seed; the real rows unchanged.
      weights: Packed weights in place of ``_weights(config, norm_scale)``.
      config, pack: In place of ``_CONFIG`` and ``_PACK``.
      kwargs: More ``stack`` arguments, over ``_LOSSLESS``.

    Returns:
      ``[sp rows, H]`` bf16, every row the kernel returns (the padding too),
      ``[used, H]`` f32 from the reference, and whether a race was found.
    """
    total = rows * sp
    used = total - 37 if used is None else used
    config = config or _CONFIG
    config = dataclasses.replace(config, layers=layers, heads=heads or config.heads)
    if weights is None:
        weights = _weights(config, norm_scale, pack)
    fixture = _request(config, max(total, fixture_rows or 0))
    operands = [fixture[name][:total] for name in ("x", "onehot", "cos", "sin")]
    if pad_seed is not None:
        other = np.random.default_rng(pad_seed).standard_normal(
            (total - used, config.hidden)
        )
        operands[0] = operands[0].at[used:].set(jnp.asarray(other, jnp.bfloat16))
    interpret = pltpu.InterpretParams(
        detect_races=races, dma_execution_mode="eager" if races else "on_wait"
    )
    options = dict(_LOSSLESS, **kwargs)

    def local(x, onehot, cos, sin, weights, tables, live):
        return mk.stack(
            x,
            weights,
            tables,
            onehot,
            cos,
            sin,
            live[0] if traced else used,
            config=config,
            tiling=tiling or _TILING,
            axis="sp" if sp > 1 else None,
            interpret=interpret,
            **options,
        )

    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:sp]), ("sp",))
    shard = P("sp")
    got = jax.jit(
        jax.shard_map(
            local,
            mesh=mesh,
            in_specs=(shard, shard, shard, shard, P(), P(), P()),
            out_specs=shard,
            check_vma=False,
        )
    )(*operands, weights, fixture["tables"], jnp.asarray([used], jnp.int32))
    got = np.asarray(got)
    want = ref.reference_stack(
        *operands[:1],
        weights,
        fixture["tables"],
        *operands[1:],
        used,
        config,
        fixed=_fixed_heads(weights, config, options.get("fixed_heads")),
    )
    return got, np.asarray(want, np.float32)[:used], _races_found()


def _fixed_heads(weights, config, tried=None):
    """``[L, heads]`` bool: the heads ``stack`` runs at a fixed max, every head
    of the layers the norm weights prove and ``tried`` (its ``fixed_heads``),
    for the reference to round alike."""
    proof = bounds.fixed_max_layers(weights["q_norm"], weights["k_norm"])
    fixed = proof.heads(config.heads)
    if tried is not None:
        fixed = fixed | np.asarray(tried, bool)
    return jnp.asarray(fixed)


def _races_found():
    """The race detector's verdict on the last interpreted kernel."""
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc

    return bool(ipc.races is not None and ipc.races.races_found)


def _same_bits(a, b):
    return bool(
        np.array_equal(np.asarray(a).view(np.uint16), np.asarray(b).view(np.uint16))
    )


def _in_fresh_process(devices, code, timeout):
    """Runs ``code`` (this module imported as ``t``) with ``devices`` CPU
    devices; returns its stdout."""
    prelude = textwrap.dedent(
        f"""
        import os, sys
        sys.path.append({_REPO_ROOT!r})
        sys.path.insert(0, {os.path.dirname(os.path.abspath(__file__))!r})
        import types, unittest
        try:
            import sglang.test.ci.ci_register, sglang.test.test_utils  # noqa: F401
        except Exception:  # only the helpers of this module are needed here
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
        import test_diffusion_tpu_h3_megakernel_kernel as t
        """
    )
    env = dict(
        os.environ,
        XLA_FLAGS=f"--xla_force_host_platform_device_count={devices} {_XLA_CPU_FLAGS}",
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


# --------------------------------------------------------------------- tests


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestReference(CustomTestCase):
    """The reference and its operands are H3's block on the checkpoint."""

    @unittest.skipUnless(_HAS_TORCH, "needs torch")
    def test_reference_is_sglangs_block(self):
        # sglang's own MiniMaxH3DiTBlock (eager, SDPA attention) holding the
        # checkpoint-layout weights, against the reference on the packed ones:
        # the reference's math, its operand layout (pack_weights, rope_tables,
        # table_onehot) and its rounding are sglang's block. Both take the
        # same AdaLN rows (the block's adaln_params). Two blocks, 91 live rows
        # of 128 (the padding attends itself only), bf16 both ways.
        sglang = _sglang_dit()
        dit = sglang["dit"]
        layers = _blocks(_CONFIG)
        weights = ref.pack_weights(layers, _CONFIG, **_PACK)
        tokens, used = 128, 91
        fixture = _request(_CONFIG, tokens)
        rows = torch.tensor(fixture["rows"])
        angles = torch.tensor(fixture["positions"])[:, :, None] * torch.tensor(
            fixture["inv_freq"], dtype=torch.float32
        )
        angles = angles.reshape(tokens, -1)
        cache = dit._rope_cos_sin_cache(
            torch.cat((angles, angles), dim=-1), dtype=torch.bfloat16
        )
        kwargs = dict(
            combined_indices=rows,
            rope_cache=(cache, torch.arange(tokens)),
            cu_seqlens=torch.tensor([0, used, tokens], dtype=torch.int32),
            cu_seqlens_host=(0, used, tokens),
            max_seqlen=used,
        )
        x = fixture["x"]
        want = torch.tensor(np.asarray(fixture["x"], np.float32)).bfloat16()
        for index, layer_weights in enumerate(layers):
            layer = {name: value[index] for name, value in weights.items()}
            tables = fixture["tables"][index]
            x = ref.reference_layer(
                x,
                layer,
                tables,
                fixture["onehot"],
                fixture["cos"],
                fixture["sin"],
                used,
                _CONFIG,
            )
            block = _sglang_block(sglang, layer_weights, index)
            params = tuple(
                torch.tensor(np.asarray(tables[k], np.float32)).bfloat16()
                for k in range(6)
            )
            with torch.no_grad():
                want = block(want, adaln_input=None, adaln_params=params, **kwargs)
        got = np.asarray(x, np.float32)[:used]
        self.assertLess(_relative_error(got, want.float().numpy()[:used]), 1.5e-2)

    @unittest.skipUnless(_HAS_TORCH, "needs torch")
    def test_adaln_tables_read_the_projection_as_view_and_chunk(self):
        rng = np.random.default_rng(2)
        steps, time_dim, hidden = 3, 32, 128
        adaln_input = rng.standard_normal((steps, time_dim)).astype(np.float32)
        weight = rng.standard_normal((1, 18 * hidden, time_dim)).astype(np.float32)
        bias = rng.standard_normal((1, 18 * hidden)).astype(np.float32)
        got = ref.adaln_tables(
            jnp.asarray(adaln_input), jnp.asarray(weight), jnp.asarray(bias)
        )
        # MiniMaxH3AdalnProj: linear -> view(3 M, 6 H) -> chunk(6).
        out = torch.addmm(
            torch.tensor(bias[0]).bfloat16(),
            torch.tensor(adaln_input).bfloat16(),
            torch.tensor(weight[0]).bfloat16().T,
        )
        want = out.view(3 * steps, 6 * hidden).chunk(6, dim=-1)
        self.assertEqual(got.shape, (1, 6, 16, hidden))
        for k in range(6):
            np.testing.assert_allclose(
                np.asarray(got[0, k, : 3 * steps], np.float32),
                want[k].float().numpy(),
                rtol=2e-2,
                atol=2e-2,
            )
        self.assertFalse(np.asarray(got[0, :, 3 * steps :], np.float32).any())

    def test_config_reads_the_released_transformer_config(self):
        config = ref.Config.from_transformer_config(_RELEASED)
        self.assertEqual(config, ref.Config())
        self.assertEqual(config.width, 7168)

    def test_pack_weights_refuses_tiles_off_the_lanes(self):
        for widths in ({"out_cols": 64}, {"ffn_cols": 96}, {"qkv_heads": 3}):
            with self.subTest(**widths):
                with self.assertRaisesRegex(ValueError, "cannot tile"):
                    ref.pack_weights(_blocks(_CONFIG), _CONFIG, **{**_PACK, **widths})


def _whole_tiling(rows):
    """One ``rows``-row query tile a device over 1,024 / 512-key sub-blocks
    with the served phase tiles (704 / 640 rows, 24 staging slots)."""
    return dataclasses.replace(
        tl.Tiling(sub_rows=640, stage_slots=24, qkv_rows=704, mlp_rows=640),
        chunk_rows=80,
        block_q=rows,
        key_tile=2048,
        block_kv_compute=1024,
        block_kv_compute_online=512,
    )


def _scratch_held(config, tiling, rows, used):
    """Every total of VMEM bytes the kernel of a served structured call on
    one device holds in nested ``run_scoped`` calls, from a trace."""
    from jax.experimental import pallas as pl

    run_scoped, held, totals = pl.run_scoped, [0], set()

    def recorded(fn, *scratch):
        size = sum(
            int(np.prod(a.shape)) * jnp.dtype(a.dtype).itemsize
            for a in scratch
            if getattr(a, "memory_space", None) == mk.pltpu.VMEM
        )
        held[0] += size
        totals.add(held[0])
        try:
            return run_scoped(fn, *scratch)
        finally:
            held[0] -= size

    hidden, ffn, width, dim = config.hidden, config.ffn, config.width, config.head_dim
    shapes = {
        "norm1": (1, hidden),
        "norm2": (1, hidden),
        "q_norm": (1, dim),
        "k_norm": (1, dim),
        "wqkv": (config.heads // 2, hidden, 6 * dim),
        "wo": (hidden // 768, width, 768),
        "w13": (ffn // 256, hidden, 512),
        "w2": (hidden // 256, ffn, 256),
    }
    weights = {
        name: jax.ShapeDtypeStruct((config.layers, *shape), jnp.bfloat16)
        for name, shape in shapes.items()
    }
    rows_of = [
        jax.ShapeDtypeStruct((rows, size), jnp.bfloat16)
        for size in (hidden, 128, dim, dim)
    ]
    tables = jax.ShapeDtypeStruct((config.layers, 6, 16, hidden), jnp.bfloat16)

    def call(weights, rows_of, tables, live):
        x, onehot, cos, sin = rows_of
        return mk.stack(
            *(x, weights, tables, onehot, cos, sin, live[0]),
            config=config,
            tiling=tiling,
            narrow_tail=True,
            static_structure=used,
            uniform_adaln=True,
            slab_modulate=True,
            sum_bounds=True,
            **_LOSSLESS,
        )

    with patch.object(pl, "run_scoped", recorded):
        jax.eval_shape(
            call, weights, rows_of, tables, jax.ShapeDtypeStruct((1,), jnp.int32)
        )
    return totals


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestTiling(CustomTestCase):
    """Bounds cut down to divide a shape; padded rows that tile well."""

    def test_refuses_shapes_it_cannot_tile(self):
        tiling = tl.Tiling(qkv_rows=64, mlp_rows=64, block_q=128, sub_rows=32)
        with self.assertRaisesRegex(ValueError, "multiple of 128 rows"):
            tiling.fit(_CONFIG, 96, 1)
        with self.assertRaisesRegex(ValueError, "split 3 ways"):
            tiling.fit(_CONFIG, 128, 3)
        # 56 heads split 1, 2, 4 and 8 ways, not 16.
        with self.assertRaisesRegex(ValueError, "split 16 ways"):
            tl.Tiling().fit(ref.Config(), 2048, 16)

    def test_padded_rows_fit_the_tiling(self):
        tiling = tl.Tiling(qkv_rows=64, mlp_rows=64, block_q=128, sub_rows=32)
        self.assertEqual(tl.padded_rows(1, 1, tiling), 128)
        self.assertEqual(tl.padded_rows(129, 2, tiling), 256)
        # 5 s at 768x1344 and at 512x896 on 8 devices: 3% and 7% padding,
        # row tiles of 512/512 and 640/480 rows.
        released = tl.Tiling()
        for tokens, rows, qkv, mlp in (
            (31696, 32768, 512, 512),
            (14394, 15360, 640, 480),
        ):
            with self.subTest(tokens=tokens):
                self.assertEqual(tl.padded_rows(tokens, 8, released), rows)
                fitted = released.fit(ref.Config(), rows // 8, 8)
                self.assertEqual((fitted.qkv_rows, fitted.mlp_rows), (qkv, mlp))
        # A bound off its granule still ends; one no row count meets takes the
        # fewest rows.
        self.assertEqual(tl.padded_rows(31696, 8, tl.Tiling(block_q=192)), 32768)
        self.assertEqual(tl.padded_rows(1000, 1, tl.Tiling(mlp_rows=96)), 1024)

    def test_key_tiles_take_whole_mxu_passes(self):
        # 10 s, 4 s and 5 s at 768x1344 and 5 s at 512x896 on 8 devices: the
        # largest multiple of 256 that divides the rows, not 1920 or 2112.
        released = tl.Tiling()
        for rows, block_kv in (
            (76800, 2560),
            (33792, 1536),
            (32768, 2048),
            (15360, 2560),
        ):
            with self.subTest(rows=rows):
                self.assertEqual(
                    released.fit(ref.Config(), rows // 8, 8).block_kv, block_kv
                )
        # Rows off 256, or a 16-row divisor over twice the 256 one, keep the
        # 16-row rule.
        self.assertEqual(tl.kv_divisor(128, 2560), 128)
        self.assertEqual(tl.kv_divisor(16 * 2047, 2560), 1424)
        self.assertEqual(tl.kv_divisor(256 * 292, 2560), 2336)

    def test_adopted_cells_take_the_recipes_tiling(self):
        # The adopted cells' bounds are the TILING of
        # benchmark/tpu/diffusion/minimax_h3.sh at their device count.
        recipe = os.path.join(
            os.path.dirname(os.path.abspath(__file__)),
            "../../../../benchmark/tpu/diffusion/minimax_h3.sh",
        )
        with open(recipe, encoding="utf-8") as file:
            text = file.read()
        for chips in ("g1", "g2", "g4"):
            devices, _, _, bounds = _CELLS[(chips, "adopted")]
            with self.subTest(chips=chips, devices=devices):
                (tiling,) = re.findall(
                    rf"\b{devices}\) layout=\([^)]*?"
                    r"SGLANG_TPU_OPT_H3_MEGAKERNEL_TILING=(\S+)",
                    text,
                )
                self.assertEqual(bounds, tiling)

    @unittest.skipUnless(_HAS_TORCH, "needs torch (op imports pack)")
    def test_served_cells_tile_from_op_tables(self):
        # Every served cell's structured call, from op's own tables
        # (op.call_plan with the cell's levers and tiling bounds): phase A / C
        # row tiles are the largest 16-row multiples under STACK_TILING's 704
        # / 640 that divide the rows (704: a 768-row phase A tile with 24
        # staging slots does not fit VMEM), or the adopted 4- and 2-chip
        # bounds' 480; query tiles STACK_TILING's 4,096 cut to 2,432 at 4,864
        # rows, or the bounds' 3,840 (split across two devices at 9,600 rows)
        # and 4,864; key tiles the largest 256-row multiple under 2,560 that
        # divides all rows (key_tile=0 at 2 x 19,200 in place of
        # STRUCTURED_TILINGS' 2,048), or the adopted bounds' 4,608 (8 chips)
        # and 4,096; the sub-blocks of each softmax, the chunk and epilogue
        # rows. Each cell pads a 1344x768x124 request (up to 37,757 live rows)
        # to its rows.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

        want = {
            ("g4", "base"): (608, 608, 2432, 2048, (2048, 1024), 32, 32),
            ("g2", "base"): (640, 640, 3840, 2560, (1280, 640), 80, 64),
            ("g1", "base"): (640, 640, 3840, 2560, (1280, 640), 80, 64),
            ("g4", "adopted"): (608, 608, 4864, 4608, (512, 512), 32, 32),
            ("g2", "adopted"): (480, 480, 3840, 4096, (1024, 512), 80, 160),
            ("g1", "adopted"): (480, 480, 3840, 4096, (1024, 512), 80, 160),
        }
        config = ref.Config()
        self.assertEqual(set(want), set(_CELLS))
        for cell, (devices, rows, levers, bounds) in _CELLS.items():
            with self.subTest(cell=cell):
                plan = op.call_plan(
                    devices,
                    rows,
                    rows * devices,
                    levers,
                    op.parse_tiling(bounds),
                    config,
                )
                fitted = plan.tiling.fit(config, rows, devices)
                subs = tuple(
                    tl.divisor(fitted.block_kv, compute, 16)
                    for compute in (
                        fitted.block_kv_compute,
                        fitted.block_kv_compute_online,
                    )
                )
                got = (
                    fitted.qkv_rows,
                    fitted.mlp_rows,
                    fitted.block_q,
                    fitted.block_kv,
                    subs,
                    fitted.chunk_rows,
                    fitted.epilogue_rows,
                )
                self.assertEqual(got, want[cell])
                self.assertIn(rows, op.structured_rows(devices))
                self.assertGreaterEqual(rows * devices, 37757)

    @unittest.skipUnless(_HAS_TORCH, "needs torch (op imports pack)")
    def test_r2v_rows_take_their_own_tiling(self):
        # A 5 s R2V clip does not fit 4 chips' 4,864 rows: it pads to 5,760
        # rows a device at 1344x768 and 5,376 at 1280x704. There the recipe's
        # structured call ignores the recipe's overrides (block_q=4864 would
        # cut 5,760 to 1,920): one query tile a device, a structure in the
        # dense walk and the structured levers; 4,864 rows keep the overrides.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

        config = ref.Config()
        devices, _, levers, bounds = _CELLS[("g4", "adopted")]
        overrides = op.parse_tiling(bounds)
        levers = op.effective_levers(levers, vouched=True)
        for rows, used, want in (
            (5760, 45999, (640, 640, 5760, 3072, (1024, 512))),
            (5376, 41263, (672, 448, 5376, 2048, (1024, 512))),
        ):
            with self.subTest(rows=rows):
                self.assertEqual(
                    tl.padded_rows(used, devices, op.ROWS_TILING, config),
                    rows * devices,
                )
                structure = op.static_structure(
                    used, devices, rows, config, levers, overrides
                )
                plan = op.call_plan(devices, rows, structure, levers, overrides, config)
                fitted = plan.tiling.fit(config, rows, devices)
                subs = tuple(
                    tl.divisor(fitted.block_kv, compute, 16)
                    for compute in (
                        fitted.block_kv_compute,
                        fitted.block_kv_compute_online,
                    )
                )
                got = (
                    fitted.qkv_rows,
                    fitted.mlp_rows,
                    fitted.block_q,
                    fitted.block_kv,
                    subs,
                )
                self.assertEqual(got, want)
                self.assertGreater(structure, 0)
                self.assertLess(rows * devices - structure, fitted.block_q)
                for option in ("cut_kv_compute", "split_items", "sum_bounds"):
                    self.assertTrue(plan.options.get(option), option)
        plan = op.call_plan(devices, 4864, 37633, levers, overrides, config)
        self.assertEqual(plan.tiling.fit(config, 4864, devices).block_q, 4864)

    @unittest.skipUnless(_HAS_TORCH, "needs torch (op imports pack)")
    def test_structured_tilings_keep_their_tiles(self):
        # fit cuts a bound that does not divide the rows to a smaller tile and
        # raises nothing, as the recipe's block_q=4864 does at 5,760 rows
        # (1,920-row query tiles: slower than the generic walk). Every rule
        # row count keeps the query tiles it was timed with and the rule's key
        # tiles of whole 1,024 / 512-key sub-blocks, with and without the
        # overrides: the recipe's 4-chip key bounds (4,608-key tiles of
        # 512-key sub-blocks) apply at its structured 4,864 rows, and overflow
        # scoped VMEM at some rule counts.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

        config = ref.Config()
        recipe = op.parse_tiling(_CELLS[("g4", "adopted")][3])
        split = {rows: 1 if rows <= 6528 else 2 for rows in op.RULE_ROWS[8]}
        thirds = (7296, 8064, 8832, 9600, 10368, 11136, 13440, 13824, 14208)
        split |= dict.fromkeys((*thirds, 14592, 14976), 3)
        wide = {5632, 5760, 6144, 6272, 6400, 11264, 11520, 12288, 12544}
        for rows in op.RULE_ROWS[8]:
            for overrides in ((), recipe, op.parse_tiling("epilogue_rows=48")):
                with self.subTest(rows=rows, overrides=overrides):
                    tiling = op.structured_tiling(8, rows, overrides=overrides)
                    fitted = tiling.fit(config, rows, 8)
                    keys = (3072 if rows in wide else 2048, 1024, 512)
                    self.assertEqual(
                        (
                            fitted.block_q,
                            fitted.block_kv,
                            fitted.block_kv_compute,
                            fitted.block_kv_compute_online,
                        ),
                        (rows // split.get(rows, 1), *keys),
                    )
        fitted = op.structured_tiling(
            8, 5760, overrides=op.parse_tiling("epilogue_rows=48")
        ).fit(config, 5760, 8)
        self.assertEqual(fitted.epilogue_rows, 32)
        for shapes in op.KV_GROUP_SHAPES.values():
            for devices, rows in shapes:
                self.assertIn(rows, op.structured_rows(devices))
        self.assertIsNone(op.structured_tiling(8, 4736))
        self.assertIsNone(op.structured_tiling(4, 4352))

    @unittest.skipUnless(_HAS_TORCH, "needs torch (op imports pack)")
    def test_no_structure_over_a_query_tile_of_padding(self):
        # At 8 devices a structured call with a whole query tile of padding is
        # slower than the generic walk (3.2x at 4,352 rows and 30,098 live);
        # 4,864 rows with the recipe's 4,864-row tiles, without them 2,432.
        # The 1-, 2- and 8-chip shapes keep their structures there.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op, pack

        recipe = op.parse_tiling(_CELLS[("g4", "adopted")][3])
        for rows, overrides, tile in (
            (4352, recipe, 4352),
            (4864, recipe, 4864),
            (4864, (), 2432),
            (6656, recipe, 3328),
        ):
            with self.subTest(rows=rows, tile=tile):
                for used, dense in (
                    (rows * 8 - tile, False),
                    (rows * 8 - tile + 1, True),
                ):
                    got = op.static_structure(
                        used, 8, rows, ref.Config(), overrides=overrides
                    )
                    self.assertEqual(got > 0, dense, used)
        for devices, rows in ((16, 2432), (4, 9600), (2, 19456)):
            config = dataclasses.replace(
                ref.Config(), heads=pack.padded_heads(56, devices)
            )
            self.assertGreater(op.static_structure(15_000, devices, rows, config), 0)

    @unittest.skipUnless(_HAS_TORCH, "needs torch (op imports pack)")
    def test_one_structure_a_step_of_live_lengths(self):
        # Every structure is a compile on a request's first call. At the rule's
        # rows the live lengths of a step share one, whose loops reach the
        # step's end; the shapes of STRUCTURED_TILINGS keep 128-row steps.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

        config = ref.Config()
        recipe = op.parse_tiling(_CELLS[("g4", "adopted")][3])
        for devices, rows, step in (
            (8, 1792, 128),
            (8, 2048, 256),
            (8, 3840, 256),
            (8, 4352, 512),
            (8, 5760, 512),
            (8, 9216, 512),
            (8, 14208, 512),
            (8, 4864, 128),
            (4, 9600, 128),
            (2, 19200, 128),
            (16, 2432, 128),
        ):
            self.assertEqual(op.structure_step(devices, rows), step, (devices, rows))
        for rows in op.RULE_ROWS[8]:
            total, step = rows * 8, op.structure_step(8, rows)
            fitted = op.structured_tiling(8, rows, overrides=recipe).fit(
                config, rows, 8
            )
            ends = {}
            for used in range(total - fitted.block_q + 1, total + 1, 61):
                first = op.static_structure(used, 8, rows, config, overrides=recipe)
                plan = op.call_plan(8, rows, first, overrides=recipe, config=config)
                count = plan.options.get("structure_rows")
                last = (
                    first + count - 1
                    if count
                    else op.structure_span(used, step, fitted)[1]
                )
                self.assertLessEqual(first, used)
                self.assertLessEqual(used, last)
                self.assertLessEqual(last - first, step - 1)
                for tile in (fitted.block_q, fitted.block_kv):
                    self.assertEqual((first - 1) // tile, (last - 1) // tile)
                self.assertEqual(ends.setdefault(first, last), last)
            # No more programs than steps, plus one a key tile starts inside.
            tiles = -(-fitted.block_q // fitted.block_kv) + 1
            self.assertLessEqual(len(ends), fitted.block_q // step + 1 + tiles)

    @unittest.skipUnless(_HAS_TORCH, "needs torch (op imports pack)")
    def test_replaced_rows_take_a_structure(self):
        # Every live length padded_rows gives a replaced count: the new count
        # holds it and runs a structured call, the old one has no tiling.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

        config, seen = ref.Config(), set()
        for used in range(64_000, 120_000, 64):
            rows = tl.padded_rows(used, 8, op.ROWS_TILING, config) // 8
            if (8, rows) not in op.STRUCTURED_ROWS:
                continue
            seen.add(rows)
            self.assertIsNone(op.structured_tiling(8, rows))
            count = op.STRUCTURED_ROWS[8, rows]
            self.assertLessEqual(used, count * 8)
            self.assertGreater(op.static_structure(used, 8, count, config), 0)
        self.assertEqual(seen, {8448, 9856, 14336, 14848})

    def test_vmem_estimate(self):
        # phase_scratch is what the kernel asks run_scoped for, traced at H3's
        # widths. Its phase C is the one-pass phase C: 768-row tiles (7 at
        # 5,376 rows, which 4-tile groups do not divide) take that path. The
        # 640-row bound's 448-row tiles (12) take the two-pass phase C
        # (kernel _use_c_2x), which holds less here. scoped_vmem's verdict on
        # tilings libtpu's compile-only tpu7x client refused (used MiB in the
        # comments) and compiled.
        config = ref.Config(layers=1)
        one_pass = dataclasses.replace(_whole_tiling(5376), mlp_rows=768)
        held = _scratch_held(config, one_pass, 5376, used=5300)
        want = mk.phase_scratch(config, one_pass.fit(config, 5376, 1), 2)
        self.assertLessEqual(set(want), held)
        self.assertEqual(max(want), max(held))
        tiling = _whole_tiling(5376)
        held = _scratch_held(config, tiling, 5376, used=5300)
        phase_a, phase_b, phase_c = mk.phase_scratch(
            config, tiling.fit(config, 5376, 1), 2
        )
        self.assertLessEqual({phase_a, phase_b}, held)
        self.assertEqual(max(held), phase_a)
        self.assertLess(max(held - {phase_a}), phase_c)
        limit = tiling.vmem_limit_bytes - mk.SCOPED_VMEM_RESERVED
        self.assertEqual(limit, 67_043_328)
        for rows, changes, fits in (
            (5632, {"mlp_rows": 704, "block_q": 1408}, False),  # 67.21
            (5632, {}, True),
            (6400, {}, True),
            (6528, {"key_tile": 2048}, True),
            (6656, {}, False),  # 64.76
            (6912, {}, False),  # 66.03
            (6912, {"block_q": 3456}, True),
            (9600, {"block_kv_compute": 512}, False),  # 93.10
            (4864, {"block_kv_compute_online": 1024}, False),  # 87.19
            (2560, {}, True),
            (2560, {"stage_slots": 26}, True),
            (2560, {"stage_slots": 27}, False),  # 64.40
            (2560, {"chunk_rows": 128}, False),  # 65.25
        ):
            with self.subTest(rows=rows, **changes):
                tiling = dataclasses.replace(_whole_tiling(rows), **changes)
                vmem = mk.scoped_vmem(config, tiling.fit(config, rows, 8), 2)
                self.assertEqual(vmem <= limit, fits)
        # The MiB libtpu reported for a 640-row phase tile with 32 staging
        # slots and a 768-row phase C tile, by row chunk and epilogue pass.
        wide = {"block_q": 1280, "qkv_rows": 640, "stage_slots": 32}
        tall = {"block_q": 1536, "qkv_rows": 256, "mlp_rows": 768}
        for rows, changes, used in (
            (5120, wide | {"chunk_rows": 32}, 67.76),
            (5120, wide | {"chunk_rows": 80}, 69.09),
            (5120, wide | {"chunk_rows": 80, "epilogue_rows": 640}, 70.46),
            (5120, wide | {"chunk_rows": 160}, 71.55),
            (5120, wide | {"chunk_rows": 320}, 76.43),
            (6144, tall | {"chunk_rows": 64}, 71.05),
            (6144, tall | {"chunk_rows": 128}, 72.94),
        ):
            with self.subTest(rows=rows, **changes):
                tiling = dataclasses.replace(_whole_tiling(rows), **changes)
                vmem = mk.scoped_vmem(config, tiling.fit(config, rows, 8), 2)
                self.assertAlmostEqual(vmem / 2**20, used, delta=0.3)

    @unittest.skipUnless(_HAS_TORCH, "needs torch (op imports pack)")
    def test_overrides_over_vmem_are_dropped(self):
        # libtpu compiled the kept calls and refused the others (used MiB of
        # its 63.94 in the comments), which take the shape's own tiling.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

        for devices, rows, text, kept in (
            (8, 2560, "epilogue_rows=48", True),
            (8, 2560, "stage_slots=26", True),
            (8, 2560, "stage_slots=27", False),  # 64.40
            (8, 2560, "chunk_rows=64+stage_slots=27", False),  # 63.96
            (8, 2560, "chunk_rows=128", False),  # 65.25
            (8, 3840, "epilogue_rows=160+chunk_rows=128", False),  # 65.25
            (4, 9600, "chunk_rows=128", False),
            *((*_CELLS[key][:2], _CELLS[key][3], True) for key in _CELLS),
        ):
            with self.subTest(devices=devices, rows=rows, text=text):
                bounds = op.parse_tiling(text)
                own = op.structured_tiling(devices, rows)
                got = op.structured_tiling(devices, rows, overrides=bounds)
                want = dataclasses.replace(own, **dict(bounds)) if kept else own
                self.assertEqual(got, want)

    @unittest.skipUnless(_HAS_TORCH, "needs torch (op imports pack)")
    def test_query_tiles_across_devices(self):
        # split_q_tiles at 9,600 rows a device (the 2-chip cells): 3,840-row
        # query tiles whose 1,920-row halves sit on two devices; without it the
        # largest 128-row divisor under the bound (3,200). A device's rows off
        # 128-row multiples are refused, split or not.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

        config = ref.Config()
        split = op.call_plan(
            4, 9600, 1, overrides=op.parse_tiling("block_q=3840+split_q_tiles=1")
        ).tiling
        fitted = split.fit(config, 9600, 4)
        self.assertEqual(
            (fitted.block_q, fitted.block_kv, fitted.qkv_rows, fitted.chunk_rows),
            (3840, 2560, 640, 80),
        )
        self.assertEqual(
            dataclasses.replace(split, split_q_tiles=False)
            .fit(config, 9600, 4)
            .block_q,
            3200,
        )
        for tiling in (op.STACK_TILING, split):
            with self.assertRaisesRegex(ValueError, "multiple of 128 rows"):
                tiling.fit(config, 4800, 8)

    @unittest.skipUnless(_HAS_TORCH, "needs torch (op imports pack)")
    def test_query_tiles_of_whole_devices_need_the_option(self):
        # Spanning tiles change rounding, so only span_q_tiles turns them on:
        # without it a generic walk of any op (structure None: no
        # static-structure option, as a video server may run; 0: outside its
        # shapes) keeps the default tiling. With it: 2, 4 or 8 devices' rows
        # under STACK_TILING's 4,096 (2K 640 rows a device: 2,560; long
        # prompt 896: 3,584; 4K 2,304 stays one device's). A structured call
        # never spans: a 2,048-row shape under a 4,864-row bound would
        # otherwise take 4,096-row tiles.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

        config = ref.Config()
        for rows, spanning in ((640, 2560), (768, 3072), (896, 3584), (2304, 2304)):
            for structure in (None, 0):
                with self.subTest(rows=rows, structure=structure):
                    default = op.call_plan(8, rows, structure, config=config)
                    self.assertEqual(default.tiling, op.STACK_TILING)
                    self.assertEqual(default.tiling.fit(config, rows, 8).block_q, rows)
                    span = op.call_plan(
                        8, rows, structure, config=config, span_q_tiles=True
                    )
                    self.assertEqual(span.tiling.fit(config, rows, 8).block_q, spanning)
                    self.assertEqual(span.options, default.options)
                    self.assertTrue(default.options["mask_scores"])
                    self.assertTrue(default.options["cast_first"])
        structured = op.call_plan(
            8,
            2048,
            15000,
            overrides=op.parse_tiling("block_q=4864"),
            config=config,
            span_q_tiles=True,
        )
        self.assertEqual(structured.tiling.fit(config, 2048, 8).block_q, 2048)

    @unittest.skipUnless(_HAS_TORCH, "needs torch (op imports pack)")
    def test_registration_checks_every_structured_shape(self):
        # op.build_stack_op checks each structured shape's call before the
        # hook packs any weight: every served cell's levers and tiling bounds
        # pass at its device count, and so does every lever the hook reads
        # (but wide_kv_online, exclusive with wide_kv) with a 4,864-row query
        # tile at 4 chips and 160-row epilogue passes at 2 and 1.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

        config = ref.Config()
        for cell, (devices, _, levers, bounds) in _CELLS.items():
            with self.subTest(cell=cell):
                op.check_structured(
                    config, devices, levers=levers, overrides=op.parse_tiling(bounds)
                )
        every = op.LEVERS - {"wide_kv_online"}
        for devices, bounds in (
            (8, "block_q=4864"),
            (4, "block_q=3840+split_q_tiles=1+epilogue_rows=160"),
            (2, "key_tile=0+block_q=3840+epilogue_rows=160"),
        ):
            with self.subTest(devices=devices, levers="every"):
                op.check_structured(
                    config, devices, levers=every, overrides=op.parse_tiling(bounds)
                )
        # 64-row phase A tiles at 2 x 19,200 rows: 300 row tiles, past the step
        # tables' 8-bit fields; 300 staging slots likewise. Refused at
        # registration, before the export.
        tiny = op.parse_tiling("qkv_rows=64")
        with self.assertRaisesRegex(ValueError, "19200 rows a device: step_tables"):
            op.check_structured(config, 2, levers={"step_tables"}, overrides=tiny)
        op.check_structured(config, 2, overrides=tiny)
        with self.assertRaisesRegex(ValueError, "step_tables packs"):
            op.build_stack_op(
                config,
                2,
                structured=True,
                levers={"step_tables"},
                tiling_overrides=tiny,
            )
        with self.assertRaisesRegex(ValueError, "300 staging slots"):
            op.check_structured(
                config,
                4,
                levers={"step_tables"},
                overrides=op.parse_tiling("stage_slots=300+qkv_rows=64"),
            )
        # A key tile off 16-row multiples.
        with self.assertRaisesRegex(ValueError, "key tile 24"):
            op.check_structured(config, 4, overrides=op.parse_tiling("key_tile=24"))


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestStackInterpret(CustomTestCase):
    """One device: the hook's call computes the reference's layers."""

    def assert_close(self, errors, slack=1.0):
        l2, worst = errors
        self.assertLess(l2, slack * _L2)
        self.assertLess(worst, slack * _MAX)

    def test_traced_live_length_matches_the_reference(self):
        # Layer 0's norms prove its bound (fixed max), layer 1's do not
        # (online). 219 real rows of 256: the second query tile straddles the
        # padding; 100: the second is all padding; 256: none.
        weights = _weights(_CONFIG, (0.3, 1.5))
        self.assertEqual(
            bounds.fixed_max_layers(
                weights["q_norm"], weights["k_norm"]
            ).layers.tolist(),
            [True, False],
        )
        for used, races in ((219, True), (100, False), (256, False)):
            with self.subTest(used=used):
                got, want, raced = _run(used=used, races=races, norm_scale=(0.3, 1.5))
                self.assertFalse(raced)
                self.assertTrue(np.isfinite(np.asarray(got, np.float32)).all())
                self.assert_close(_errors(got, want))

    def test_real_rows_ignore_the_padding(self):
        # A real row's softmax sees only real keys: masked keys enter through
        # exact-zero probabilities, so the real rows' bits cannot depend on
        # the padding rows' values, whatever the rounding. Layer 0 runs at a
        # fixed max (norm-proven), layer 1 online. The generic walk at 219
        # live rows (the second query tile straddles the padding) and 100
        # (the second is all padding); the dense walk of a static structure
        # with a narrowed tail, split items and a head tried at a fixed max in
        # the online layer (kernel levers' case). A key past the live length
        # that leaks into a real row changes its bits.
        cases = (
            ("generic 219", dict(used=219, norm_scale=(0.3, 1.5))),
            ("generic 100", dict(used=100, norm_scale=(0.3, 1.5))),
            ("dense", dict(split_items=True, **_lever_case(16))),
        )
        for name, kwargs in cases:
            with self.subTest(name):
                got, want, _ = _run(**kwargs)
                other, _, _ = _run(pad_seed=7, **kwargs)
                used = want.shape[0]
                self.assert_close(_errors(got, want))
                self.assertFalse(_same_bits(got[used:], other[used:]))
                self.assertTrue(_same_bits(got[:used], other[:used]))

    def test_one_row_tile_a_device(self):
        # 128 rows a device in one phase A and one phase C row tile: no copy of
        # a next row tile is built (its rows would be past the device's). The
        # generic walk, and a static structure with the phase A and C levers.
        tiling = dataclasses.replace(_TILING, qkv_rows=128, mlp_rows=128)
        levers = dict(
            static_structure=100,
            narrow_tail=True,
            modulate_pieces=2,
            step_tables=True,
            uniform_adaln=True,
            slab_modulate=True,
            zero_ahead=True,
        )
        for name, kwargs in (("generic", {}), ("levers", levers)):
            with self.subTest(name):
                got, want, raced = _run(
                    rows=128,
                    used=100,
                    races=True,
                    norm_scale=(0.3, 1.5),
                    tiling=tiling,
                    **kwargs,
                )
                self.assertFalse(raced)
                self.assert_close(_errors(got, want))

    @unittest.skipUnless(_HAS_TORCH, "needs torch (op imports pack)")
    def test_own_tiling_runs_the_reference(self):
        # A one-device shape of STRUCTURED_TILINGS: one 512-row query tile,
        # 128-key tiles over 64 / 32-key sub-blocks, with the structured
        # levers; live lengths with and without a tail.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

        config = dataclasses.replace(_CONFIG, layers=2)
        own = dataclasses.replace(
            _TILING,
            block_q=512,
            block_kv=128,
            block_kv_compute=64,
            block_kv_compute_online=32,
        )
        levers = frozenset({"lean_cut", "split_items", "zero_ahead", "mask_scores"})
        shape = (1, 512)
        overrides = op.parse_tiling("block_q=512")
        with (
            patch.object(
                op,
                "STRUCTURED_TILINGS",
                {shape: own},
            ),
        ):
            for used in (512, 450):
                with self.subTest(used=used):
                    structure = op.static_structure(
                        used, 1, 512, config, levers, overrides, _TILING
                    )
                    plan = op.call_plan(
                        1, 512, structure, levers, overrides, config, _TILING
                    )
                    self.assertEqual(plan.tiling, own)
                    options = {
                        key: value
                        for key, value in plan.options.items()
                        if key not in _LOSSLESS
                    }
                    got, want, _ = _run(
                        rows=512,
                        used=used,
                        norm_scale=(0.3, 1.5),
                        tiling=plan.tiling,
                        **options,
                    )
                    self.assert_close(_errors(got, want))


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestStackInterpretMultiDevice(CustomTestCase):
    """The Ulysses exchange by remote DMA, race detector on, in a fresh
    process with 2, 4 or 8 CPU devices."""

    def assert_runs(self, stdout, cases, slack=1.0):
        self.assertNotIn("RACE DETECTED", stdout)
        self.assertNotIn("non-zero count", stdout)
        results = json.loads(stdout.splitlines()[-1])
        self.assertEqual(len(results), cases)
        for l2, worst, same in results:
            self.assertLess(l2, slack * _L2)
            self.assertLess(worst, slack * _MAX)
            self.assertTrue(same, "real rows changed bits")

    def test_two_devices(self):
        # Two heads a device, 256 rows each, 400 real: the padding starts on
        # device 1, whose last query tile is all padding. Other padding
        # values leave every real row's bits.
        code = """
            kw = dict(used=400, norm_scale=(0.3, 1.5))
            got, want, raced = t._run(2, races=True, **kw)
            other, _, _ = t._run(2, pad_seed=7, **kw)
            print(json.dumps([[*t._errors(got, want),
                               t._same_bits(got[:400], other[:400]) and not raced]]))
        """
        self.assert_runs(_in_fresh_process(2, code, timeout=1800), 1)

    def test_two_devices_one_row_tile_each(self):
        # 128 rows a device, each one phase A and one phase C row tile.
        code = """
            import dataclasses
            tiling = dataclasses.replace(t._TILING, qkv_rows=128, mlp_rows=128)
            kw = dict(rows=128, used=200, norm_scale=(0.3, 1.5), tiling=tiling)
            got, want, raced = t._run(2, races=True, **kw)
            other, _, _ = t._run(2, pad_seed=7, **kw)
            print(json.dumps([[*t._errors(got, want),
                               t._same_bits(got[:200], other[:200]) and not raced]]))
        """
        self.assert_runs(_in_fresh_process(2, code, timeout=1800), 1)

    def test_four_devices_new_levers_change_no_bit(self):
        # step_tables (phase A's step scalars, the head groups rotated per
        # device and each head's owner from SMEM tables) and cast_first
        # together, on four devices with three heads a device (the
        # bulk exchange's sends and kept rows) and two layers (fixed max, then
        # online): every row bit for bit against the plain call; the race
        # detector on.
        code = """
            kw = dict(rows=128, heads=12, used=350, norm_scale=(0.3, 1.5))
            base, want, _ = t._run(4, **kw)
            got, _, raced = t._run(4, races=True, step_tables=True,
                                   cast_first=True, **kw)
            print(json.dumps([[*t._errors(got, want),
                               t._same_bits(got, base) and not raced]]))
        """
        self.assert_runs(_in_fresh_process(4, code, timeout=3600), 1, slack=2)

    def test_four_devices_bulk_exchange(self):
        # Three heads a device (bulk_exchange streams the second and third
        # during phase B), 128 rows each, 350 real (the padding starts on
        # device 2; device 3 holds padding only), three layers: fixed max,
        # online, then fixed max again on layer 0's buffers.
        code = """
            kw = dict(rows=128, heads=12, used=350, layers=3, norm_scale=(0.3, 1.5, 0.3))
            got, want, raced = t._run(4, races=True, **kw)
            other, _, _ = t._run(4, pad_seed=7, **kw)
            print(json.dumps([[*t._errors(got, want),
                               t._same_bits(got[:350], other[:350]) and not raced]]))
        """
        # Twelve heads (a 1536-wide attention output into 256 hidden): 2.9e-3
        # L2 and 8.5e-3 max at one device, the bound's slack doubled for the
        # 4-head cases' margin.
        self.assert_runs(_in_fresh_process(4, code, timeout=3600), 1, slack=2)

    def test_four_devices_query_tiles_across_devices(self):
        # 384 rows a device and 768-row query tiles (split_q_tiles, as the
        # 2-chip served tiling's 3,840-row tiles at 9,600 rows a device): each
        # query tile's halves sit on two devices, the walk rotated past each
        # device's rows; 1,400 live rows of 1,536, the dense walk with its
        # static structure against the static live length, bit for bit, and
        # the reference's rows. Two heads a device (bulk exchange).
        code = """
            tiling = t.dataclasses.replace(t._TILING, split_q_tiles=True, block_q=768,
                                           block_kv_compute_online=16)
            config = t.dataclasses.replace(t._CONFIG, heads=8)
            fitted = tiling.fit(config, 384, 4)
            assert (fitted.block_q, fitted.block_kv) == (768, 64), fitted
            kw = dict(rows=384, heads=8, used=1400, norm_scale=(0.3, 1.5),
                      tiling=tiling, narrow_tail=True)
            first = 1400
            while (t.mk.loop_structure(first - 1, 384, 4, config, tiling)
                   == t.mk.loop_structure(1400, 384, 4, config, tiling)):
                first -= 1
            got, want, raced = t._run(4, races=True, static_structure=first,
                                      split_items=True, **kw)
            static, _, _ = t._run(4, traced=False, split_items=True, **kw)
            print(json.dumps([[*t._errors(got, want),
                               t._same_bits(got, static) and not raced]]))
        """
        self.assert_runs(_in_fresh_process(4, code, timeout=3600), 1, slack=2)

    def test_four_devices_query_tiles_of_whole_devices(self):
        # 128 rows a device and span_q_tiles: 256-row query tiles over two
        # devices and one 512-row tile over all four, each output tile in one
        # piece a device; a traced live length with the padding on device 3
        # (400) and in the middle of the last tile (500). Two heads a device
        # (bulk exchange), the generic walk's mask_scores and cast_first, the
        # race detector on.
        code = """
            config = t.dataclasses.replace(t._CONFIG, heads=8)
            out = []
            for block_q in (256, 512):
                tiling = t.dataclasses.replace(t._TILING, qkv_rows=128, mlp_rows=128,
                                               block_q=block_q, span_q_tiles=True)
                assert tiling.fit(config, 128, 4).block_q == block_q
                for used in (400, 500):
                    kw = dict(rows=128, heads=8, used=used, norm_scale=(0.3, 1.5),
                              tiling=tiling, mask_scores=True, cast_first=True)
                    got, want, raced = t._run(4, races=True, **kw)
                    out.append([*t._errors(got, want), not raced])
            print(json.dumps(out))
        """
        self.assert_runs(_in_fresh_process(4, code, timeout=3600), 4)

    def test_two_devices_wide_phase_c(self):
        # Wide phase C (grp=1: two 256-row tiles a device) on two devices,
        # two layers, the race detector on: pass 2 spills into both attn_ref
        # parities, which no peer writes before this device's next phase A
        # sends; hidden 1536 gives six 256-column down-projection tiles (three
        # pairs), so the waits on pair_idx - 2's acc0 store and x ring slot
        # run. Six heads a device.
        code = """
            config = t.ref.Config(hidden=1536, heads=12, head_dim=128, ffn=1024, layers=2)
            pack = {"qkv_heads": 2, "out_cols": 768, "ffn_cols": 128, "down_cols": 256}
            tiling = t.dataclasses.replace(
                t._TILING, qkv_rows=256, mlp_rows=256, block_q=256, block_kv=128,
                block_kv_compute=64, block_kv_compute_online=64)
            got, want, raced = t._run(2, rows=512, used=900, races=True, config=config,
                                      pack=pack, tiling=tiling, norm_scale=(0.3, 1.0))
            print(json.dumps([[*t._errors(got, want), not raced]]))
        """
        # 5.2e-3 L2 and 7.0e-3 max, as the 1x phase C path (mlp_rows=128) on
        # the same inputs; slack as for twelve heads.
        self.assert_runs(_in_fresh_process(2, code, timeout=3600), 1, slack=2)

    def test_eight_devices(self):
        # Eight devices, two heads each (the bulk exchange's 8 x 8 head
        # orders and phase A's per-device offsets), 128 rows a device, 900
        # real: the padding starts on device 7. Other padding values leave
        # every real row's bits.
        code = """
            kw = dict(rows=128, heads=16, used=900, norm_scale=(0.3, 1.5))
            got, want, raced = t._run(8, races=True, **kw)
            other, _, _ = t._run(8, pad_seed=7, **kw)
            print(json.dumps([[*t._errors(got, want),
                               t._same_bits(got[:900], other[:900]) and not raced]]))
        """
        # Sixteen heads (a 2048-wide attention output into 256 hidden): 3.0e-3
        # L2 and 7.3e-3 max at one device; slack as for twelve.
        self.assert_runs(_in_fresh_process(8, code, timeout=3600), 1, slack=2)

    def test_four_devices_static_structure(self):
        # A traced live length of 857 rows shaped by static_structure=850
        # (both: last query tile 3 with 89 and 82 real rows, last key tile 13
        # cut inside its first fixed-max and second online sub-block; no
        # query tile of padding) is the static 857's program on every device:
        # the same rows, padding included. Two heads a device (bulk exchange).
        code = """
            kw = dict(rows=256, heads=8, used=857, norm_scale=(0.3, 1.5),
                      tiling=t._STRUCTURE_TILING, narrow_tail=True)
            config = t.dataclasses.replace(t._CONFIG, heads=8)
            same = [t.mk.loop_structure(u, 256, 4, config, t._STRUCTURE_TILING)
                    for u in (850, 857)]
            got, want, raced = t._run(4, races=True, static_structure=850, **kw)
            static, _, _ = t._run(4, traced=False, **kw)
            print(json.dumps([[*t._errors(got, want),
                               same[0] == same[1] and t._same_bits(got, static) and not raced]]))
        """
        self.assert_runs(_in_fresh_process(4, code, timeout=3600), 1)


# ----------------------------------------------------- static loop structure


def _kernel_arguments(
    used, *, traced=True, structure=None, rows=512, tiling=None, **options
):
    """The static arguments ``stack`` hands its kernel on one device for a
    live length ``used``, traced (shaped by ``structure``) or a Python int,
    with ``options`` (more ``stack`` arguments) and ``tiling`` (default
    ``_STRUCTURE_TILING``). ``pallas_call`` is stubbed: nothing is lowered or
    run."""
    config = dataclasses.replace(_CONFIG, layers=2)
    weights = _weights(config, (0.3, 1.5))
    fixture = _request(config, rows)
    captured = {}

    def pallas_call(kernel, *, out_shape, **unused):
        captured.update(kernel.keywords)
        return lambda *operands: tuple(
            jnp.zeros(shape.shape, shape.dtype) for shape in out_shape
        )

    def local(live):
        extra = {} if structure is None else {"static_structure": structure}
        return mk.stack(
            fixture["x"],
            weights,
            fixture["tables"],
            fixture["onehot"],
            fixture["cos"],
            fixture["sin"],
            live[0] if traced else used,
            config=config,
            tiling=tiling or _STRUCTURE_TILING,
            narrow_tail=True,
            **_LOSSLESS,
            **extra,
            **options,
        )

    with patch.object(mk.pl, "pallas_call", pallas_call):
        jax.eval_shape(local, jax.ShapeDtypeStruct((1,), jnp.int32))
    return captured


def _loop_shapes(arguments):
    """What a kernel's loops take from its static ``used``: the narrowed tail
    and cut key tile, and under the dense walk (``static_used``) its last key
    tile, whether ``used`` cuts it and the tail's query tile (``static_item``).
    The masks read the live length from the scalar operand."""
    shapes = {name: arguments[name] for name in ("tail_rows", "cut_subs", "cut_full")}
    walked = arguments["static_used"]
    tiling = arguments["tiling"]
    if walked:
        shapes.update(
            last=(walked + tiling.block_kv - 1) // tiling.block_kv - 1,
            cut=walked % tiling.block_kv != 0,
            tail=(walked - 1) // tiling.block_q,
        )
    others = {name: value for name, value in arguments.items() if name not in shapes}
    others.pop("static_used")
    return shapes, others


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestStaticStructure(CustomTestCase):
    """``stack(static_structure=S)`` with a traced live length: the loops of
    a static ``used`` that shares S's ``loop_structure``, the masks of the
    live one. One device here; four in TestStackInterpretMultiDevice."""

    def assert_close(self, errors):
        l2, worst = errors
        self.assertLess(l2, _L2)
        self.assertLess(worst, _MAX)

    def test_a_structure_shapes_the_loops_of_a_static_used(self):
        # 512 rows, 256-row query tiles, 64-row key tiles. 289-303 end in the
        # second query tile (no tile of padding: the dense walk), 97-111 in
        # the first (the second is padding: the generic walk); both narrow
        # the tail to 128 rows and cut key tile 4 / 1 inside its second
        # fixed-max and third online sub-block.
        config = dataclasses.replace(_CONFIG, layers=2)

        def structure(used):
            return mk.loop_structure(used, 512, 1, config, _STRUCTURE_TILING)

        for shape, used in ((300, 289), (300, 303), (100, 97), (100, 111)):
            with self.subTest(structure=shape, used=used):
                self.assertEqual(structure(shape), structure(used))
                self.assertEqual(
                    _loop_shapes(_kernel_arguments(used, structure=shape)),
                    _loop_shapes(_kernel_arguments(used, traced=False)),
                )
        dense, _ = _loop_shapes(_kernel_arguments(289, structure=300))
        self.assertEqual(dense["tail_rows"], 128)
        self.assertEqual((dense["last"], dense["cut"], dense["tail"]), (4, True, 1))
        generic, _ = _loop_shapes(_kernel_arguments(97, structure=100))
        self.assertNotIn("last", generic)
        # Off the structure: 288's keys end with key tile 4's first fixed-max
        # sub-block, 305's reach its fourth online one, 321's key tile 5.
        for other in (288, 305, 321):
            self.assertNotEqual(structure(other), structure(300))
        # Without a structure a traced live length takes the generic walk as
        # before: no dense walk, narrowed tail or cut tile.
        plain, _ = _loop_shapes(_kernel_arguments(300))
        self.assertEqual(
            plain, {"tail_rows": 0, "cut_subs": (0, 0), "cut_full": (0, 0)}
        )
        # A static live length ignores a structure.
        self.assertEqual(
            _kernel_arguments(300, traced=False, structure=100),
            _kernel_arguments(300, traced=False),
        )

    def test_refuses_a_structure_off_the_rows(self):
        for shape in (0, 513):
            with self.subTest(structure=shape):
                with self.assertRaisesRegex(ValueError, "static_structure takes"):
                    _kernel_arguments(300, structure=shape)

    def test_traced_live_length_with_a_structure_is_the_static_program(self):
        # Interpret mode, every row (the padding too) bit for bit against the
        # static live length; the race detector on the first case.
        for shape, used, races in (
            (300, 289, True),
            (300, 303, False),
            (100, 111, False),
        ):
            with self.subTest(structure=shape, used=used):
                kwargs = dict(
                    used=used,
                    rows=512,
                    norm_scale=(0.3, 1.5),
                    tiling=_STRUCTURE_TILING,
                    narrow_tail=True,
                )
                got, want, raced = _run(races=races, static_structure=shape, **kwargs)
                static, _, _ = _run(traced=False, **kwargs)
                self.assertFalse(raced)
                self.assert_close(_errors(got, want))
                self.assertTrue(_same_bits(got, static))

    def test_one_program_serves_a_step_of_live_lengths(self):
        # structure_rows: the loops of the step's last live length, every row
        # (the padding too) bit for bit the live length's own static program.
        # 512 rows, 256-row query and key tiles of 64-key fixed-max and 32-key
        # online sub-blocks; steps of 256 (the whole last tile: no narrowed
        # tail) and 128 rows, with the structured levers.
        levers = dict(
            cut_kv_compute=16,
            split_items=True,
            uniform_adaln=True,
            zero_ahead=True,
            mask_scores=True,
            sum_bounds=True,
            cast_first=True,
        )
        tiling = dataclasses.replace(_STRUCTURE_TILING, block_q=256, block_kv=256)
        fixed = jnp.asarray(np.eye(2, _CONFIG.heads, 1, dtype=bool))
        for first, count, used, races in (
            (257, 256, 258, True),
            (257, 256, 450, False),
            (257, 256, 512, False),
            (257, 128, 290, True),
            (257, 128, 384, False),
            (385, 128, 385, False),
        ):
            with self.subTest(first=first, count=count, used=used):
                kwargs = dict(
                    used=used,
                    rows=512,
                    norm_scale=(0.3, 1.5),
                    tiling=tiling,
                    narrow_tail=True,
                    fixed_heads=fixed,
                    **levers,
                )
                got, want, raced = _run(
                    races=races, static_structure=first, structure_rows=count, **kwargs
                )
                static, _, _ = _run(traced=False, **kwargs)
                self.assertFalse(raced)
                self.assert_close(_errors(got, want))
                self.assertTrue(_same_bits(got, static))

    def test_refuses_a_step_over_a_tile(self):
        for first, count in ((250, 10), (300, 32), (500, 14)):
            with self.subTest(first=first, count=count):
                with self.assertRaisesRegex(ValueError, "structure_rows="):
                    _kernel_arguments(300, structure=first, structure_rows=count)
        with self.assertRaisesRegex(ValueError, "dense walk"):
            _kernel_arguments(100, structure=97, structure_rows=8)


def _lever_case(
    cut: int,
    rows: int = 512,
    used: int = 280,
    heads: int = 4,
    devices: int = 1,
    tiling=None,
):
    """Kernel lever cases: the dense walk of a traced live length shaped by
    its first static structure (the hook's call), 256-row query tiles (the
    last narrowed to 128 rows), 64-row key tiles of one fixed-max sub-block
    each (or ``tiling``); layer 0 proven, layer 1 online with local head 1 of
    each device tried at a fixed max (both item loops of a layer run)."""
    tiling = tiling or dataclasses.replace(
        _TILING, block_q=256, block_kv_compute=64, block_kv_compute_online=16
    )
    config = dataclasses.replace(_CONFIG, layers=2, heads=heads)
    extra = {"cut_kv_compute": cut} if cut else {}

    def structure(value):
        return mk.loop_structure(value, rows, devices, config, tiling, **extra)

    first = used
    while structure(first - 1) == structure(used):
        first -= 1
    fixed = np.zeros((2, heads), bool)
    fixed[1, 1 :: heads // devices] = True
    return dict(
        used=used,
        rows=rows,
        heads=heads,
        norm_scale=(0.3, 1.5),
        tiling=tiling,
        narrow_tail=True,
        static_structure=first,
        fixed_heads=jnp.asarray(fixed),
        **extra,
    )


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestKernelLevers(CustomTestCase):
    """stack's cut_kv_compute and split_items: the same bits as without."""

    def test_cut_keys_halve_while_the_real_keys_fit(self):
        # 2,048-key sub-blocks: the 1344x768x124 structure's 769-896 real keys
        # run 1,024; past 1,024 the sub-block stays whole, under the floor
        # it stops halving.
        self.assertEqual(mk._cut_keys(769, 2048, 256), 1024)
        self.assertEqual(mk._cut_keys(1024, 2048, 256), 1024)
        self.assertEqual(mk._cut_keys(1025, 2048, 256), 0)
        self.assertEqual(mk._cut_keys(200, 2048, 256), 256)
        self.assertEqual(mk._cut_keys(200, 2048, 0), 0)
        # 1,280-key sub-blocks (9,600 rows a device): the second holds the
        # cut, 513-640 real keys of it run 640 keys.
        self.assertEqual(mk._cut_keys(1793, 1280, 256), 640)
        self.assertEqual(mk._cut_keys(1920, 1280, 256), 640)
        self.assertEqual(mk._cut_keys(1921, 1280, 256), 0)
        # One 1,536-key sub-block (4,992 rows a device), 886 real keys; a
        # half off whole 16-row tiles.
        self.assertEqual(mk._cut_keys(886, 1536, 256), 0)
        self.assertEqual(mk._cut_keys(10, 48, 16), 0)
        # The halving can split a plain structure: with whole-tile online
        # sub-blocks 270 and 280 live rows (14 and 24 real keys in the cut
        # tile) share the plain structure, not the lean one.
        config = dataclasses.replace(_CONFIG, layers=2)
        tiling = dataclasses.replace(
            _lever_case(16)["tiling"], block_kv_compute_online=64
        )

        def structure(used, cut=0):
            extra = {"cut_kv_compute": cut} if cut else {}
            return mk.loop_structure(used, 512, 1, config, tiling, **extra)

        self.assertEqual(structure(270), structure(280))
        self.assertEqual((structure(270, 16)[-1], structure(280, 16)[-1]), (16, 32))

    def test_lean_cut_and_split_items_change_no_bit(self):
        # One device, 280 live rows of 512: 24 real keys in cut key tile 4,
        # so lean_cut runs 32 of its 64 keys. Every row, the padding too, bit
        # for bit; the race detector on the levers.
        base, want, _ = _run(**_lever_case(0))
        lean, _, raced = _run(races=True, **_lever_case(16))
        split, _, split_raced = _run(races=True, split_items=True, **_lever_case(16))
        l2, worst = _errors(base, want)
        self.assertLess(l2, _L2)
        self.assertLess(worst, _MAX)
        self.assertFalse(raced or split_raced)
        self.assertTrue(_same_bits(lean, base))
        self.assertTrue(_same_bits(split, base))

    def test_modulate_pieces_change_no_bit(self):
        # Four head groups and 64-row phase A tiles of four 16-row chunks:
        # the next row tile's modulate in one piece, two (the default) or
        # four (a chunk a step). At 512 rows row tiles 1 and 3 share one
        # AdaLN row, so the steps of tiles 0 and 2 modulate them; layer 0 is
        # proven, layer 1 takes the peaks. Every row bit for bit; the race
        # detector on.
        case = dict(rows=512, heads=8, norm_scale=(0.3, 1.5))
        base, want, _ = _run(**case)
        l2, worst = _errors(base, want)
        self.assertLess(l2, _L2)
        self.assertLess(worst, _MAX)
        for pieces in (1, 4):
            with self.subTest(pieces=pieces):
                got, _, raced = _run(races=True, modulate_pieces=pieces, **case)
                self.assertFalse(raced)
                self.assertTrue(_same_bits(got, base))
        # Three pieces do not divide four chunks; four exceed two head groups.
        for heads, pieces in ((8, 3), (4, 4)):
            with self.subTest(heads=heads, pieces=pieces):
                with self.assertRaisesRegex(ValueError, "modulate_pieces"):
                    _run(rows=512, heads=heads, modulate_pieces=pieces)

    def test_epilogue_chunk_changes_no_bit(self):
        # Phase A's pipelined epilogue over 128-row tiles in chunks of 64, 96
        # (and a shorter last one of 32) and 128 rows instead of the tiling's
        # 32; layer 0 proven, layer 1 takes the peaks. Every row bit for bit;
        # the race detector on. (Chunks under 32 rows change XLA:CPU's own row-sum
        # order in the interpreter, hence none here.)
        case = dict(
            rows=512,
            heads=8,
            norm_scale=(0.3, 1.5),
            tiling=dataclasses.replace(_TILING, qkv_rows=128),
        )
        base, want, _ = _run(**case)
        l2, worst = _errors(base, want)
        self.assertLess(l2, _L2)
        self.assertLess(worst, _MAX)
        for chunks in (
            dict(epilogue_chunk=64),
            dict(epilogue_chunk=96),
            dict(epilogue_chunk=128),
        ):
            with self.subTest(**chunks):
                got, _, raced = _run(races=True, **chunks, **case)
                self.assertFalse(raced)
                self.assertTrue(_same_bits(got, base))
        with self.assertRaisesRegex(ValueError, "epilogue_chunk take multiples"):
            _run(epilogue_chunk=40, **case)

    def test_zero_ahead_changes_no_bit(self):
        # The dense walk of 280 live rows of 512 (the last query tile
        # narrowed to its real rows: its padding sums one), with and without
        # split items: each item's state zeroed in the item before's
        # epilogue. Every row bit for bit; the race detector on.
        for split in (False, True):
            with self.subTest(split=split):
                case = _lever_case(16)
                base, want, _ = _run(split_items=split, **case)
                l2, worst = _errors(base, want)
                self.assertLess(l2, _L2)
                self.assertLess(worst, _MAX)
                got, _, raced = _run(
                    races=True, split_items=split, zero_ahead=True, **case
                )
                self.assertFalse(raced)
                self.assertTrue(_same_bits(got, base))

    def test_mask_scores_changes_no_bit(self):
        # Masked sub-blocks subtract a per-key column (the fixed max, or 0
        # online, at a visible key; +inf at a masked one) instead of
        # selecting probabilities: the dense walk's cut key tile (280 live
        # rows of 512, with lean_cut; and 1,100 of 1,280 in key groups whose
        # second tile holds the cut), and the generic walk, whose padding
        # query tiles see only the padding keys. Layer 0 proven, layer 1
        # online (each device's head 1 tried at a fixed max in the lever
        # cases). Every row bit for bit; the race detector on.
        grouped = dataclasses.replace(
            _TILING,
            block_q=256,
            block_kv=256,
            block_kv_compute=64,
            block_kv_compute_online=32,
        )
        cases = {
            "cut": dict(split_items=True, **_lever_case(16)),
            "groups": dict(
                split_items=True,
                kv_group=2,
                **_lever_case(16, rows=1280, used=1100, tiling=grouped),
            ),
            "generic": dict(rows=512, used=300, norm_scale=(0.3, 1.5)),
        }
        for name, case in cases.items():
            with self.subTest(case=name):
                base, want, _ = _run(**case)
                l2, worst = _errors(base, want)
                self.assertLess(l2, _L2)
                self.assertLess(worst, _MAX)
                got, _, raced = _run(races=True, mask_scores=True, **case)
                self.assertFalse(raced)
                self.assertTrue(_same_bits(got, base))

    def test_uniform_adaln_changes_no_bit(self):
        # Phase C's 64-row tiles at 512 rows: tiles 0, 1 and 3 read one AdaLN
        # row each (uniform: the MLP input's shift and scale from one lookup),
        # the others a row a lookup; layer 0 proven, layer 1 online. Every
        # row bit for bit; the race detector on.
        fixture = _request(dataclasses.replace(_CONFIG, layers=2), 512)
        uniform = np.asarray(mk.uniform_row_tiles(fixture["onehot"], _TILING.mlp_rows))
        self.assertTrue(uniform.any() and not uniform.all())
        case = dict(rows=512, norm_scale=(0.3, 1.5))
        base, want, _ = _run(**case)
        l2, worst = _errors(base, want)
        self.assertLess(l2, _L2)
        self.assertLess(worst, _MAX)
        got, _, raced = _run(races=True, uniform_adaln=True, **case)
        self.assertFalse(raced)
        self.assertTrue(_same_bits(got, base))

    def test_cast_first_step_tables_and_slab_modulate_change_no_bit(self):
        # cast_first: the item epilogue rounds to bf16 before its transpose;
        # step_tables: phase A's step scalars from SMEM tables. 512 rows of
        # 64-row phase A tiles, four head groups (rotated by device on two),
        # layer 0 proven and layer 1 with the peaks. Every row bit for bit;
        # the race detector on.
        case = dict(rows=512, heads=8, norm_scale=(0.3, 1.5))
        base, want, _ = _run(**case)
        l2, worst = _errors(base, want)
        self.assertLess(l2, _L2)
        self.assertLess(worst, _MAX)
        for option in ("cast_first", "step_tables"):
            with self.subTest(option=option):
                got, _, raced = _run(races=True, **{option: True}, **case)
                self.assertFalse(raced)
                self.assertTrue(_same_bits(got, base))
        # slab_modulate: phase C's uniform tiles (tiles 0, 1 and 3 of the
        # kernel tests' 512-row fixture) modulate by modulate_slabs.
        adaln, _, _ = _run(uniform_adaln=True, **case)
        got, _, raced = _run(races=True, uniform_adaln=True, slab_modulate=True, **case)
        self.assertFalse(raced)
        self.assertTrue(_same_bits(got, adaln))
        self.assertTrue(_same_bits(adaln, base))

    def test_step_tables_refuse_fields_past_eight_bits(self):
        # step_tables packs each step's row tile, head group and staging slot
        # into 8-bit fields of one word: 256 phase A tiles of 16 rows fit
        # (4,096 rows), 264 (4,224 rows) would carry into the head group
        # field, so stack refuses the call; without step_tables it runs.
        tiling = dataclasses.replace(_STRUCTURE_TILING, qkv_rows=16)
        fitted, groups = mk.check_options(_CONFIG, tiling, 4096, 1, 2, step_tables=True)
        self.assertEqual((4096 // fitted.qkv_rows, groups), (256, (1, 1)))
        with self.assertRaisesRegex(ValueError, "264 row tiles"):
            mk.check_options(_CONFIG, tiling, 4224, 1, 2, step_tables=True)
        mk.check_options(_CONFIG, tiling, 4224, 1, 2)
        with self.assertRaisesRegex(ValueError, "step_tables packs"):
            _kernel_arguments(4000, rows=4224, tiling=tiling, step_tables=True)
        self.assertEqual(
            _kernel_arguments(4000, rows=4224, tiling=tiling)["kv_group"], (1, 1)
        )

    def test_fused_pv_and_tight_cut_match_reference(self):
        # Exercises, with the race detector on, the fused fixed-max PV path
        # (block_kv >= 1024, kv_group[0] == 1) with a masked cut tile, 1-slot
        # pre-transposed query staging (qt_ov), rolled online sub-blocks and
        # cut-tile prefixes (clear >= 2), the 128-row-tightened cut-tile
        # remainder and fused cut-tile PV finalization (zero_ahead) in the
        # dense walk (case 1), and the 3-ref 2,048-key split (768/768/512) on
        # unmasked key tiles in the generic walk (case 2). Layer 0 is proven
        # fixed-max; layer 1 is online with one tried fixed-max head.
        cases = (
            # (rows, used, block_kv, sub_kv, sub_onl): cut_total=640 (576 real)
            (2048, 1600, 1024, 512, 512),
            # generic walk: 3-ref split on unmasked tiles; clear=2 online
            (4096, 3150, 2048, 1024, 512),
        )
        for rows, used, bkv, skv, skv_onl in cases:
            tiling = dataclasses.replace(
                _TILING,
                block_q=512,
                block_kv=bkv,
                block_kv_compute=skv,
                block_kv_compute_online=skv_onl,
            )
            case = _lever_case(256, rows=rows, used=used, tiling=tiling)
            for mask_scores in (False, True):
                with self.subTest(block_kv=bkv, mask_scores=mask_scores):
                    got, want, raced = _run(
                        races=True,
                        split_items=True,
                        zero_ahead=True,
                        mask_scores=mask_scores,
                        **case,
                    )
                    l2, worst = _errors(got, want)
                    self.assertFalse(raced)
                    self.assertLess(l2, _L2)
                    self.assertLess(worst, _MAX)

    def test_wide_phase_c_match_reference(self):
        # Exercises the two-pass wide phase C path (pass1_proj_wide with
        # hoisted b_stage, wo_0 prefetch, and cross-column deferred residual;
        # unified up_4x act_keep ring at q_tiles_ffn=2; down_4x bitcast acc0
        # with w2_0 prefetch, F32-accumulator deferred Pass B residual folded
        # into mm_a and the tail matmul, and paired mm_tail_half; and duplicate
        # uniform AdaLN row-fill skipping across row tiles) on both grp=1
        # (rows=512, p_tiles_n=1) and grp=4 (rows=2048, p_tiles_n=2, cross-tile
        # residual drain), including uniform, mixed, and high-bank (row >= 8)
        # AdaLN tiles under the race detector.
        pack = {"qkv_heads": 2, "out_cols": 256, "ffn_cols": 128, "down_cols": 256}
        for rows, used, layers, bq, bkv in (
            (512, 475, 2, 256, 128),
            (2048, 1990, 1, 512, 512),
        ):
            config = ref.Config(
                hidden=768, heads=8, head_dim=128, ffn=1024, layers=layers
            )
            tiling = dataclasses.replace(
                _TILING,
                qkv_rows=256,
                mlp_rows=256,
                block_q=bq,
                block_kv=bkv,
                block_kv_compute=bkv // 2,
                block_kv_compute_online=bkv // 2,
            )
            weights = dict(ref.pack_weights(_blocks(config, seed=7), config, **pack))
            scales = (0.05, 1.0) if layers == 2 else (0.05,)
            factor = np.asarray(scales, np.float32)[:, None, None]
            for name in ("q_norm", "k_norm"):
                weights[name] = (weights[name].astype(np.float32) * factor).astype(
                    weights[name].dtype
                )
            rng = np.random.default_rng(11)
            steps, time_dim = 4, 64  # 12 AdaLN rows (padded to 16), covers >= 8
            adaln_in = rng.standard_normal((steps, time_dim)).astype(np.float32)
            aw = rng.standard_normal((layers, 18 * config.hidden, time_dim)) * 0.05
            ab = rng.standard_normal((layers, 18 * config.hidden)) * 0.05
            tables = ref.adaln_tables(
                jnp.asarray(adaln_in),
                jnp.asarray(aw, jnp.float32),
                jnp.asarray(ab, jnp.float32),
            )
            row_ids = rng.integers(0, 3 * steps, size=rows)
            row_ids[:256] = 1  # uniform low-bank tile
            row_ids[256:320] = 10  # mixed tile with high-bank rows
            if rows >= 1024:
                row_ids[512:768] = 9  # uniform high-bank tile
                row_ids[768:1024] = 9  # repeated uniform tile (mode == 2)
            if rows >= 2048:
                row_ids[1024:1280] = 9  # repeated across rt=0 -> rt=1 boundary
            onehot = ref.table_onehot(jnp.asarray(row_ids))
            pos = np.stack(
                (np.arange(rows) % 17, np.arange(rows) % 5, np.arange(rows) % 7),
                axis=-1,
            ).astype(np.float32)
            inv_freq = 10000.0 ** (-np.arange(0, 32, 2) / 32)
            cos, sin = ref.rope_tables(
                jnp.asarray(pos), jnp.asarray(inv_freq, jnp.float32), config
            )
            x = jnp.asarray(rng.standard_normal((rows, config.hidden)), jnp.bfloat16)
            want = np.asarray(
                ref.reference_stack(
                    x,
                    weights,
                    tables,
                    onehot,
                    cos,
                    sin,
                    used,
                    config,
                    fixed=_fixed_heads(weights, config),
                ),
                np.float32,
            )[:used]
            interpret = pltpu.InterpretParams(
                detect_races=True, dma_execution_mode="eager"
            )
            outs = {}
            for uni in (False, True):
                with self.subTest(rows=rows, uniform_adaln=uni):
                    got = np.asarray(
                        mk.stack(
                            x,
                            weights,
                            tables,
                            onehot,
                            cos,
                            sin,
                            jnp.asarray(used, jnp.int32),
                            config=config,
                            tiling=tiling,
                            interpret=interpret,
                            uniform_adaln=uni,
                            **_LOSSLESS,
                        )
                    )
                    self.assertFalse(_races_found())
                    l2, worst = _errors(got, want)
                    # 8 heads (_L2_WIDE); the K-split partials combine in f32.
                    self.assertLess(l2, _L2_WIDE)
                    self.assertLess(worst, _MAX)
                    outs[uni] = got
            self.assertTrue(_same_bits(outs[True][:used], outs[False][:used]))

    def test_wide_phase_a_db_match_reference(self):
        # Exercises the double-buffered 2x qkv_rows phase A path (use_a_db):
        # SMEM step table, split tile-0 x load, per-half mixed-tile modulation,
        # fine-grained ahead modulation on uniform tiles, and cross-tile
        # epilogue overlap for both w_tiles=2 (rows=256) and w_tiles=4
        # (rows=512) with stage_slots=6, 2 layers (fixed + online peaks), and
        # uniform low-bank, uniform high-bank (row >= 8), repeated-uniform
        # (mode == 2), and mixed tiles under the race detector.
        pack = {"qkv_heads": 2, "out_cols": 256, "ffn_cols": 128, "down_cols": 256}
        for rows, used in ((256, 237), (512, 491)):
            config = ref.Config(hidden=512, heads=8, head_dim=128, ffn=1024, layers=2)
            tiling = dataclasses.replace(
                _TILING,
                qkv_rows=64,
                mlp_rows=64,
                block_q=128,
                block_kv=64,
                block_kv_compute=32,
                block_kv_compute_online=32,
                stage_slots=6,
            )
            weights = dict(ref.pack_weights(_blocks(config, seed=13), config, **pack))
            factor = np.asarray((0.05, 1.0), np.float32)[:, None, None]
            for name in ("q_norm", "k_norm"):
                weights[name] = (weights[name].astype(np.float32) * factor).astype(
                    weights[name].dtype
                )
            rng = np.random.default_rng(19)
            steps, time_dim = 4, 64  # 12 AdaLN rows (padded to 16), covers >= 8
            adaln_in = rng.standard_normal((steps, time_dim)).astype(np.float32)
            aw = rng.standard_normal((2, 18 * config.hidden, time_dim)) * 0.05
            ab = rng.standard_normal((2, 18 * config.hidden)) * 0.05
            tables = ref.adaln_tables(
                jnp.asarray(adaln_in),
                jnp.asarray(aw, jnp.float32),
                jnp.asarray(ab, jnp.float32),
            )
            row_ids = rng.integers(0, 3 * steps, size=rows)
            row_ids[:64] = 1  # tile 0 half 0: uniform low-bank
            row_ids[64:96] = 10  # tile 0 half 1: mixed with high-bank
            row_ids[128:256] = 9  # tile 1: both halves uniform high-bank (mode 2)
            if rows >= 512:
                row_ids[256:320] = 9  # tile 2 half 0: continues row 9
                row_ids[320:384] = 2  # tile 2 half 1: different uniform row
                row_ids[384:448] = 5  # tile 3 half 0: uniform
                # tile 3 half 1 stays mixed random
            onehot = ref.table_onehot(jnp.asarray(row_ids))
            pos = np.stack(
                (np.arange(rows) % 17, np.arange(rows) % 5, np.arange(rows) % 7),
                axis=-1,
            ).astype(np.float32)
            inv_freq = 10000.0 ** (-np.arange(0, 32, 2) / 32)
            cos, sin = ref.rope_tables(
                jnp.asarray(pos), jnp.asarray(inv_freq, jnp.float32), config
            )
            x = jnp.asarray(rng.standard_normal((rows, config.hidden)), jnp.bfloat16)
            want = np.asarray(
                ref.reference_stack(
                    x,
                    weights,
                    tables,
                    onehot,
                    cos,
                    sin,
                    used,
                    config,
                    fixed=_fixed_heads(weights, config),
                ),
                np.float32,
            )[:used]
            interpret = pltpu.InterpretParams(
                detect_races=True, dma_execution_mode="eager"
            )
            with self.subTest(rows=rows):
                got = np.asarray(
                    mk.stack(
                        x,
                        weights,
                        tables,
                        onehot,
                        cos,
                        sin,
                        jnp.asarray(used, jnp.int32),
                        config=config,
                        tiling=tiling,
                        interpret=interpret,
                        uniform_adaln=True,
                        **_LOSSLESS,
                    )
                )
                self.assertFalse(_races_found())
                l2, worst = _errors(got, want)
                self.assertLess(l2, _L2_WIDE)
                self.assertLess(worst, _MAX)

    def test_key_groups_change_no_bit(self):
        # 256-key tiles of four fixed-max and eight online sub-blocks, walked
        # two at a time (kv_group), with lean_cut and split_items. 800 live
        # rows of 1,024: the last group's second key tile holds the cut;
        # 1,100 of 1,280: its first, and the last group's DMA reaches 256
        # rows past the 1,280 (into the buffer's extra rows: interpret mode
        # fills unwritten memory with NaN and raises on reads out of
        # bounds). Every row bit for bit; the race detector on.
        tiling = dataclasses.replace(
            _TILING,
            block_q=256,
            block_kv=256,
            block_kv_compute=64,
            block_kv_compute_online=32,
        )
        for rows, used, group in (
            (1024, 800, 2),
            (1280, 1100, 2),
            (1280, 1100, (1, 2)),
        ):
            with self.subTest(rows=rows, used=used, group=group):
                case = _lever_case(16, rows=rows, used=used, tiling=tiling)
                base, want, _ = _run(split_items=True, **case)
                grouped, _, raced = _run(
                    races=True, split_items=True, kv_group=group, **case
                )
                l2, worst = _errors(base, want)
                self.assertLess(l2, _L2)
                self.assertLess(worst, _MAX)
                self.assertFalse(raced)
                self.assertTrue(_same_bits(grouped, base))

    def test_two_devices_key_groups_keep_the_bulk_exchange(self):
        # Three heads a device (bulk_exchange), split_items, groups of three
        # 256-key tiles: 1,900 live rows of 2 x 1,024 end 364 keys into the
        # third group, whose DMA reaches 256 rows past the 2,048 (the
        # buffer's extra rows, also the peers' remote-write target).
        code = """
            tiling = t.dataclasses.replace(t._TILING, block_q=256, block_kv=256,
                                           block_kv_compute=64,
                                           block_kv_compute_online=32)
            case = dict(rows=1024, used=1900, heads=6, devices=2, tiling=tiling)
            base, want, _ = t._run(2, split_items=True, **t._lever_case(16, **case))
            grouped, _, raced = t._run(2, races=True, split_items=True, kv_group=3,
                                       **t._lever_case(16, **case))
            print(json.dumps([[*t._errors(base, want),
                               t._same_bits(grouped, base) and not raced]]))
        """
        TestStackInterpretMultiDevice.assert_runs(
            self, _in_fresh_process(2, code, timeout=2400), 1, slack=2
        )

    def test_a_key_tile_off_the_rows(self):
        # 2 x 19,200 against 2 x 19,456 in small: 600 live rows of a 768-row
        # request at 768 rows (96-row phase tiles, 256-row query tiles, the
        # last narrowed) and at 640 (80-row phase tiles, 128-row query
        # tiles), both with 256-key tiles: at 640 rows key_tile keeps them
        # (2.5 a device; kv_divisor would cut 128) over a q, k, v buffer of
        # 768 rows. The reference's rows either way (the other tiles round
        # differently), and two key tiles a step change no bit there.
        tiling = dataclasses.replace(
            _TILING,
            qkv_rows=96,
            mlp_rows=96,
            block_q=256,
            block_kv=256,
            block_kv_compute=64,
            block_kv_compute_online=32,
        )
        base, want, _ = _run(
            split_items=True, **_lever_case(16, rows=768, used=600, tiling=tiling)
        )
        lean = _lever_case(
            16, rows=640, used=600, tiling=dataclasses.replace(tiling, key_tile=256)
        )
        fitted = lean["tiling"].fit(_CONFIG, 640, 1)
        self.assertEqual((fitted.block_q, fitted.block_kv), (128, 256))
        one, lean_want, _ = _run(split_items=True, fixture_rows=768, **lean)
        two, _, raced = _run(
            races=True, split_items=True, kv_group=2, fixture_rows=768, **lean
        )
        for got, ref_rows in ((base, want), (one, lean_want)):
            l2, worst = _errors(got, ref_rows)
            self.assertLess(l2, _L2)
            self.assertLess(worst, _MAX)
        self.assertFalse(raced)
        self.assertTrue(_same_bits(two, one))
        # A key tile off the rows needs the dense walk: 97 live rows of 384
        # leave query tiles of padding.
        with self.assertRaisesRegex(ValueError, "takes the dense walk"):
            _run(
                used=97,
                rows=384,
                layers=1,
                traced=False,
                tiling=dataclasses.replace(_TILING, key_tile=256),
            )

    def test_key_groups_take_only_the_dense_walk(self):
        # The kernel gets the group and the group's cut under the dense walk;
        # the generic walk (a query tile of padding: 100 live rows of 512)
        # keeps one key tile a step and its q, k, v buffer.
        def arguments(used, structure, group):
            return _kernel_arguments(used, structure=structure, kv_group=group)

        dense = arguments(289, 300, 2)
        self.assertEqual(dense["kv_group"], (2, 2))
        # The structure's 300 rows end 44 keys into key group 2 (two 64-key
        # tiles): in its second fixed-max (32-key) and third online (16-key)
        # sub-block.
        self.assertEqual((dense["cut_subs"], dense["cut_full"]), ((2, 3), (1, 2)))
        self.assertEqual(arguments(289, 300, 1)["kv_group"], (1, 1))
        generic = arguments(97, 100, 2)
        self.assertEqual(generic["kv_group"], (1, 1))
        # The online softmax alone: 340 rows end 20 keys into fixed-max key
        # tile 5 (64 keys) and 84 into online key group 2 (128 keys).
        online = arguments(340, 340, (1, 2))
        self.assertEqual(online["kv_group"], (1, 2))
        self.assertEqual((online["cut_subs"], online["cut_full"]), ((1, 6), (0, 5)))
        for bad in (0, (2,), (1, 0)):
            with self.assertRaisesRegex(ValueError, "kv_group takes"):
                arguments(289, 300, bad)

    def test_two_devices_split_items_keep_the_bulk_exchange(self):
        # Three heads a device: bulk_exchange sends heads 1 and 2 during
        # phase B, from the full-width loop under split_items. 280 live rows
        # of 2 x 256: device 1's query tile is the narrowed tail, which the
        # devices' rotated walks place differently.
        code = """
            case = dict(rows=256, used=280, heads=6, devices=2)
            base, want, _ = t._run(2, **t._lever_case(0, **case))
            split, _, raced = t._run(2, races=True, split_items=True,
                                     **t._lever_case(16, **case))
            print(json.dumps([[*t._errors(base, want),
                               t._same_bits(split, base) and not raced]]))
        """
        TestStackInterpretMultiDevice.assert_runs(
            self, _in_fresh_process(2, code, timeout=1800), 1, slack=2
        )


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestHeadFlags(CustomTestCase):
    """The fixed-max head flags: two 32-bit words a layer
    (``kernel.head_words``), heads 32 and up in the second, as the kernel reads
    them."""

    def test_head_words_hold_each_head_at_its_bit(self):
        # The kernel reads head i of a layer as bit i % 32 of word i // 32:
        # random flags at 4, 32, 33, 56 (H3's) and 64 heads decode back, and
        # the bits past the heads stay clear.
        rng = np.random.default_rng(0)
        index = np.arange(64)
        for heads in (4, 32, 33, 56, 64):
            with self.subTest(heads=heads):
                flags = rng.random((3, heads)) < 0.5
                words = np.asarray(mk.head_words(jnp.asarray(flags))).view(np.uint32)
                self.assertEqual(words.shape, (3, 2))
                bits = (words[:, index // 32] >> (index % 32).astype(np.uint32)) & 1
                np.testing.assert_array_equal(bits[:, :heads].astype(bool), flags)
                self.assertFalse(bits[:, heads:].any())

    def test_heads_past_32_read_the_second_word(self):
        # 36 heads on two devices (device 1's heads 18-35; 32-35 in the second
        # flag word). Layer 1's q/k norms (x 3) leave it unproven; its heads
        # 0-31 have their k rows zeroed (every score 0: safe at a fixed max),
        # its heads 32-35 score far past the fixed-max bound. Trying heads
        # 0-31 at a fixed max leaves heads 32-35 online: the plain call's
        # error. Trying 32-35 is the control: their fixed max overflows, so a
        # head-word slip that read them from the first word would show.
        code = """
            import dataclasses
            import numpy as np
            config = dataclasses.replace(t._CONFIG, heads=36)
            blocks = t._blocks(config)
            dim = config.head_dim
            for head in range(32):
                blocks[1]["attn.qkv_proj.weight"][head * 3 * dim + dim:
                                                  head * 3 * dim + 2 * dim] = 0.0
            weights = dict(t.ref.pack_weights(blocks, config, **t._PACK))
            factor = np.asarray((0.3, 3.0), np.float32)[:, None, None]
            for name in ("q_norm", "k_norm"):
                weights[name] = (weights[name].astype(np.float32) * factor).astype(
                    weights[name].dtype)
            low, high = np.zeros((2, 36), bool), np.zeros((2, 36), bool)
            low[1, :32], high[1, 32:] = True, True
            kw = dict(rows=128, heads=36, used=230, weights=weights)
            got, want, raced = t._run(2, races=True, fixed_heads=t.jnp.asarray(low), **kw)
            plain, _, _ = t._run(2, **kw)
            bad, _, _ = t._run(2, fixed_heads=t.jnp.asarray(high), **kw)
            print(json.dumps([t._errors(got, want), t._errors(plain, want),
                              t._errors(bad, want), raced]))
        """
        stdout = _in_fresh_process(2, code, timeout=3600)
        self.assertNotIn("RACE DETECTED", stdout)
        got, plain, bad, raced = json.loads(stdout.splitlines()[-1])
        self.assertFalse(raced)
        self.assertTrue(np.isfinite(plain).all(), plain)
        self.assertLess(got[0], 1.25 * plain[0])
        self.assertLess(got[1], 1.25 * plain[1])
        self.assertGreater(bad[0], 10 * plain[0])


@unittest.skipUnless(_HAS_JAX and _HAS_TORCH, "needs JAX and torch (op imports pack)")
class TestOp(CustomTestCase):
    """op's tables, call plan and static structure: what each served cell's
    calls take."""

    @classmethod
    def setUpClass(cls):
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op, pack

        cls.op, cls.pack, cls.config = op, pack, ref.Config()

    def test_each_lever_maps_to_its_kernel_option(self):
        # At 8 x 4,864 (every lever's shape but prefetch_down's) each lever's
        # kernel option, written out: lean_cut's 256-key floor, 64-row
        # epilogue chunks, 19 modulate pieces (608-row phase A tiles of 19
        # 32-row chunks, 28 head groups), wide_kv's two key tiles a step
        # (wide_kv_online: online layers only). None at 8 x 4,992 (a
        # generic walk.
        op = self.op
        want = {
            "lean_cut": {"cut_kv_compute": 256},
            "split_items": {"split_items": True},
            "epilogue_chunks": {"epilogue_chunk": 64},
            "wide_kv": {"kv_group": 2},
            "wide_kv_online": {"kv_group": (1, 2)},
            "modulate_pieces": {"modulate_pieces": 19},
            "uniform_adaln": {"uniform_adaln": True},
            "zero_ahead": {"zero_ahead": True},
            "mask_scores": {"mask_scores": True},
            "sum_vouch": {"sum_bounds": True},
            "cast_first": {"cast_first": True},
            "step_tables": {"step_tables": True},
            "slab_modulate": {"slab_modulate": True},
        }
        self.assertEqual(set(want) | {"prefetch_down"}, op.LEVERS)
        base = dict(op.stack_kwargs(8, 100, rows=4864))
        self.assertEqual(
            base,
            {
                "fixed_heads": None,
                "return_peaks": False,
                "narrow_tail": True,
                "static_structure": 100,
            },
        )
        for lever, options in want.items():
            with self.subTest(lever=lever):
                got = op.stack_kwargs(8, 100, rows=4864, levers={lever})
                self.assertEqual(dict(got), {**base, **options})
                self.assertEqual(
                    op.stack_kwargs(8, 0, rows=4864, levers={lever}),
                    op.stack_kwargs(8, 0, rows=4864),
                )
        # 4 devices turn the down-weight prefetch off; the lever turns it back
        # on at 9,600 rows. The plain op's call is pinned: the generic walk's
        # mask_scores and cast_first.
        self.assertFalse(op.stack_kwargs(4, 100, rows=9600)["prefetch_down"])
        on = op.stack_kwargs(4, 100, rows=9600, levers={"prefetch_down"})
        self.assertTrue(on["prefetch_down"])
        self.assertEqual(
            dict(op.stack_kwargs(8)),
            {
                "fixed_heads": None,
                "return_peaks": False,
                "narrow_tail": False,
                "mask_scores": True,
                "cast_first": True,
            },
        )

    def test_epilogue_chunks_where_the_row_tile_cuts_them(self):
        # Every structured call runs phase A's epilogue in 64-row chunks: the
        # lever where the row tile cuts the tiling's own pass shorter (4,352,
        # 4,864, 5,376), else that pass.
        op, on = self.op, set()
        shapes = [(n, rows) for n in (2, 4, 8, 16) for rows in op.structured_rows(n)]
        for devices, rows in shapes:
            with self.subTest(devices=devices, rows=rows):
                config = dataclasses.replace(
                    self.config, heads=self.pack.padded_heads(56, devices)
                )
                plan = op.call_plan(
                    devices, rows, 1, frozenset({"epilogue_chunks"}), config=config
                )
                chunk = plan.options.get("epilogue_chunk")
                fitted = plan.tiling.fit(config, rows, devices)
                self.assertEqual(chunk or fitted.epilogue_rows, 64)
                if chunk:
                    self.assertLess(fitted.epilogue_rows, 64)
                    on.add((devices, rows))
        self.assertLessEqual(
            {(16, 2432), (8, 4352), (8, 4864), (8, 5376), (2, 19456)}, on
        )
        self.assertFalse(on & {(8, 2048), (8, 5760), (4, 9600), (2, 19200)})

    def test_levers_that_change_nothing_or_clash(self):
        # sum_vouch certifies only the vouched op's tried heads and
        # slab_modulate acts on uniform_adaln's tiles only: the op drops them
        # otherwise, so its name and calls match what runs. wide_kv and
        # wide_kv_online both set the key groups; an unknown lever is a typo.
        op = self.op
        self.assertEqual(
            op.effective_levers({"sum_vouch", "lean_cut"}, False), {"lean_cut"}
        )
        self.assertEqual(op.effective_levers({"sum_vouch"}, True), {"sum_vouch"})
        self.assertEqual(op.effective_levers({"slab_modulate"}, True), set())
        both = {"slab_modulate", "uniform_adaln"}
        self.assertEqual(op.effective_levers(both, True), both)
        with self.assertRaisesRegex(ValueError, "exclusive"):
            op.check_levers({"wide_kv", "wide_kv_online"})
        with self.assertRaisesRegex(ValueError, "not among"):
            op.check_levers({"lean_cutt"})
        names = []
        fake = types.ModuleType("sglang_tpu.pallas_jax_op")
        fake.cpu_export_jax_op = lambda name, fn, **unused: names.append(name)
        with patch.dict(sys.modules, {"sglang_tpu.pallas_jax_op": fake}):
            levers = {"sum_vouch", "slab_modulate", "lean_cut"}
            op.build_stack_op(
                self.config, 8, mesh=object(), structured=True, levers=levers
            )
            op.build_stack_op(
                self.config,
                8,
                mesh=object(),
                structured=True,
                vouch_margin=1.1,
                levers=levers,
            )
        self.assertEqual(
            names,
            [
                "sglang_tpu_pallas::minimax_h3_stack_sp8_L50_structured_lean_cut",
                "sglang_tpu_pallas::minimax_h3_stack_sp8_L50_vouch_structured_lean_cut"
                "_sum_vouch",
            ],
        )

    def test_each_cell_reaches_the_kernel_call(self):
        # The plumbing from op to kernel, once: for every served cell the
        # registered op (build_stack_op, the export stubbed) builds each call
        # from its call plan (op.call_plan: the cell's tiling with its bounds
        # and its options), the options below written out per cell.
        op = self.op
        adopted = dict(
            sum_bounds=True, cast_first=True, step_tables=True, slab_modulate=True
        )
        common = dict(
            cut_kv_compute=256,
            split_items=True,
            uniform_adaln=True,
            zero_ahead=True,
            mask_scores=True,
        )
        g4 = dict(common, epilogue_chunk=64, modulate_pieces=19)
        g1 = dict(common, kv_group=(1, 2), modulate_pieces=8)
        # The adopted 4- and 2-chip bounds' 480-row phase A tiles: six 80-row
        # chunks, one modulate piece each.
        g1_adopted = dict(g1, modulate_pieces=6, **adopted)
        want = {
            ("g4", "base"): dict(g4, kv_group=2),
            ("g4", "adopted"): dict(g4, **adopted),
            ("g2", "base"): dict(g1, prefetch_down=True),
            ("g2", "adopted"): dict(g1_adopted, prefetch_down=True),
            ("g1", "base"): g1,
            ("g1", "adopted"): g1_adopted,
        }
        fake = types.ModuleType("sglang_tpu.pallas_jax_op")
        fake.cpu_export_jax_op = lambda name, fn, **unused: fn
        for cell, (devices, rows, levers, bounds) in _CELLS.items():
            with self.subTest(cell=cell):
                calls = []

                def sharded(
                    mesh, config, tiling, margin, interpret=False, options=None
                ):
                    calls.append((tiling, dict(options)))
                    return lambda *tensors: None

                overrides = op.parse_tiling(bounds)
                with (
                    patch.dict(sys.modules, {"sglang_tpu.pallas_jax_op": fake}),
                    patch.object(op, "sharded_vouched_stack", sharded),
                ):
                    fn = op.build_stack_op(
                        self.config,
                        devices,
                        mesh=object(),
                        structured=True,
                        vouch_margin=1.1,
                        levers=levers,
                        tiling_overrides=overrides,
                    )
                    structure = op.static_structure(
                        37_749, devices, rows, self.config, levers, overrides
                    )
                    fn(np.zeros((rows * devices, 1)), structure)
                ((tiling, options),) = calls
                plan = op.call_plan(
                    devices, rows, structure, levers, overrides, self.config
                )
                self.assertEqual(tiling, plan.tiling)
                self.assertEqual(options, dict(plan.options))
                self.assertEqual(
                    options,
                    {
                        "fixed_heads": None,
                        "return_peaks": False,
                        "narrow_tail": True,
                        "static_structure": structure,
                        **want[cell],
                    },
                )

    def test_static_structure_is_the_first_live_length_of_its_loops(self):
        # Against a linear scan of kernel.loop_structure under each served
        # cell's call plan (its tiling and lean cut), at 1344x768x124's live
        # lengths and the 128-row step edges: a live length that starts a step
        # (37,761) takes its own step's structure, not the step before's
        # (37,760), whose loops drop its last row or key.
        op = self.op
        for cell, (devices, rows, levers, bounds) in _CELLS.items():
            overrides = op.parse_tiling(bounds)
            plan = op.call_plan(devices, rows, 1, levers, overrides, self.config)
            cut = plan.options.get("cut_kv_compute", 0)

            def loops(value, devices=devices, rows=rows, plan=plan, cut=cut):
                return mk.loop_structure(
                    value, rows, devices, self.config, plan.tiling, cut_kv_compute=cut
                )

            for used in (37_633, 37_634, 37_746, 37_749, 37_757, 37_760, 37_761):
                with self.subTest(cell=cell, used=used):
                    first = used
                    while first > 1 and loops(first - 1) == loops(used):
                        first -= 1
                    got = op.static_structure(
                        used, devices, rows, self.config, levers, overrides
                    )
                    self.assertEqual(got, first)
                    self.assertEqual(loops(got), loops(used))
        # Rows with no structured tiling: the generic walk.
        self.assertEqual(op.static_structure(37_000, 8, 4736, self.config), 0)

    def test_a_key_tile_off_the_rows_needs_the_dense_walk(self):
        # kernel.stack runs a key tile that does not divide the rows only in
        # the dense walk (no query tile of padding). At 2 x 19,200 rows
        # without tiling bounds, STRUCTURED_TILINGS' 2,048-key tiles do not
        # divide 38,400 rows: live lengths up to 35,200 (3,200-row query
        # tiles) take the generic walk (0). At the kernel tests' size the same
        # rule against the kernel's own refusal: 97 live rows of 384 with
        # 256-key tiles get 0, and their structure would make stack raise.
        op = self.op
        fitted = op.structured_tiling(2, 19200).fit(self.config, 19200, 2)
        self.assertEqual((fitted.block_q, fitted.block_kv), (3200, 2048))
        for used, dense in ((30_000, False), (35_200, False), (35_201, True)):
            got = op.static_structure(used, 2, 19200, self.config)
            self.assertEqual(got > 35_200 if dense else got == 0, True, (used, got))
        tiling = dataclasses.replace(_TILING, key_tile=256)
        config = dataclasses.replace(_CONFIG, layers=2)
        with (
            patch.object(
                op,
                "STRUCTURED_TILINGS",
                {(1, 384): tiling},
            ),
        ):
            self.assertEqual(op.static_structure(97, 1, 384, config), 0)
            first = op.static_structure(300, 1, 384, config)
        self.assertGreater(first, 0)
        with self.assertRaisesRegex(ValueError, "takes the dense walk"):
            _kernel_arguments(97, rows=384, structure=97, tiling=tiling)
        _kernel_arguments(300, rows=384, structure=first, tiling=tiling)

    def test_op_signatures(self):
        # cpu_export_jax_op tells tensors from static arguments by the
        # annotations: the vouched op takes the tried heads and the tally
        # after the live length, a structured op the static structure (an
        # int) last.
        op = self.op
        weights = list(self.pack.WEIGHT_ORDER)
        tensors = ["x", "onehot", "cos", "sin", "tables", "used"]
        for vouched, structured in ((False, False), (True, False), (True, True)):
            signature = op._op_signature(vouched, structured)
            names = list(signature.parameters)
            want = tensors + (["vouch", "tally"] if vouched else []) + weights
            self.assertEqual(names, want + (["structure"] if structured else []))
            kinds = [p.annotation for p in signature.parameters.values()]
            self.assertEqual(kinds[: len(want)], [jax.Array] * len(want))
            if structured:
                self.assertIs(kinds[-1], int)

    def test_pack_blocks_is_pack_weights(self):
        # The torch packer (sglang's [q | k | v] qkv rows, at pack.tile_widths)
        # packs exactly the layout reference.pack_weights packs from the
        # checkpoint (each head's q, k, v rows together), staged through host
        # memory or not, and frees each block's projections.
        pack, config = self.pack, _CONFIG
        layers = _blocks(config)
        want = ref.pack_weights(layers, config, **pack.tile_widths(config))
        for stage in (False, True):
            with self.subTest(stage_on_host=stage):
                blocks = [_torch_block_module(layer, config) for layer in layers]
                got = pack.pack_blocks(blocks, config, stage_on_host=stage)
                self.assertEqual(list(got), list(pack.WEIGHT_ORDER))
                for name in pack.WEIGHT_ORDER:
                    np.testing.assert_array_equal(
                        got[name].float().numpy(), np.asarray(want[name], np.float32)
                    )
                self.assertEqual(blocks[0].attn.qkv_proj.weight.numel(), 0)
        rows = torch.tensor([0, 3, 5, 127, 1])
        np.testing.assert_array_equal(
            pack.table_onehot(rows).float().numpy(),
            np.asarray(ref.table_onehot(jnp.asarray(rows.numpy())), np.float32),
        )


# A served cell's vouched, structured op, as hook._op_for builds it (the
# cell's levers and tiling bounds, from op's tables), compiled for its tpu7x
# topology at H3's widths with libtpu's compile-only client; the static
# structure of a 1344x768x124 prompt's live length.
_SERVED_COMPILE = r"""
    import importlib.util
    if importlib.util.find_spec("libtpu") is None:
        print("SKIP no libtpu")
        raise SystemExit(0)
    from jax.experimental import topologies
    from jax.sharding import NamedSharding, PartitionSpec as P
    import jax.numpy as jnp
    import numpy as np
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op, pack
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import reference as ref
    devices, rows, levers, bounds = t._CELLS[SERVED_CELL]
    topology = {8: "tpu7x:2x2x1", 4: "tpu7x:2x1x1", 2: "tpu7x:1x1x1"}[devices]
    mesh = jax.sharding.Mesh(
        np.asarray(topologies.get_topology_desc(topology, "tpu").devices), ("sp",))
    config = ref.Config()
    overrides = op.parse_tiling(bounds)
    levers = op.effective_levers(levers, vouched=True)
    fn = op.stack_function(mesh, config, devices, margin=1.1, structured=True,
                           levers=levers, overrides=overrides)
    structure = op.static_structure(37_749, devices, rows, config, levers, overrides)
    tiles = pack.tile_widths(config)
    L, H, D, F, W, heads = (config.layers, config.hidden, config.head_dim, config.ffn,
                            config.width, config.heads)
    g = tiles["qkv_heads"]
    shapes = {"norm1": (L, 1, H), "norm2": (L, 1, H), "q_norm": (L, 1, D),
              "k_norm": (L, 1, D), "wqkv": (L, heads // g, H, 3 * g * D),
              "wo": (L, H // tiles["out_cols"], W, tiles["out_cols"]),
              "w13": (L, F // tiles["ffn_cols"], H, 2 * tiles["ffn_cols"]),
              "w2": (L, H // tiles["down_cols"], F, tiles["down_cols"])}
    def spec(shape, partition, dtype=jnp.bfloat16):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, partition))
    total, shard = rows * devices, P("sp")
    args = [spec((total, H), shard), spec((total, 128), shard),
            spec((total, D), shard), spec((total, D), shard),
            spec((L, 6, pack.TABLE_ROW_TILE, H), P()), spec((1,), P(), jnp.int32),
            spec((L, heads), P(), jnp.int32), spec((2,), P(), jnp.int32)]
    args += [spec(shapes[name], P()) for name in pack.WEIGHT_ORDER]
    jax.jit(fn, static_argnums=(len(args),)).lower(*args, structure).compile()
    print("COMPILED " + json.dumps({"structure": structure}))
"""


# The image server's op (op.stack_function without the static-structure
# option or vouching) at IMAGE_ROWS a device, with span_q_tiles IMAGE_SPAN,
# compiled for tpu7x 2x2x1.
_IMAGE_COMPILE = r"""
    import importlib.util
    if importlib.util.find_spec("libtpu") is None:
        print("SKIP no libtpu")
        raise SystemExit(0)
    from jax.experimental import topologies
    from jax.sharding import NamedSharding, PartitionSpec as P
    import jax.numpy as jnp
    import numpy as np
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op, pack
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import reference as ref
    devices, rows = 8, IMAGE_ROWS
    mesh = jax.sharding.Mesh(
        np.asarray(topologies.get_topology_desc("tpu7x:2x2x1", "tpu").devices), ("sp",))
    config = ref.Config()
    fn = op.stack_function(mesh, config, devices, span_q_tiles=IMAGE_SPAN)
    tiles = pack.tile_widths(config)
    L, H, D, F, W, heads = (config.layers, config.hidden, config.head_dim, config.ffn,
                            config.width, config.heads)
    g = tiles["qkv_heads"]
    shapes = {"norm1": (L, 1, H), "norm2": (L, 1, H), "q_norm": (L, 1, D),
              "k_norm": (L, 1, D), "wqkv": (L, heads // g, H, 3 * g * D),
              "wo": (L, H // tiles["out_cols"], W, tiles["out_cols"]),
              "w13": (L, F // tiles["ffn_cols"], H, 2 * tiles["ffn_cols"]),
              "w2": (L, H // tiles["down_cols"], F, tiles["down_cols"])}
    def spec(shape, partition, dtype=jnp.bfloat16):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, partition))
    total, shard = rows * devices, P("sp")
    args = [spec((total, H), shard), spec((total, 128), shard),
            spec((total, D), shard), spec((total, D), shard),
            spec((L, 6, pack.TABLE_ROW_TILE, H), P()), spec((1,), P(), jnp.int32)]
    args += [spec(shapes[name], P()) for name in pack.WEIGHT_ORDER]
    jax.jit(fn).lower(*args).compile()
    print("COMPILED")
"""


def _skip_or_fail(test, stdout: str) -> None:
    """A compile-only test's verdict on a missing libtpu: a failure in CI, a
    skip elsewhere."""
    if "SKIP" in stdout:
        if is_in_ci():
            test.fail(f"CI needs libtpu's compile-only client: {stdout.strip()}")
        test.skipTest(f"no compile-only v7x client: {stdout.strip()}")


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestCompiledForTpu(CustomTestCase):
    """Mosaic compiles every served cell's op (VMEM, remote DMAs) for its
    tpu7x topology at H3's widths, built from op's own tables
    (libtpu's compile-only client), and lowers a structure to the static
    program."""

    def _compile(self, cell):
        code = _SERVED_COMPILE.replace("SERVED_CELL", repr(cell))
        stdout = _in_fresh_process(1, code, timeout=1800)
        _skip_or_fail(self, stdout)
        self.assertIn("COMPILED", stdout)
        result = json.loads(stdout.split("COMPILED ", 1)[1].splitlines()[0])
        self.assertGreater(result["structure"], 0)

    def test_compiles_g4_base(self):
        self._compile(("g4", "base"))

    def test_compiles_g4_adopted(self):
        self._compile(("g4", "adopted"))

    def test_compiles_g2_base(self):
        self._compile(("g2", "base"))

    def test_compiles_g2_adopted(self):
        self._compile(("g2", "adopted"))

    def test_compiles_g1_base(self):
        self._compile(("g1", "base"))

    def test_compiles_g1_adopted(self):
        self._compile(("g1", "adopted"))

    @unittest.skipUnless(_HAS_TORCH, "needs torch (op imports pack)")
    def test_compiles_every_rule_row_count(self):
        # The 4-chip recipe's vouched structured op at each row count the
        # tiling rule covers: the rule trusts an estimate of VMEM, and its
        # 640-row phase tiles come within 0.1 MiB of the limit.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

        def compiled(rows):
            code = _SERVED_COMPILE.replace(
                "devices, rows, levers, bounds = t._CELLS[SERVED_CELL]",
                f"devices, _, levers, bounds = t._CELLS[('g4', 'adopted')]; rows = {rows}",
            ).replace("37_749", str(rows * 8 - 300))
            return _in_fresh_process(1, code, timeout=1800)

        with ThreadPoolExecutor(4) as pool:
            runs = {
                rows: pool.submit(compiled, rows) for rows in sorted(op.RULE_ROWS[8])
            }
        for rows, run in runs.items():
            with self.subTest(rows=rows):
                stdout = run.result()
                _skip_or_fail(self, stdout)
                result = json.loads(stdout.split("COMPILED ", 1)[1].splitlines()[0])
                self.assertGreater(result["structure"], 0)

    def test_compiles_image_rows(self):
        # The image server's op (no static structure, no vouching) at the 2K,
        # 2K long-prompt and 4K rows a device, tpu7x 2x2x1, H3's widths; at
        # 4K span_q_tiles gives the default tiling.
        for rows, span in ((640, False), (640, True), (896, True), (2304, False)):
            with self.subTest(rows=rows, span=span):
                code = _IMAGE_COMPILE.replace("IMAGE_ROWS", str(rows))
                code = code.replace("IMAGE_SPAN", str(span))
                stdout = _in_fresh_process(1, code, timeout=1800)
                _skip_or_fail(self, stdout)
                self.assertIn("COMPILED", stdout)

    def test_a_structure_lowers_to_the_static_program(self):
        # The Mosaic kernel (without source locations) of a traced live
        # length shaped by static_structure 3,000 or 2,950 is the static
        # 3,010's: 4,096 rows on two v7x cores, 2,048-row query and key
        # tiles, all three ending in query tile 1 with 1,024 tail rows and
        # cutting key tile 1. Without the structure it is another program.
        stdout = _in_fresh_process(1, _LOWER_STRUCTURE, timeout=1800)
        _skip_or_fail(self, stdout)
        result = json.loads(stdout.splitlines()[-1])
        self.assertEqual(
            len(set(map(tuple, result["structures"]))), 1, result["structures"]
        )
        self.assertTrue(result["shaped_is_static"])
        self.assertTrue(result["one_program_per_structure"])
        self.assertFalse(result["traced_is_static"])

    def test_row_tile_flags_compile_at_every_long_row_count(self):
        # Under the launcher's scoped-VMEM flag libtpu aborted the process on
        # these reductions at most row counts from 8,448 a device on: a
        # 1344x768 10 s clip (9,216) took the server down.
        stdout = _in_fresh_process(1, _COMPILE_ROW_FLAGS, timeout=1800)
        _skip_or_fail(self, stdout)
        self.assertIn("COMPILED", stdout)

    def test_compiles_rows_of_704_row_tiles(self):
        # The generic walk at 5,632 rows a device (1280x704, 6 s, with a
        # reference image), where 704-row phase A tiles with 24 staging slots
        # take 65.1 MiB of the 64 MiB of scoped VMEM.
        code = _SERVED_COMPILE.replace(
            "devices, rows, levers, bounds = t._CELLS[SERVED_CELL]",
            "devices, _, levers, bounds = t._CELLS[('g4', 'adopted')]; rows = 5632",
        ).replace(
            "op.static_structure(37_749, devices, rows, config, levers, overrides)", "0"
        )
        stdout = _in_fresh_process(1, code, timeout=1800)
        _skip_or_fail(self, stdout)
        self.assertIn('COMPILED {"structure": 0}', stdout)


_LOWER_STRUCTURE = r"""
    import base64, re
    from jax._src.interpreters import mlir as jax_mlir
    from jax._src.lib import tpu
    from jax._src.lib.mlir import ir
    from jax.experimental import topologies
    from jax.sharding import NamedSharding, PartitionSpec as P
    import jax.numpy as jnp
    import numpy as np
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import kernel as mk
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import reference as ref
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import tiling as tl
    import importlib.util
    if importlib.util.find_spec("libtpu") is None:
        print("SKIP no libtpu")
        raise SystemExit(0)
    devices = topologies.get_topology_desc("tpu7x:1x1x1", "tpu").devices
    mesh = jax.sharding.Mesh(np.asarray(devices), ("sp",))
    config = ref.Config(layers=1)
    rows = 2048
    tiling = tl.Tiling(sub_rows=640, stage_slots=24, block_kv_compute_online=1024,
                       mlp_rows=640, chunk_rows=80)
    packed = {"norm1": (1, 1, config.hidden), "norm2": (1, 1, config.hidden),
              "q_norm": (1, 1, 128), "k_norm": (1, 1, 128),
              "wqkv": (1, 28, config.hidden, 768), "wo": (1, 7, config.width, 768),
              "w13": (1, 56, config.hidden, 512), "w2": (1, 21, config.ffn, 256)}
    def spec(shape, partition, dtype=jnp.bfloat16):
        return jax.ShapeDtypeStruct(shape, dtype, sharding=NamedSharding(mesh, partition))
    shard = P("sp")
    total = rows * len(devices)
    args = [spec((total, config.hidden), shard), spec((total, 128), shard),
            spec((total, 128), shard), spec((total, 128), shard),
            spec((1, 6, 16, config.hidden), P()), spec((1,), P(), jnp.int32)]
    args += [spec(packed[name], P()) for name in mk._WEIGHT_ORDER]
    def kernel_body(static_used=None, structure=None):
        def local(x, onehot, cos, sin, tables, live, *weights):
            extra = {} if structure is None else {"static_structure": structure}
            return mk.stack(x, dict(zip(mk._WEIGHT_ORDER, weights)), tables, onehot, cos, sin,
                            live[0] if static_used is None else static_used, config=config,
                            tiling=tiling, axis="sp", narrow_tail=True, **t._LOSSLESS, **extra)
        text = jax.jit(jax.shard_map(local, mesh=mesh, check_vma=False,
                                     in_specs=(shard,) * 4 + (P(),) * 10,
                                     out_specs=shard)).lower(*args).as_text()
        (body,) = set(re.findall(
            r'(?:\\22|\\"|")body(?:\\22|\\"|"):\s*(?:\\22|\\"|")([A-Za-z0-9+/=]+)', text))
        with jax_mlir.make_ir_context() as context:
            context.allow_unregistered_dialects = True
            tpu.register_dialect(context)
            module = ir.Module.parse(base64.b64decode(body))
            return module.operation.get_asm(enable_debug_info=False)
    static = kernel_body(static_used=3010)
    shaped = kernel_body(structure=3000)
    print(json.dumps({
        "structures": [list(mk.loop_structure(u, rows, len(devices), config, tiling))
                       for u in (2950, 3000, 3010)],
        "shaped_is_static": shaped == static,
        "one_program_per_structure": kernel_body(structure=2950) == shaped,
        "traced_is_static": kernel_body() == static,
    }))
"""


_COMPILE_ROW_FLAGS = r"""
    import functools, importlib.util
    if importlib.util.find_spec("libtpu") is None:
        print("SKIP no libtpu")
        raise SystemExit(0)
    os.environ["LIBTPU_INIT_ARGS"] = "--xla_tpu_scoped_vmem_limit_kib=65536"
    from jax.experimental import topologies
    from jax.sharding import SingleDeviceSharding
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import kernel as mk, op
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import reference as ref
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import tiling as tl
    device = topologies.get_topology_desc("tpu7x:1x1x1", "tpu").devices[0]
    config, counts = ref.Config(), set()
    for used in range(8448 * 8, 14848 * 8, 128):
        counts.add(tl.padded_rows(used, 8, op.ROWS_TILING, config) // 8)
    for rows in sorted(counts):
        tiles = op.STACK_TILING.fit(config, rows, 8)
        onehot = jax.ShapeDtypeStruct((rows, 128), jax.numpy.bfloat16,
                                      sharding=SingleDeviceSharding(device))
        for flags, tile in ((mk.row_tile_modes, tiles.qkv_rows),
                            (mk.uniform_row_tiles, tiles.mlp_rows)):
            jax.jit(functools.partial(flags, tile=tile)).lower(onehot).compile()
    print("COMPILED", len(counts))
"""


def _torch_block_module(layer: dict, config):
    """A torch module holding one checkpoint-layout block as ``pack``
    reads sglang's (``attn.qkv_proj`` etc., bf16; qkv as [q | k | v] row
    blocks, as sglang's loader stores it)."""

    def holder(**weights):
        module = torch.nn.Module()
        for name, value in weights.items():
            if isinstance(value, torch.nn.Module):
                setattr(module, name, value)
            else:
                param = torch.nn.Parameter(
                    torch.tensor(value).to(torch.bfloat16), requires_grad=False
                )
                setattr(module, name, param)
        return module

    heads, dim = config.heads, config.head_dim
    qkv = np.asarray(layer["attn.qkv_proj.weight"]).reshape(heads, 3, dim, -1)
    qkv = qkv.transpose(1, 0, 2, 3).reshape(3 * heads * dim, -1)
    return holder(
        attn=holder(
            qkv_proj=holder(weight=qkv),
            out_proj=holder(weight=layer["attn.out_proj.weight"]),
            q_norm=holder(weight=layer["attn.q_norm.weight"]),
            k_norm=holder(weight=layer["attn.k_norm.weight"]),
        ),
        mlp=holder(
            fc1=holder(weight=layer["mlp.fc1.weight"]),
            fc2=holder(weight=layer["mlp.fc2.weight"]),
        ),
        norm1=holder(weight=layer["norm1.weight"]),
        norm2=holder(weight=layer["norm2.weight"]),
    )


def _sglang_dit() -> dict:
    """sglang's MiniMax-H3 DiT module and what a block needs (one rank, SDPA
    attention); a failure in CI, a skip where sglang's diffusion runtime does
    not import."""
    try:
        from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
            MiniMaxH3DiTArchConfig,
        )
        from sglang.multimodal_gen.runtime.distributed.parallel_state import (
            maybe_init_distributed_environment_and_model_parallel,
            model_parallel_is_initialized,
        )
        from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import (
            SDPABackend,
        )
        from sglang.multimodal_gen.runtime.models.dits import minimax_h3 as dit
        from sglang.multimodal_gen.test.single_test_file.component_accuracy.utils import (
            ensure_distributed_env_defaults,
        )
    except ImportError as error:
        if is_in_ci():
            raise
        raise unittest.SkipTest(f"sglang's diffusion runtime: {error}")
    if not model_parallel_is_initialized():
        ensure_distributed_env_defaults()
        maybe_init_distributed_environment_and_model_parallel(tp_size=1, sp_size=1)
    arch = MiniMaxH3DiTArchConfig(
        num_layers=_CONFIG.layers,
        token_refiner_num_layers=1,
        hidden_size=_CONFIG.hidden,
        num_attention_heads=_CONFIG.heads,
        attention_head_dim=_CONFIG.head_dim,
        ffn_hidden_size=_CONFIG.ffn,
        text_dim=64,
        time_embed_hidden_size=64,
        time_embed_dim=64,
        adaln_out_features=18 * _CONFIG.hidden,
        final_adaln_out_features=2 * _CONFIG.hidden,
    )
    return {"dit": dit, "arch": arch, "sdpa": SDPABackend}


def _sglang_block(sglang: dict, layer: dict, index: int):
    """sglang's block ``index`` holding one checkpoint-layout block of
    ``_blocks``: qkv as sglang's loader stores it ([q | k | v] row blocks, from
    each head's q, k, v rows together), the rest as is, bf16."""
    dit, arch = sglang["dit"], sglang["arch"]
    block = dit.MiniMaxH3DiTBlock(arch, None, prefix=f"blocks.{index}")
    block.requires_grad_(False)
    heads, dim = _CONFIG.heads, _CONFIG.head_dim
    qkv = torch.tensor(layer["attn.qkv_proj.weight"]).reshape(heads, 3, dim, -1)
    values = {
        "attn.qkv_proj.weight": qkv.transpose(0, 1).reshape(3 * heads * dim, -1),
        **{
            name: torch.tensor(value)
            for name, value in layer.items()
            if name != "attn.qkv_proj.weight"
        },
    }
    params = dict(block.named_parameters())
    for name, value in values.items():
        params[name].data.copy_(value.to(params[name].dtype))
    block = block.to(torch.bfloat16)
    for module in block.modules():
        if isinstance(module, dit.MiniMaxH3Attention):
            module._set_attention_backend(sglang["sdpa"])
    return block


if __name__ == "__main__":
    unittest.main()
