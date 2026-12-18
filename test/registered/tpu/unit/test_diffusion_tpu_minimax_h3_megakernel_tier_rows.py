# SPDX-License-Identifier: Apache-2.0
"""MiniMax-H3 DiT megakernel: each video canvas pads to its own row count.

``SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS`` lists the rows a device the packed
sequence pads to, and a request takes the fewest it fits. The 4-chip recipe
lists 2,048, 4,352 and 4,864 (and, for the lengths between, counts that run
the generic walk): a 5 s clip at 864x480, 1280x704 and 1344x768
then pads to less than one query tile, the kernel's dense walk, where a single
4,864 left the two smaller canvases one or more query tiles of padding rows.

- padding: the real packed layouts of every canvas (t2va and fl2va, short and
  long prompts) through the megakernel's padding hook, as the recipe sets it;
  a 15 s clip no listed count holds pads by the kernel's rule, as before;
- options: the row counts parse, and every listed count must tile;
- compile: the recipe's op (static structure, vouched, its levers and tiling
  bounds) at 4,352 and 2,048 rows a device compiles for tpu7x (libtpu's
  compile-only client, Mosaic's scoped-VMEM check), and a tiling over VMEM
  fails the same compile;
- text warm-up: at each of the recipe's layouts, its warm-up lengths run every
  text-encoder bucket, token-refiner bucket and megakernel bin (rows a device,
  static structure) that a prompt of 1-434 tokens runs at the warm-up canvas.
"""

import contextlib
import dataclasses
import os
import re
import subprocess
import sys
import unittest

# Host-CPU tests: in the TPU image the diffusion platform and JAX would
# otherwise select the TPU.
os.environ.setdefault("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import torch

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import (
    MiniMaxH3DiTArchConfig,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
    packed_sequence,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.time_request import (
    minimax_h3_audio_latent_t,
    minimax_h3_video_latent_t,
)
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(
    est_time=300,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "diffusion"],
)

# The megakernel tests' helpers (fake platform, meta operands, padding hooks).
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import test_diffusion_tpu_minimax_h3_megakernel as mk  # noqa: E402

from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.multimodal_gen.minimax_h3 import patches as h3_patches  # noqa: E402
from sglang_tpu.multimodal_gen.minimax_h3 import text_warmup  # noqa: E402
from sglang_tpu.multimodal_gen.minimax_h3.megakernel import hook, pack  # noqa: E402

_BF16 = torch.bfloat16
_DEVICES = 8
# benchmark/tpu/diffusion/minimax_h3.sh at 4 chips (Ulysses 8).
_RECIPE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "../../../../benchmark/tpu/diffusion/minimax_h3.sh",
)
with open(_RECIPE, encoding="utf-8") as _file:
    (_RECIPE_ROWS,) = re.findall(
        r"\b8\) layout=\(SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS=([\d,]+)", _file.read()
    )
_RECIPE_TILING = "block_q=4864+block_kv_compute=1024+block_kv_compute_online=512"


def _clip(seconds: float) -> tuple[int, int, int]:
    """(frames, latent frames, audio frames) of a ``seconds`` clip at 24 fps."""
    frames = round(seconds * 24)
    frames += (5 - frames) % 17
    return (
        frames,
        minimax_h3_video_latent_t(frames),
        minimax_h3_audio_latent_t(frames / 24),
    )


# (canvas, latent h, latent w, seconds, keyframes, rows a device with the
# recipe's ROWS). Latents are the canvas / 16; fl2va puts a first-frame
# keyframe in front of the clip.
_TIERS = (
    ("1344x768 t2va", 48, 84, 5, False, 4864),
    ("1344x768 fl2va", 48, 84, 5, True, 4864),
    ("1280x704 t2va", 44, 80, 5, False, 4352),
    ("1280x704 fl2va", 44, 80, 5, True, 4352),
    ("864x480 t2va", 30, 54, 5, False, 2048),
    ("864x480 fl2va", 30, 54, 5, True, 2048),
)
# Prompt token counts: the shortest, the benchmark prompts' and one that fills
# the first text-encoder bucket (TestTextWarmupLengths takes 1-434).
_TEXT_LENGTHS = (1, 47, 128)
# The recipe's text warm-up runs a prompt of each listed length at startup, at
# the warm-up canvas (1344x768, 5 s, text to video with audio); a prompt of 1 to
# this many tokens then runs on programs compiled at startup.
_WARM_TOKENS = 434


def _layout(text_len, latent_h, latent_w, seconds, keyframe):
    frames, latent_t, audio_t = _clip(seconds)
    return packed_sequence.minimax_h3_packed_sequence(
        text_len=text_len,
        latent_t=latent_t,
        latent_h=latent_h,
        latent_w=latent_w,
        audio_t=audio_t,
        include_keyframe_cond=keyframe,
        keyframe_frame_indices=[0] if keyframe else None,
        frame_count=frames,
    )


@contextlib.contextmanager
def _recipe_flags(rows=_RECIPE_ROWS):
    """The recipe's padding options at 4 chips."""
    with (
        tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_STATIC_STRUCTURE.override(True),
        tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_VOUCH.override(True),
        tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_SUM_VOUCH.override(True),
        tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_TILING.override(_RECIPE_TILING),
        tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS.override(rows),
    ):
        yield


def _config():
    return pack.config_from_arch(MiniMaxH3DiTArchConfig(), 50, _DEVICES)


def _padding_rows_of_a_tile(options, used: int, rows: int) -> tuple[int, int]:
    """(padding rows, query tile rows) of the structured call at ``rows`` a
    device for ``used`` live rows."""
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

    config = _config()
    plan = op.call_plan(
        _DEVICES, rows, used, options.levers, options.tiling_overrides, config
    )
    fitted = plan.tiling.fit(config, rows, _DEVICES)
    return rows * _DEVICES - used, fitted.block_q


@mk._needs(mk._HAS_JAX, "JAX (tiling.padded_rows, op.static_structure)")
class TestTierRows(CustomTestCase):
    def test_rows_parse(self):
        knob = tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS
        for value, want in (
            (None, ()),
            ("4864", (4864,)),
            ("4864,2048, 4352", (2048, 4352, 4864)),
            ("4352,4352", (4352,)),
        ):
            with self.subTest(value=value), knob.override(value):
                self.assertEqual(hook.read_options().rows, want)
        # A thousands separator splits a count ("4,864" into 4 and 864); one
        # at 152,064 leaves the small piece last.
        for value in ("4352,48x", "0,4864", "-4864", "4,864", "152,064"):
            with (
                self.subTest(value=value),
                knob.override(value),
                self.assertRaisesRegex(ValueError, "4864, not 4,864"),
            ):
                hook.read_options()

    def test_every_listed_count_must_tile(self):
        model = mk._tiny_model(device="meta")
        with mk._support():
            self.assertIsNone(
                hook.unsupported_reason(model, hook.Options(rows=(2048, 4352)))
            )
            self.assertIn(
                "SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS=4000",
                hook.unsupported_reason(model, hook.Options(rows=(4000, 4352))),
            )

    def test_each_canvas_pads_to_its_own_rows(self):
        # With the recipe's ROWS every canvas pads to the fewest listed rows
        # it fits, a static-structure shape, with less than one query tile of
        # padding (the dense walk); the live rows and their fields are the
        # stock layout's.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

        config = _config()
        for name, *shape, want in _TIERS:
            for text_len in _TEXT_LENGTHS:
                stock = _layout(text_len, *shape)
                used = int(stock["cu_seqlens"][1])
                with self.subTest(name, text_len=text_len):
                    with _recipe_flags(), mk._padding_restored():
                        options = hook.read_options()
                        hook._use_kernel_padding(_DEVICES, config, options)
                        got = _layout(text_len, *shape)
                    self.assertEqual(got["seq_len"], want * _DEVICES)
                    self.assertEqual(
                        got["cu_seqlens"].tolist(), [0, used, want * _DEVICES]
                    )
                    for key in ("img_pos", "text_pos", "audio_pos", "update_mask"):
                        torch.testing.assert_close(got[key], stock[key])
                    torch.testing.assert_close(
                        got["img_position_ids"][:used], stock["img_position_ids"][:used]
                    )
                    self.assertTrue((got["token_tags"][used:] == -1).all())
                    self.assertIn(want, op.structured_rows(_DEVICES))
                    self.assertTrue(
                        op.static_structure(
                            used,
                            _DEVICES,
                            want,
                            config,
                            options.levers,
                            options.tiling_overrides,
                        )
                    )
                    padding, tile = _padding_rows_of_a_tile(options, used, want)
                    self.assertLess(padding, tile)

    def test_no_length_leaves_a_structured_call_a_tile_of_padding(self):
        # A structured call with a whole query tile of padding is not the dense
        # walk and can run 3x slower: 480P 10 s t2va (30,098 live rows) at
        # 4,352 rows a device took 1,518 ms a call, 411 at 3,840 rows. Every
        # live length the list holds either fills its count to less than a
        # query tile or runs the generic walk.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

        config = _config()
        with _recipe_flags():
            options = hook.read_options()
        levers, overrides = options.levers, options.tiling_overrides
        for used in range(128, options.rows[-1] * _DEVICES + 1, 128):
            total = hook.padded_seq_len(
                used,
                devices=_DEVICES,
                config=config,
                rows=options.rows,
                structured=True,
            )
            rows = total // _DEVICES
            if op.static_structure(used, _DEVICES, rows, config, levers, overrides):
                padding, tile = _padding_rows_of_a_tile(options, used, rows)
                self.assertLess(padding, tile, (used, rows))

    def test_a_count_with_a_query_tile_of_padding_gives_way(self):
        # Whatever the list, a request does not pad to a count that leaves a
        # structured call a whole query tile of padding: 480P 10 s t2va under
        # ROWS=2048,4352,4864 took 1,518 ms a call at 4,352 rows, 383 at the
        # kernel's own 3,840. One row past the tile the listed count stands,
        # and so does a count whose call is the generic walk.
        def pad(used, *rows):
            with _recipe_flags(",".join(map(str, rows))), mk._padding_restored():
                hook._use_kernel_padding(_DEVICES, _config(), hook.read_options())
                return hook._kernel_padding(used) // _DEVICES

        three = (2048, 4352, 4864)
        self.assertEqual(pad(30_098, *three), 3840)
        self.assertEqual(pad(13_444, *three), 1792)
        self.assertEqual(pad(4352 * 7, *three), 3840)
        self.assertEqual(pad(4352 * 7 + 1, *three), 4352)
        self.assertEqual(pad(30_098, 4736), 4736)

    def test_a_clip_no_count_holds_pads_by_the_rule(self):
        # A 15 s 1344x768 clip (109,000+ live rows) fits none of the listed
        # counts: it pads as it does with ROWS=4864, by the kernel's
        # padded_rows rule, and the warning names the list.
        config = _config()
        padded = {}
        for rows in ("4864", _RECIPE_ROWS):
            with (
                _recipe_flags(rows),
                mk._padding_restored(),
                patch_unfit_rows(),
                self.assertLogs(hook.logger, "WARNING") as logs,
            ):
                hook._use_kernel_padding(_DEVICES, config, hook.read_options())
                padded[rows] = _layout(47, 48, 84, 15, False)["seq_len"]
            self.assertIn(
                f"SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS={rows} a device", logs.output[0]
            )
        self.assertEqual(padded["4864"], padded[_RECIPE_ROWS])
        self.assertGreater(padded[_RECIPE_ROWS], 4864 * _DEVICES)


@contextlib.contextmanager
def patch_unfit_rows():
    """A fresh set of logged unfit row counts (each warns once a process)."""
    saved = set(hook._UNFIT_ROWS)
    hook._UNFIT_ROWS.clear()
    try:
        yield
    finally:
        hook._UNFIT_ROWS.clear()
        hook._UNFIT_ROWS.update(saved)


def _recipe_env(num_gpus: int) -> dict:
    """The ``SGLANG_TPU_*`` settings the recipe exports at ``NUM_GPUS``: the
    recipe itself, run with its launch replaced by a dump of its environment."""
    with open(_RECIPE, encoding="utf-8") as file:
        script, launches = re.subn(r"(?m)^exec bash .*$", "env -0", file.read())
    assert launches == 1, "the recipe's launch line moved"
    dump = subprocess.run(
        ["bash", "-c", script, _RECIPE],
        env={
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "NUM_GPUS": str(num_gpus),
            "NODE_RANK": "0",
            "DIST_INIT_ADDR": "127.0.0.1:1",
        },
        check=True,
        capture_output=True,
        text=True,
    ).stdout
    return dict(
        item.split("=", 1)
        for item in dump.split("\0")
        if item.startswith("SGLANG_TPU_")
    )


def _unwarmed_programs(devices: int) -> tuple[list, dict]:
    """The recipe's warm-up lengths at ``devices`` and the programs of a prompt
    of 1 to ``_WARM_TOKENS`` tokens at the warm-up canvas that none of them
    runs (with the first length that runs each), at the recipe's settings."""
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

    with mk.patch.dict(os.environ):
        for name in [name for name in os.environ if name.startswith("SGLANG_TPU_")]:
            del os.environ[name]
        os.environ.update(_recipe_env(devices))
        options = hook.read_options()
        warm = text_warmup.parse_lengths(
            tpu_envs.SGLANG_TPU_OPT_H3_TEXT_WARMUP_LENGTHS.get()
        )
        buckets = not tpu_envs.SGLANG_TPU_DISABLE_H3_TEXT_BUCKETS.get()
    config = pack.config_from_arch(MiniMaxH3DiTArchConfig(), 50, devices)
    _, *canvas, _ = _TIERS[0]  # 1344x768 t2va

    def programs(text_len):
        layout = _layout(text_len, *canvas)
        used = int(layout["cu_seqlens"][1])
        rows = int(layout["seq_len"]) // devices
        structure = (
            op.static_structure(
                used, devices, rows, config, options.levers, options.tiling_overrides
            )
            if options.structured
            else 0
        )
        return (
            (
                "text encoder",
                h3_patches.text_encoder_bucket(text_len) if buckets else text_len,
            ),
            (
                "token refiner",
                h3_patches.refiner_bucket(text_len) if buckets else text_len,
            ),
            ("megakernel", rows, structure),
        )

    with mk._padding_restored():
        hook._use_kernel_padding(devices, config, options)
        warmed = {key for text_len in warm for key in programs(text_len)}
        missing = {}
        for text_len in range(1, _WARM_TOKENS + 1):
            for key in programs(text_len):
                if key not in warmed:
                    missing.setdefault(key, text_len)
    return warm, missing


@mk._needs(mk._HAS_JAX, "JAX (tiling.padded_rows, op.static_structure)")
class TestTextWarmupLengths(CustomTestCase):
    def test_the_warmup_lengths_run_every_program_of_a_prompt(self):
        # A prompt runs a text-encoder bucket, a token-refiner bucket and a
        # megakernel bin: its rows a device and static structure, one program
        # for every live length of the bin. At each layout the recipe serves,
        # with the settings it exports, every program of a 1-434 token prompt
        # at the warm-up canvas must be one a warm-up length runs; else the
        # first request at that length compiles it.
        with open(_RECIPE, encoding="utf-8") as file:
            layouts = [int(n) for n in re.findall(r"(?m)^\s*(\d+)\)", file.read())]
        self.assertEqual(layouts, [2, 4, 8, 16])
        for devices in layouts:
            warm, missing = _unwarmed_programs(devices)
            with self.subTest(devices=devices):
                self.assertEqual(
                    missing,
                    {},
                    "programs (with the first prompt length that runs each) "
                    "SGLANG_TPU_OPT_H3_TEXT_WARMUP_LENGTHS="
                    f"{text_warmup.format_lengths(warm)} does not run",
                )


def _compile_for_tpu7x(rows: int, used: int, tiling=None):
    """The recipe's op (static structure, vouched, its levers and tiling
    bounds) at ``rows`` a device on 8 tpu7x devices (one 2x2x1 host), for
    ``used`` live rows' static structure, compiled by libtpu's compile-only
    client: Mosaic lowers the kernel and refuses scoped VMEM over the
    tiling's limit."""
    import jax
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from sglang_tpu import pallas_export
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

    config = _config()
    mesh = Mesh(
        np.asarray(topologies.get_topology_desc("tpu7x:2x2x1", "tpu").devices).reshape(
            _DEVICES
        ),
        ("sp",),
    )
    with _recipe_flags():
        options = hook.read_options()
    structure = op.static_structure(
        used, _DEVICES, rows, config, options.levers, options.tiling_overrides
    )
    extra = {"tiling": tiling} if tiling is not None else {}
    captured = mk._capture_op(
        config,
        _DEVICES,
        mesh,
        structured=True,
        vouch_margin=options.vouch_margin,
        levers=options.levers,
        tiling_overrides=options.tiling_overrides,
        **extra,
    )
    in_specs, out_specs = op.vouched_partition_specs()
    args = mk._meta_operands(config, rows, 40)
    heads = torch.empty((config.layers, config.heads), dtype=torch.int32)
    args[6:6] = [heads, torch.empty(2, dtype=torch.int32)]
    dtypes = {_BF16: jax.numpy.bfloat16, torch.int32: jax.numpy.int32}
    placeholders = [
        jax.ShapeDtypeStruct(
            (tensor.shape[0] * (_DEVICES if spec == P("sp") else 1), *tensor.shape[1:]),
            dtypes[tensor.dtype],
            sharding=NamedSharding(mesh, spec),
        )
        for tensor, spec in zip(args, in_specs)
    ]
    jitted = jax.jit(
        captured["function"],
        static_argnums=(len(in_specs),),
        keep_unused=True,
        out_shardings=tuple(NamedSharding(mesh, spec) for spec in out_specs),
    )
    with (
        mk.patch.object(
            pallas_export, "get_torch_tpu_device_kind", return_value="TPU v7"
        ),
        pallas_export.tpu_info_for_cpu_export(),
    ):
        return structure, jitted.lower(*placeholders, structure).compile()


@mk._needs(mk._HAS_LIBTPU, "libtpu's compile-only tpu7x topology")
class TestTierRowsCompileForTpu7x(CustomTestCase):
    def test_the_new_row_counts_compile(self):
        # The served program of a 47-token prompt at 1280x704 (4,352 rows a
        # device) and at 864x480 (2,048): the dense walk, the recipe's levers,
        # within tpu7x's 64 MiB of scoped VMEM.
        for rows, shape in ((4352, (44, 80)), (2048, (30, 54))):
            used = int(_layout(47, *shape, 5, False)["cu_seqlens"][1])
            with self.subTest(rows=rows, used=used):
                structure, compiled = _compile_for_tpu7x(rows, used)
                self.assertGreater(structure, 0)
                stats = compiled.memory_analysis()
                # The packed weights: 50 blocks of bf16 projections a device.
                self.assertGreater(stats.argument_size_in_bytes, 38 * 10**9)

    def test_a_tiling_over_vmem_fails_to_compile(self):
        # Negative control: the compile above is the VMEM check. 1,088-row
        # phase tiles with 48 staging slots do not fit (op's own estimate, off
        # here, sends such a call to the generic walk).
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import kernel, op

        tiling = dataclasses.replace(
            op.STACK_TILING, qkv_rows=1088, mlp_rows=1088, stage_slots=48
        )
        used = int(_layout(47, 44, 80, 5, False)["cu_seqlens"][1])
        with (
            mk.patch.object(kernel, "scoped_vmem", return_value=0),
            self.assertRaisesRegex(Exception, "RESOURCE_EXHAUSTED.*vmem"),
        ):
            _compile_for_tpu7x(4352, used, tiling=tiling)


def setUpModule():
    mk.setUpModule()


def tearDownModule():
    mk.tearDownModule()


if __name__ == "__main__":
    unittest.main()
