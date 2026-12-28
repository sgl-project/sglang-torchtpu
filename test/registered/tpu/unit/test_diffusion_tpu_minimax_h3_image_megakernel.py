# SPDX-License-Identifier: Apache-2.0
"""CPU tests: MiniMax-H3-Image (t2i and edit) through the MiniMax-H3 DiT megakernel.

The image DiT is the video DiT: the same block class and widths, without the
audio rows and the audio projections outside the blocks. The megakernel's
hooks already wrap the image denoise loop and the packed builders' padding,
which the image stage reaches through ``minimax_h3/image.py``. What differs is
the packed layout: ``[text | reference images | target image | padding]``,
one frame each, references at the fixed condition timestep. These tests run
that layout end to end:

- padding: every product tier pads, through the image stage and the
  megakernel's padding hook at Ulysses 8, to the kernel's rows (a multiple of
  128 a device that ``tiling.padded_rows`` tiles), its live rows unchanged;
- numerics: a t2i and an edit request through ``hook.enable`` and the image
  denoise loop, the op's own JAX function in Pallas interpret mode on 2 CPU
  devices: each step's rows within the bf16 floor of sglang's blocks on the
  same inputs; planted bugs (each token's AdaLN row, RoPE) are far over it;
- compile: the op at every image tier's rows compiles for tpu7x (libtpu's
  compile-only client, Mosaic's scoped-VMEM check), and a tiling over VMEM
  does not.

Outside CI, tests skip without JAX or libtpu; in CI (SGLANG_IS_IN_CI) a
missing one fails.
"""

import contextlib
import dataclasses
import json
import os
import socket
import subprocess
import sys
import unittest
from unittest.mock import patch

# Host-CPU tests: in the TPU image the diffusion platform and JAX would
# otherwise select the TPU.
os.environ.setdefault("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np
import torch

from sglang.multimodal_gen.configs.models.dits.minimax_h3 import MiniMaxH3DiTArchConfig
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3 import (
    packed_sequence,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.denoise_loop import (
    MINIMAX_H3_VIDEO_ROW_WIDTH,
    PackedBranchInputs,
    minimax_h3_image_denoise_loop,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.minimax_h3.stages import (
    denoising,
)
from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase

register_tpu_ci(
    est_time=600,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "diffusion"],
)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# The megakernel's own CPU tests: their small-model, hook and export helpers.
import test_diffusion_tpu_minimax_h3_megakernel as mk  # noqa: E402

from sglang_tpu.envs import envs as tpu_envs  # noqa: E402
from sglang_tpu.multimodal_gen.minimax_h3 import image as minimax_h3_image  # noqa: E402
from sglang_tpu.multimodal_gen.minimax_h3 import patches  # noqa: E402
from sglang_tpu.multimodal_gen.minimax_h3.megakernel import hook, pack  # noqa: E402

_BF16 = torch.bfloat16


def _image_arch(heads: int = 2) -> MiniMaxH3DiTArchConfig:
    """The megakernel tests' small arch, audio-free like the image checkpoint
    (transformer/config.json ``audio_enabled: false``)."""
    arch = mk._arch(heads=heads)
    arch.audio_enabled = False
    return arch


def _embedding(text_len: int, text_dim: int, vision: tuple[int, int] | None = None):
    """The text encoder's output for one branch: hidden states and tags, the
    rows ``vision`` [start, end) tagged visual (0) as an edit prompt's
    reference-image tokens."""
    generator = torch.Generator().manual_seed(text_len)
    tags = torch.ones(text_len, dtype=torch.long)
    if vision is not None:
        tags[vision[0] : vision[1]] = 0
    return {
        "text_len": text_len,
        "hidden_states": torch.randn(text_len, text_dim, generator=generator).to(_BF16),
        "text_token_tags": tags,
    }


@contextlib.contextmanager
def _image_padding():
    """The worker's padding chain for the image stage, every patched name
    restored after: the megakernel's HookRegistry hooks (mk._hooked), the TPU
    platform's 512-row alignment (minimax_h3/patches.py) and the image stage's
    wrap (minimax_h3/image.py install)."""
    with (
        mk._hooked(),
        patch.object(
            denoising, "_image_packed_seq_len", denoising._image_packed_seq_len
        ),
        patch.object(
            packed_sequence,
            "minimax_h3_padded_seq_len",
            patches._padded_to_tpu_alignment(packed_sequence.minimax_h3_padded_seq_len),
        ),
    ):
        minimax_h3_image.install()
        yield


# ------------------------------------------------------------------ padding

# Product tiers at Ulysses 8, text lengths by the H3 tokenizer: (name,
# text tokens, target latent h, w, reference latents, kernel rows a device by
# the padded_rows rule, with SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS=640). Every 1K
# and 2K request runs on a ~2048^2 canvas (latent = canvas / 16); 4K 1:1 is
# 4096^2, 4K 16:9 5472x3072. Text: short and long reference prompts, and
# production prompts after prompt expansion.
_TIERS = (
    ("2K 1:1, short prompt", 50, 128, 128, [], 768, 640),
    ("2K 1:1, long prompt", 326, 128, 128, [], 768, 640),
    ("2K 16:9", 326, 96, 170, [], 768, 640),
    ("2K 21:9", 326, 84, 196, [], 768, 640),
    ("2K 1:1, expanded prompt", 2766, 128, 128, [], 896, 896),
    ("2K 1:1, longest expanded prompt", 4924, 128, 128, [], 1152, 1152),
    ("4K 1:1", 326, 256, 256, [], 2304, 2304),
    ("4K 16:9", 326, 192, 342, [], 2304, 2304),
    ("4K 1:1, expanded prompt", 2766, 256, 256, [], 2560, 2560),
    ("4K 1:1, longest expanded prompt", 4924, 256, 256, [], 2688, 2688),
    ("edit, one 1024^2 reference @2K", 1076, 128, 128, [(64, 64)], 896, 896),
    ("edit, one 2048^2 reference @2K", 1076, 128, 128, [(128, 128)], 1536, 1536),
)


def _branch(text_len, latent_h, latent_w, refs, text_dim=8):
    blocks = [{"kind": "image", "latent_h": h, "latent_w": w} for h, w in refs]
    return denoising._image_branch_inputs(
        _embedding(text_len, text_dim), blocks, latent_h, latent_w
    )


@mk._needs(mk._HAS_JAX, "JAX (tiling.padded_rows)")
class TestImagePadding(CustomTestCase):
    def test_each_tier_pads_to_the_kernel_rows(self):
        # The image stage's own length (live rows rounded to 16, plus 16)
        # reaches the megakernel's padding through the TPU alignment: a
        # multiple of 128 rows a device (the stack refuses others), the live
        # rows unchanged. The padded_rows rule takes 768 rows a device for a
        # 2K request without prompt expansion or references, 20% over the 640
        # that ROWS=640 gives it; larger requests do not fit 640 and pad by
        # the rule.
        config = pack.config_from_arch(MiniMaxH3DiTArchConfig(), 50, 8)
        stock = {name: _branch(*tier[:4]) for name, *tier in _TIERS}
        for column, override in ((-2, None), (-1, 640)):
            with (
                _image_padding(),
                tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS.override(override),
            ):
                hook._use_kernel_padding(8, config, hook.read_options())
                padded = {name: _branch(*tier[:4]) for name, *tier in _TIERS}
            for name, *tier in _TIERS:
                rows = tier[column]
                with self.subTest(name, rows_option=override):
                    ref, got = stock[name].packed, padded[name].packed
                    used = int(ref["cu_seqlens"][1])
                    self.assertEqual(got["seq_len"], 8 * rows)
                    self.assertEqual(got["cu_seqlens"].tolist(), [0, used, 8 * rows])
                    torch.testing.assert_close(
                        got["img_position_ids"][:used], ref["img_position_ids"][:used]
                    )
                    self.assertTrue((got["token_tags"][used:] == -1).all())
                    torch.testing.assert_close(
                        padded[name].token_tags[:used], stock[name].token_tags[:used]
                    )
                    for key in ("img_pos", "text_pos", "update_mask"):
                        torch.testing.assert_close(got[key], ref[key])

    def test_the_video_recipe_rows_pad_an_image_to_a_video(self):
        # The video recipe's 4-chip ROWS (4,864) fits every image request: a
        # 2K image would pad to 4,864 rows a device, 7.6x the 640 it needs.
        config = pack.config_from_arch(MiniMaxH3DiTArchConfig(), 50, 8)
        with (
            _image_padding(),
            tpu_envs.SGLANG_TPU_OPT_H3_MEGAKERNEL_ROWS.override(4864),
        ):
            hook._use_kernel_padding(8, config, hook.read_options())
            self.assertEqual(_branch(326, 128, 128, []).packed["seq_len"], 8 * 4864)


# ------------------------------------------------- numerics, interpret mode

_DEVICES = 2
# Each case: text tokens, the text rows tagged visual, target latent, the
# reference latents. Both pad to 256 rows a device (512 rows): t2i 269 live
# rows, edit 298 (the reference at the condition timestep: two AdaLN steps).
_CASES = {
    "t2i": (100, None, (26, 26), []),
    "edit": (90, (20, 50), (24, 24), [(16, 16)]),
}
_SIGMAS = (1.0, 0.7, 0.4)


def _run_errors(args: list[str], timeout: int = 3600) -> dict:
    """This file's ``args`` mode in a fresh process with ``_DEVICES`` CPU
    devices; its last stdout line, as JSON."""
    with socket.socket() as probe:
        probe.bind(("127.0.0.1", 0))
        port = probe.getsockname()[1]
    env = dict(
        os.environ,
        XLA_FLAGS=f"--xla_force_host_platform_device_count={_DEVICES}",
        JAX_PLATFORMS="cpu",
        MASTER_PORT=str(port),
    )
    result = subprocess.run(
        [sys.executable, os.path.abspath(__file__), *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        raise AssertionError(result.stderr[-4000:])
    return json.loads(result.stdout.splitlines()[-1])


def _placed(jitted, mesh, specs, tensors):
    """``jitted`` on ``tensors`` placed by ``specs``; its rows as f32 numpy."""
    import jax
    from jax.sharding import NamedSharding

    out = jitted(
        *[
            jax.device_put(mk._to_jax(tensor), NamedSharding(mesh, spec))
            for tensor, spec in zip(tensors, specs)
        ]
    )
    return np.asarray(out[0] if isinstance(out, tuple) else out, np.float32)


def _block_truth(blocks, request, arch, used: int):
    """sglang's blocks on one step's recorded inputs: (fp32 truth, bf16 as
    served), the live rows. The recorded AdaLN input and RoPE cache are
    already bf16, so both arms see the same inputs."""
    want = {
        "x": request["hidden"],
        "adaln_input": request["adaln_input"],
        "adaln_input_fp32": request["adaln_input"].float(),
        "combined": request["combined_indices"],
        "cos_sin_cache": request["rope_cache"][0],
        "cos_sin_cache_fp32": request["rope_cache"][0].float(),
        "cu_seqlens": request["cu_seqlens"],
    }
    truth = mk._eager_stack(blocks, want, arch, fp32=True)[:used].numpy()
    served = mk._eager_stack(blocks, want, arch, fp32=False)[:used].numpy()
    return truth, served


def _image_errors(case: str, vouch: bool, bugs: list[str]) -> dict:
    """One ``case`` request through ``hook.enable`` and the image denoise loop
    on a two-block audio-free DiT (block 0 at a fixed max, block 1 online),
    against sglang's own blocks on each step's inputs.

    The op is ``op.build_stack_op``'s own function (its export stubbed) on 2
    CPU devices in interpret mode. This process holds every row (one rank, as
    sglang's forward runs at sequence parallel 1); the stack's forward gets
    Ulysses as the 2-rank world would set it, and the op splits the rows over
    the devices as torch_tpu's export would. ``bugs``: the error of each
    planted bug on the last step's operands."""
    import functools
    import types

    import jax
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, NamedSharding

    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

    text_len, vision, (latent_h, latent_w), refs = _CASES[case]
    arch = _image_arch(heads=_DEVICES)
    model = mk._tiny_model(arch)
    # Block 1's q/k norms 3x: the norm bound leaves it online.
    mk._randomize_block(model.blocks[1], arch, norm_scale=3.0)
    # A time embedding that tells the target's timestep from the references'.
    for param in model.time_embedder.parameters():
        param.data.normal_(0, 0.5)
    originals = [mk._clone_block(block, arch) for block in model.blocks]
    mesh = Mesh(np.asarray(jax.devices()[:_DEVICES]), ("sp",))
    interpret = pltpu.InterpretParams(detect_races=False, dma_execution_mode="on_wait")
    calls = []

    def export(name, function, *, mesh, input_partition_specs, output_partition_specs):
        jitted = jax.jit(function)

        def run(*tensors):
            placed = [
                jax.device_put(mk._to_jax(tensor), NamedSharding(mesh, spec))
                for tensor, spec in zip(tensors, input_partition_specs)
            ]
            out = jitted(*placed)
            outs = [
                mk._from_jax(array)
                for array in (out if isinstance(out, tuple) else (out,))
            ]
            calls.append(
                dict(
                    name=name,
                    tensors=tensors,
                    run=functools.partial(_placed, jitted, mesh, input_partition_specs),
                    rows=outs[0].float().numpy(),
                )
            )
            return tuple(outs) if isinstance(out, tuple) else outs[0]

        return run

    real_plain, real_vouched = op.sharded_stack, op.sharded_vouched_stack

    def plain(mesh, config, tiling, interpret_=False, options=op.STACK_KWARGS):
        return real_plain(mesh, config, tiling, interpret, options)

    def vouched(
        mesh,
        config,
        tiling,
        margin,
        interpret_=False,
        options=op.STACK_KWARGS,
        **kwargs,
    ):
        return real_vouched(mesh, config, tiling, margin, interpret, options, **kwargs)

    exporter = types.ModuleType("sglang_tpu.pallas_jax_op")
    exporter.cpu_export_jax_op = export
    seen = []
    real_forward = hook.H3MegakernelStack.forward

    def forward(stack_self, hidden, **block_kwargs):
        seen.append(dict(hidden=hidden.clone(), **block_kwargs))
        return real_forward(
            stack_self, hidden, **{**block_kwargs, "ulysses_active": True}
        )

    with contextlib.ExitStack() as stack:
        for patcher in (
            patch.object(op, "sharded_stack", plain),
            patch.object(op, "sharded_vouched_stack", vouched),
            patch.object(
                op, "build_stack_op", functools.partial(op.build_stack_op, mesh=mesh)
            ),
            patch.dict(sys.modules, {"sglang_tpu.pallas_jax_op": exporter}),
            patch.object(hook, "unsupported_reason", return_value=None),
            patch.object(hook, "_world_size", return_value=_DEVICES),
            patch.dict(hook._OPS, clear=True),
            patch.object(hook.H3MegakernelStack, "forward", forward),
            mk._flags(vouch=vouch, rows=256, structured=False, shard=False),
            _image_padding(),
        ):
            stack.enter_context(patcher)
        assert hook.enable(model)
        (mk_stack,) = model.blocks
        embedding = _embedding(text_len, arch.text_dim, vision)
        branch = denoising._image_branch_inputs(
            embedding,
            [{"kind": "image", "latent_h": h, "latent_w": w} for h, w in refs],
            latent_h,
            latent_w,
        )
        n_cond = int((~branch.packed["update_mask"]).sum())
        generator = torch.Generator().manual_seed(7)
        rows = torch.randn(
            branch.packed["img_pos"].numel(),
            MINIMAX_H3_VIDEO_ROW_WIDTH,
            generator=generator,
        )
        mk_stack.begin_request(case)
        out = minimax_h3_image_denoise_loop(
            model=model,
            positive=PackedBranchInputs(
                packed=branch.packed,
                text_embeddings=branch.text_embeddings,
                token_tags=branch.token_tags,
            ),
            initial_video_rows=rows,
            keyframe_cond_rows=rows[:n_cond],
            sigmas=_SIGMAS,
            device=torch.device("cpu"),
        )
        tally = mk_stack.end_request()
        names = sorted({call["name"] for call in calls})
        seq_len = int(branch.packed["seq_len"])
        used = int(branch.packed["cu_seqlens"][1])

        kernel, floor, update, timesteps = [], [], [], []
        for request, call in zip(seen, calls):
            truth, served = _block_truth(originals, request, arch, used)
            kernel.append(mk._rel(call["rows"][:used], truth))
            floor.append(mk._rel(served, truth))
            update.append(mk._rel(request["hidden"][:used].float().numpy(), truth))
            timesteps.append(int(request["adaln_input"].shape[0]))

        def bug_error(bug):
            """The last step's op call with one operand broken."""
            tensors = list(calls[-1]["tensors"])
            lane = tensors[1].float().argmax(-1)
            if bug == "timestep_rows":
                # Every token reads its modality's row of the first timestep.
                tensors[1] = pack.table_onehot(lane % 3)
            elif bug == "modality_rows":
                # Every token reads the next modality's row of its timestep.
                tensors[1] = pack.table_onehot(lane - lane % 3 + (lane + 1) % 3)
            elif bug == "rope":
                tensors[3] = -tensors[3]
            got = calls[-1]["run"](tensors)
            truth, _ = _block_truth(originals, seen[-1], arch, used)
            return mk._rel(got[:used], truth)

        bug_errors = {bug: bug_error(bug) for bug in bugs}
    return {
        "names": names,
        "seq_len": seq_len,
        "used": used,
        "steps": len(seen),
        "calls": len(calls),
        "timesteps": timesteps,
        "tally": None if tally is None else list(tally),
        "finite": bool(torch.isfinite(out).all()),
        "kernel": kernel,
        "floor": floor,
        "update": update,
        "bugs": bug_errors,
    }


@mk._needs(mk._HAS_JAX, "JAX")
class TestImageRequestsThroughTheKernel(CustomTestCase):
    def _check(self, errors, case, vouched):
        steps = len(_SIGMAS) - 1
        self.assertEqual(errors["seq_len"], _DEVICES * 256)
        self.assertEqual(errors["steps"], steps)
        self.assertEqual(errors["calls"], steps)
        suffix = "_vouch" if vouched else ""
        self.assertEqual(
            errors["names"], [f"sglang_tpu_pallas::minimax_h3_stack_sp2_L2{suffix}"]
        )
        # t2i: one timestep a step; edit: the target's and the references'.
        self.assertEqual(errors["timesteps"], [2 if case == "edit" else 1] * steps)
        self.assertTrue(errors["finite"])
        for step in range(steps):
            self.assertGreater(errors["update"][step], 0.3, step)
            self.assertLess(
                errors["kernel"][step], mk._FLOOR_RATIO * errors["floor"][step], step
            )

    def test_t2i_matches_sglang_blocks(self):
        # The generic walk an image server runs (no static structure, the
        # padded_rows rule), 269 live rows of 512 on 2 devices.
        errors = _run_errors(["--image-errors", "t2i", "0", ""])
        self._check(errors, "t2i", vouched=False)
        self.assertEqual(errors["used"], 269)
        self.assertIsNone(errors["tally"])

    def test_edit_matches_sglang_blocks_and_sees_layout_bugs(self):
        # An edit (text with visual-tagged rows, a reference at the condition
        # timestep) through the vouched op; planted bugs in each token's AdaLN
        # row (its timestep, its modality) and in RoPE are far over the floor.
        errors = _run_errors(
            ["--image-errors", "edit", "1", "timestep_rows,modality_rows,rope"]
        )
        self._check(errors, "edit", vouched=True)
        self.assertEqual(errors["used"], 298)
        self.assertEqual(errors["tally"][0], 0)
        floor = errors["floor"][-1]
        self.assertEqual(
            sorted(errors["bugs"]), ["modality_rows", "rope", "timestep_rows"]
        )
        for bug, error in errors["bugs"].items():
            self.assertGreater(error, mk._BUG_RATIO * floor, bug)


# ----------------------------------------------------------- tpu7x compile

# Every image tier's rows a device at Ulysses 8, both columns of _TIERS.
_IMAGE_ROWS = (640, 768, 896, 1152, 1536, 2304, 2560, 2688)


def _compile_for_tpu7x(config, rows: int, vouched: bool = False, tiling=None):
    """The op's program at ``rows`` a device on 8 tpu7x devices (one 2x2x1
    host), compiled by libtpu's compile-only client: Mosaic lowers the kernel
    and refuses scoped VMEM over the tiling's limit."""
    import jax
    from jax.experimental import topologies
    from jax.sharding import Mesh, NamedSharding
    from jax.sharding import PartitionSpec as P

    from sglang_tpu import pallas_export
    from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

    devices = 8
    mesh = Mesh(
        np.asarray(topologies.get_topology_desc("tpu7x:2x2x1", "tpu").devices).reshape(
            devices
        ),
        ("sp",),
    )
    options = {"vouch_margin": hook.VOUCH_MARGIN if vouched else None}
    if tiling is not None:
        options["tiling"] = tiling
    captured = mk._capture_op(config, devices, mesh, **options)
    in_specs, out_specs = (
        op.vouched_partition_specs() if vouched else op.partition_specs()
    )
    args = mk._meta_operands(config, rows, 40)
    if vouched:
        heads = torch.empty((config.layers, config.heads), dtype=torch.int32)
        args[6:6] = [heads, torch.empty(2, dtype=torch.int32)]
    dtypes = {_BF16: jax.numpy.bfloat16, torch.int32: jax.numpy.int32}
    placeholders = [
        jax.ShapeDtypeStruct(
            (tensor.shape[0] * (devices if spec == P("sp") else 1), *tensor.shape[1:]),
            dtypes[tensor.dtype],
            sharding=NamedSharding(mesh, spec),
        )
        for tensor, spec in zip(args, in_specs)
    ]
    outs = (
        tuple(NamedSharding(mesh, spec) for spec in out_specs)
        if vouched
        else NamedSharding(mesh, out_specs)
    )
    jitted = jax.jit(captured["function"], keep_unused=True, out_shardings=outs)
    with (
        patch.object(pallas_export, "get_torch_tpu_device_kind", return_value="TPU v7"),
        pallas_export.tpu_info_for_cpu_export(),
    ):
        return jitted.lower(*placeholders).compile()


@mk._needs(mk._HAS_LIBTPU, "libtpu's compile-only tpu7x topology")
class TestImageRowsCompileForTpu7x(CustomTestCase):
    def test_every_image_tier_compiles(self):
        # The op an image server registers (no static structure), plain at
        # every tier's rows and vouched at the 2K and 4K tiers' default rows:
        # each fits tpu7x's 64 MiB of scoped VMEM.
        config = pack.config_from_arch(MiniMaxH3DiTArchConfig(), 50, 8)
        for rows, vouched in [(rows, False) for rows in _IMAGE_ROWS] + [
            (640, True),
            (2304, True),
        ]:
            with self.subTest(rows=rows, vouched=vouched):
                compiled = _compile_for_tpu7x(config, rows, vouched)
                stats = compiled.memory_analysis()
                # The packed weights: 50 blocks of bf16 projections a device.
                self.assertGreater(stats.argument_size_in_bytes, 38 * 10**9)

    def test_a_tiling_over_vmem_fails_to_compile(self):
        # Negative control: the compile above is the VMEM check. 1,024-row
        # phase tiles with 48 staging slots need 72 MiB of scoped VMEM.
        from sglang_tpu.multimodal_gen.minimax_h3.megakernel import op

        config = pack.config_from_arch(MiniMaxH3DiTArchConfig(), 50, 8)
        tiling = dataclasses.replace(
            op.STACK_TILING, qkv_rows=1024, mlp_rows=1024, stage_slots=48
        )
        with self.assertRaisesRegex(Exception, "RESOURCE_EXHAUSTED.*vmem"):
            _compile_for_tpu7x(config, 1024, tiling=tiling)


def setUpModule():
    mk.setUpModule()


def tearDownModule():
    mk.tearDownModule()


if __name__ == "__main__":
    if sys.argv[1:2] == ["--image-errors"]:
        bugs = [bug for bug in sys.argv[4].split(",") if bug]
        mk.setUpModule()
        print(json.dumps(_image_errors(sys.argv[2], sys.argv[3] == "1", bugs)))
    else:
        unittest.main()
