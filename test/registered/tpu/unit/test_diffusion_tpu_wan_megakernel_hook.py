# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the Wan2.2 megakernel hook (sglang_tpu.multimodal_gen.wan.megakernel.hook).

Against sglang's own Wan model (a tiny one on CPU with the TPU platform's ops,
from test_diffusion_tpu_wan_megakernel): the RoPE rows, the head and the whole
forward with the kernel in interpret mode. Then the support check through the
real server arguments, enable, the HookRegistry hooks and the worker's check,
the per-request state (text K/V, op-call log, step constants, row embedding)
and the refusal of frame-sharded latents. Skipped where JAX is unavailable,
except in CI, where a missing JAX fails the file.
"""

import collections
import contextlib
import copy
import functools
import importlib
import os
import sys
import types
import unittest
import unittest.mock

# Host-CPU tests: in the TPU image the diffusion platform and JAX would
# otherwise select the TPU.
os.environ.setdefault("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci

register_tpu_ci(
    est_time=45,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "diffusion"],
)

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir, os.pardir)
)
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

try:
    import jax  # noqa: F401
except ImportError:  # pragma: no cover - outside the TPU image
    if is_in_ci():
        raise
    jax = None
_HAS_JAX = jax is not None
if _HAS_JAX:  # the megakernel package and the kernel tests' helpers must import
    import jax.numpy as jnp
    import numpy as np
    import test_diffusion_tpu_wan_megakernel as kt
    import torch
    from jax.experimental.pallas import tpu as pltpu

    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )
    from sglang.multimodal_gen.runtime.platforms.plugins import HookRegistry
    from sglang_tpu.envs import envs
    from sglang_tpu.multimodal_gen import hooks
    from sglang_tpu.multimodal_gen.wan.megakernel import hook, pack
    from sglang_tpu.multimodal_gen.wan.megakernel import reference as ref
    from sglang_tpu.multimodal_gen.wan.megakernel.tiling import Tiling, for_tokens

_SKIP = "Requires JAX"
patch = unittest.mock.patch


def _batch(request_id="r", steps=40, warmup=False, cfg=False):
    """A request as the forward context hands it to the DiT."""
    return types.SimpleNamespace(
        request_id=request_id,
        timesteps=torch.zeros(steps),
        is_warmup=warmup,
        do_classifier_free_guidance=cfg,
        did_sp_shard_latents=False,
        enable_sequence_shard=False,
        enable_teacache=False,
        enable_spectrum=False,
        extra={},
    )


@contextlib.contextmanager
def _ranks(sp=1, rank=0, cfg_ranks=1, ring=1, tp=1, world=None):
    """A ``cfg_ranks`` x Ulysses ``sp`` world as the hook reads it (one process)."""
    from sglang.multimodal_gen.runtime.distributed import parallel_state as ps

    with contextlib.ExitStack() as stack:
        for name, value in (
            ("get_classifier_free_guidance_world_size", lambda: cfg_ranks),
            ("get_ring_ctx", lambda: (ring, 0)),
            ("get_tp_world_size", lambda: tp),
            ("get_ulysses_ctx", lambda: (sp, rank)),
            ("get_world_size", lambda: world or cfg_ranks * sp),
        ):
            stack.enter_context(patch.object(ps, name, value))
        stack.enter_context(patch.object(hook, "_gather", lambda value: [value]))
        yield


@contextlib.contextmanager
def _tpu(kind="TPU7x", tpu=True):
    """The TPU platform (``tpu``) on ``kind`` hardware, as the support check
    reads them."""
    from sglang.multimodal_gen.runtime.platforms import current_platform

    with (
        patch.object(current_platform, "is_tpu", lambda: tpu),
        patch.object(current_platform, "is_cpu", lambda: not tpu),
        patch("sglang_tpu.pallas_export.get_pallas_tpu_device_kind", lambda: kind),
    ):
        yield


def _interpret_op(config, tiling):
    """``op.build_stack_op``'s op on one device: ``op.local_stack`` (its argument
    order and weight binding) with the kernel in interpret mode."""
    from sglang_tpu.multimodal_gen.wan.megakernel import op as stack_op

    interpreted = functools.partial(
        kt.mk.stack, interpret=pltpu.InterpretParams(detect_races=True)
    )

    def op(*args):
        with kt._semaphores_checked(), patch.object(kt.mk, "stack", interpreted):
            got = stack_op.local_stack(
                *(kt.to_jax(a) for a in args), cfg=config, tiling=tiling, sp=1
            )
            got = np.asarray(got.astype(jnp.float32))
        assert not kt._races_found()
        return torch.from_numpy(got).to(torch.bfloat16)

    return op


# 512-row tiles: the fewest rows ``for_tokens`` takes for the tiny cases.
_SMALL = dict(qkv_rows=512, mlp_rows=512, cols=256, down_cols=256)


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestRopeAndHead(CustomTestCase):
    """The hook's RoPE rows and head against the kernel's tables and sglang's own
    ``WanTransformer3DModel._unpatchify``."""

    @classmethod
    def setUpClass(cls):
        stack = contextlib.ExitStack()
        cls.addClassCleanup(stack.close)
        stack.enter_context(kt.sglang_on_cpu())
        cls.model = kt.tiny_wan(layers=1)

    def test_rope_rows_are_the_kernels_tables(self):
        """sglang's rotary tables, as ``_rope_rows`` lays them out for a rank's
        padded rows, are ``reference.rope_tables`` of the kernel's angles (every
        rank of 1, 2 and 4, padding rows rotating by nothing)."""
        cfg = pack.config_from_model(self.model)
        for f, h, w in ((3, 4, 6), (2, 5, 7)):
            tokens = f * h * w
            for sp in (1, 2, 4):
                rows = -(-tokens // sp) + 3
                cos_all, sin_all = ref.rope_tables(
                    ref.rope_angles(f, h, w, cfg), rows * sp
                )
                for rank in range(sp):
                    cos, sin = hook._rope_rows(
                        self.model, f, h, w, rows, rank, "cpu", None
                    )
                    with self.subTest(grid=(f, h, w), sp=sp, rank=rank):
                        want = slice(rank * rows, (rank + 1) * rows)
                        np.testing.assert_allclose(
                            cos.numpy(), cos_all[want], atol=2e-6
                        )
                        np.testing.assert_allclose(
                            sin.numpy(), sin_all[want], atol=2e-6
                        )

    def test_rope_rows_kept_for_the_request(self):
        """The rows a request computes are kept in its loop state (both experts
        read them), and only there."""
        loop = {}
        first = hook._rope_rows(self.model, 3, 4, 6, 80, 0, "cpu", loop)
        self.assertIs(hook._rope_rows(self.model, 3, 4, 6, 80, 0, "cpu", loop), first)
        self.assertEqual(list(loop["rope"]), [(3, 4, 6, 80, 0, "cpu")])
        self.assertIsNot(
            hook._rope_rows(self.model, 3, 4, 6, 80, 0, "cpu", None), first
        )

    def test_head_is_unpatchify(self):
        """The head on a rank's kernel rows (padding rows included) is sglang's
        output norm, projection and unpatchify of the real rows."""
        g = torch.Generator().manual_seed(3)
        grid, tokens = (3, 4, 6), 72
        out = torch.randn(80, self.model.hidden_size, generator=g).to(torch.bfloat16)
        temb = torch.randn(1, self.model.hidden_size, generator=g).to(torch.bfloat16)
        with torch.no_grad():
            got = hook._head(self.model, out, temb, grid, tokens)
            want = self.model._unpatchify(out[None, :tokens], temb, grid)
        self.assertEqual(got.shape, (1, self.model.out_channels, 3, 8, 12))
        torch.testing.assert_close(got, want, rtol=0, atol=0)


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestForwardAgainstSglang(CustomTestCase):
    """A tiny real Wan model: its torch forward, then the same model packed by
    ``enable`` and run by the hook's forward with the kernel in interpret mode.
    The yardstick is the rounding floor (the torch forward in bf16 against the
    same model in f32)."""

    @classmethod
    def setUpClass(cls):
        stack = contextlib.ExitStack()
        cls.addClassCleanup(stack.close)
        stack.enter_context(kt.sglang_on_cpu())
        model = kt.tiny_wan()
        inputs = kt.wan_inputs(model)
        served, _ = kt.run_wan(model, *inputs)
        truth, _ = kt.run_wan(
            copy.deepcopy(model).float(),
            *(t.float() if t.dtype == torch.bfloat16 else t for t in inputs),
        )
        cls.truth = truth.float().numpy().ravel()
        cls.floor = kt._rel(served.float().numpy().ravel(), cls.truth, cls.truth.size)
        tiles = []

        def op_for(config, cfg_ranks, sp, tiling):
            tiles.append(tiling)
            return _interpret_op(config, tiling)

        stack.enter_context(_ranks())
        for name, value in (
            ("unsupported_reason", lambda model: None),
            ("_check_op_machinery", lambda cfg_ranks, sp: None),
            ("_tiling", lambda: Tiling(**_SMALL)),
            ("_op_for", op_for),
        ):
            stack.enter_context(patch.object(hook, name, value))
        assert hook.enable(model)
        with set_forward_context(0, None, _batch()), torch.no_grad():
            got = hook.run_forward(None, model, *inputs)
        cls.got = got.float().numpy().ravel()
        cls.tiles = tiles

    def test_forward_is_sglangs_forward(self):
        """The hook's forward is sglang's within the rounding floor (an error in
        its embeddings, RoPE rows or head moves it far past)."""
        self.assertEqual(len(self.tiles), 1)
        self.assertTrue(np.isfinite(self.got).all())
        err = kt._rel(self.got, self.truth, self.truth.size)
        self.assertLess(err, 1.5 * self.floor, (err, self.floor))


# Four heads (hidden 512): the default tiling's 512-column weight tiles fit.
_FOUR_HEADS = dict(heads=4, ffn=1024)


def _meta_model():
    """A tiny Wan model on the meta device: what the support check reads
    (classes, configs, parameter shapes, dtypes and devices), no values."""
    return kt.tiny_wan(**_FOUR_HEADS).to("meta")


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestSupportCheck(CustomTestCase):
    """``unsupported_reason`` through the real server arguments: each condition
    alone refuses with its reason, before anything is packed."""

    def setUp(self):
        self.server_args = self.enterContext(kt.sglang_on_cpu())

    def reason(
        self, model=None, ranks=None, tpu=None, args=None, env=None, cache_dit=False
    ):
        model = model if model is not None else _meta_model()
        with contextlib.ExitStack() as stack:
            stack.enter_context(_ranks(**(ranks or {})))
            stack.enter_context(_tpu(**(tpu or {})))
            stack.enter_context(
                patch("sglang.multimodal_gen.envs.SGLANG_CACHE_DIT_ENABLED", cache_dit)
            )
            for name, value in (args or {}).items():
                stack.enter_context(patch.object(self.server_args, name, value))
            for field, value in (env or {}).items():
                stack.enter_context(getattr(envs, field).override(value))
            return hook.unsupported_reason(model)

    def test_each_refusal(self):
        from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

        self.assertIsNone(self.reason())
        self.assertIsNone(self.reason(ranks=dict(cfg_ranks=2)))
        self.assertIsNone(
            self.reason(args=dict(enable_torch_compile=True, regional_compile=True))
        )

        def model(edit):
            m = _meta_model()
            edit(m)
            return m

        def setattrs(obj, **values):
            for name, value in values.items():
                setattr(obj, name, value)

        def subclass(block):
            block.__class__ = type("Subclass", (type(block),), {})

        def fp32(linear):
            linear.weight.data = linear.weight.float()

        def offline_qk_rotation(m):
            m.blocks[0].use_offline_qk_rotation = True

        sparse = next(b for b in AttentionBackendEnum if b.is_sparse)
        cases = (
            ("not a TPU platform", dict(tpu=dict(tpu=False))),
            ("needs ring degree 1 and TP 1", dict(ranks=dict(ring=2))),
            ("needs ring degree 1 and TP 1", dict(ranks=dict(tp=2))),
            ("whole world", dict(ranks=dict(world=4))),
            (
                "image cross-attention",
                dict(model=model(lambda m: setattrs(m.config, image_dim=1280))),
            ),
            (
                "image cross-attention",
                dict(model=model(lambda m: setattrs(m.config, added_kv_proj_dim=1))),
            ),
            (
                "sla self-attention",
                dict(model=model(lambda m: setattrs(m.config, attention_type="sla"))),
            ),
            (
                "patch size",
                dict(model=model(lambda m: setattrs(m, patch_size=(1, 1, 1)))),
            ),
            ("--use-fsdp-inference", dict(args=dict(use_fsdp_inference=True))),
            ("--dit-cpu-offload", dict(args=dict(dit_cpu_offload=True))),
            ("--dit-layerwise-offload", dict(args=dict(dit_layerwise_offload=True))),
            ("not resident", dict(args=dict(layerwise_offload_components=["dit"]))),
            ("LoRA", dict(args=dict(lora_path="/adapter"))),
            ("Cache-DiT on every request", dict(cache_dit=True)),
            ("whole-model torch.compile", dict(args=dict(enable_torch_compile=True))),
            (
                "unsupported block Subclass",
                dict(model=model(lambda m: subclass(m.blocks[0]))),
            ),
            ("block WanTransformerBlock", dict(model=model(offline_qk_rotation))),
            (
                "sparse self-attention",
                dict(
                    model=model(lambda m: setattrs(m.blocks[1].attn1, backend=sparse))
                ),
            ),
            (
                "projections are not plain bf16",
                dict(model=model(lambda m: fp32(m.blocks[1].ffn.fc_in))),
            ),
            ("4 heads do not split over Ulysses 3", dict(ranks=dict(sp=3))),
            ("2 heads or more a device", dict(ranks=dict(sp=4))),
            ("built for TPU7x, not TPU v6 lite", dict(tpu=dict(kind="TPU v6 lite"))),
            (
                "q/k norm rms_norm",
                dict(model=model(lambda m: setattrs(m.config, qk_norm="rms_norm"))),
            ),
            (
                "up_chunks needs pipelined_epilogues",
                dict(env=dict(SGLANG_TPU_OPT_WAN_MEGAKERNEL_UP_ROW_CHUNKS=8)),
            ),
        )
        for want, case in cases:
            with self.subTest(
                want, **{k: str(v) for k, v in case.items() if k != "model"}
            ):
                got = self.reason(**case)
                self.assertIsNotNone(got)
                self.assertIn(want, got)
        with patch.object(
            self.server_args.pipeline_config, "expand_timesteps", True, create=True
        ):
            self.assertIn("per-token timesteps", self.reason())


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestEnable(CustomTestCase):
    """``enable``: a refusal on any rank, a failing check or failing op machinery
    keeps the blocks for torch; otherwise it packs, and a failed packing raises."""

    def setUp(self):
        self.enterContext(kt.sglang_on_cpu())
        self.enterContext(_ranks())
        self.model = kt.tiny_wan(**_FOUR_HEADS)

    def projections(self):
        return [m.weight for b in self.model.blocks for m in hook._projections(b)]

    def test_refusal_or_failing_check_keeps_the_blocks(self):
        before = [w.clone() for w in self.projections()]

        def fail(*args):
            raise RuntimeError("no")

        for name, value in (
            ("unsupported_reason", lambda model: "a reason"),
            ("unsupported_reason", fail),
            ("_check_op_machinery", fail),
            ("_gather", lambda value: [value, "no TPU"]),  # another rank's reason
        ):
            with self.subTest(name), contextlib.ExitStack() as stack:
                for other in {"unsupported_reason", "_check_op_machinery"} - {name}:
                    stack.enter_context(patch.object(hook, other, lambda *a: None))
                stack.enter_context(patch.object(hook, name, value))
                with self.assertLogs(hook.logger, "WARNING") as logs:
                    self.assertFalse(hook.enable(self.model))
                self.assertIn("Wan megakernel off", logs.output[-1])
                self.assertIsNone(self.model.__dict__[hook._STATE])
                for w, b in zip(self.projections(), before):
                    self.assertTrue(torch.equal(w, b))

    def test_packs_and_logs_the_options(self):
        with contextlib.ExitStack() as stack:
            stack.enter_context(
                patch.object(hook, "unsupported_reason", lambda m: None)
            )
            stack.enter_context(
                patch.object(hook, "_check_op_machinery", lambda c, s: None)
            )
            for field, value in (
                ("SGLANG_TPU_OPT_WAN_MEGAKERNEL_PIPELINED_EPILOGUES", True),
                ("SGLANG_TPU_OPT_WAN_MEGAKERNEL_UP_ROW_CHUNKS", 8),
                ("SGLANG_TPU_OPT_WAN_MEGAKERNEL_SKIP_BOUNDS_CHECKS", True),
                ("SGLANG_TPU_OPT_WAN_MEGAKERNEL_MASK_SCORES", True),
            ):
                stack.enter_context(getattr(envs, field).override(value))
            for name in ("modulation_tables", "pack_blocks"):  # every rank told
                failing = patch.object(pack, name, side_effect=RuntimeError("no"))
                with failing, self.assertRaisesRegex(RuntimeError, "packing failed"):
                    hook.enable(kt.tiny_wan(**_FOUR_HEADS))
            with self.assertLogs(hook.logger, "INFO") as logs:
                self.assertTrue(hook.enable(self.model))
        self.assertIn("Wan megakernel on: 2 blocks, CFG 1 x Ulysses 1", logs.output[-1])
        self.assertIn("layout _pe_nb_ms_up8.", logs.output[-1])
        self.assertTrue(all(w.numel() == 0 for w in self.projections()))
        state = self.model.__dict__[hook._STATE]
        self.assertEqual(state.tiling.up_chunks, 8)
        self.assertEqual(tuple(state.weights), pack.WEIGHT_ORDER)


@contextlib.contextmanager
def _hooked(loop_stage=None):
    """The hooks as the plugin entry point registers them and the HookRegistry
    applies them; every target and the registry restored after.
    ``loop_stage`` stands in for ``DenoisingStage._maybe_enable_cache_dit``."""
    from sglang.multimodal_gen.runtime.models.dits import wanvideo
    from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import LoRAPipeline
    from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
        DenoisingStage,
    )

    cls = wanvideo.WanTransformer3DModel
    names = (
        "post_load_weights",
        "forward",
        "validate_weight_update_source",
        "validate_lora_layers",
    )
    cache_dit = loop_stage or DenoisingStage._maybe_enable_cache_dit
    with (
        patch.multiple(cls, **{name: getattr(cls, name) for name in names}),
        patch.object(
            LoRAPipeline,
            "_reject_lora_on_packed_weights",
            LoRAPipeline._reject_lora_on_packed_weights,
        ),
        patch.object(DenoisingStage, "_maybe_enable_cache_dit", cache_dit),
        patch.object(HookRegistry, "_hooks", collections.defaultdict(list)),
        patch.object(HookRegistry, "_patched", set()),
    ):
        with envs.SGLANG_TPU_ENABLE_WAN_MEGAKERNEL.override(True):
            hooks.register()
        HookRegistry.apply_hooks()
        hooks.require_wan_megakernel_hooks()
        yield cls


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestHooks(CustomTestCase):
    """The plugin entry point, the HookRegistry hooks and the worker's check."""

    def test_entry_point_registers_the_hooks_when_enabled(self):
        # Without the option nothing registers; with it, registering and applying
        # every hook imports no megakernel module (a hook does, when it first runs).
        import tomllib

        with open(os.path.join(_REPO_ROOT, "pyproject.toml"), "rb") as f:
            entry_points = tomllib.load(f)["project"]["entry-points"]
        self.assertEqual(
            entry_points["sglang.multimodal_gen.plugins"],
            {"tpu_oot_hooks": "sglang_tpu.multimodal_gen.hooks:register"},
        )
        with (
            patch.object(HookRegistry, "_hooks", collections.defaultdict(list)),
            envs.SGLANG_TPU_ENABLE_WAN_MEGAKERNEL.override(False),
        ):
            hooks.register()
            self.assertEqual(dict(HookRegistry._hooks), {})
        megakernel = ("sglang_tpu.multimodal_gen.wan.megakernel", hook.__name__)
        with patch.dict(sys.modules, dict.fromkeys(megakernel)), _hooked():
            self.assertEqual(
                sorted(HookRegistry._patched),
                sorted(t for t, _, _ in hooks.WAN_MEGAKERNEL_HOOKS),
            )
        for _, name, _ in hooks.WAN_MEGAKERNEL_HOOKS:
            self.assertTrue(callable(getattr(hook, name)), name)

    def test_load_and_forward_route_through_the_kernel(self):
        # AFTER post_load_weights: enable. AROUND forward: the kernel's forward
        # once packed, sglang's forward before.
        from sglang.multimodal_gen.runtime.models.dits import wanvideo

        cls = wanvideo.WanTransformer3DModel
        torch_forward = unittest.mock.Mock(return_value="torch")
        model = types.SimpleNamespace()
        with (
            patch.object(cls, "post_load_weights", lambda self: None),
            patch.object(cls, "forward", torch_forward),
            _hooked(),
            patch.object(hook, "enable") as enable,
            patch.object(hook, "forward", return_value="kernel") as forward,
        ):
            self.assertIsNone(cls.post_load_weights(model))
            enable.assert_called_once_with(model)
            self.assertEqual(cls.forward(model, 1, k=2), "torch")
            torch_forward.assert_called_once_with(model, 1, k=2)
            model.__dict__[hook._STATE] = object()
            self.assertEqual(cls.forward(model, 1, k=2), "kernel")
            forward.assert_called_once_with(model, 1, k=2)
            self.assertEqual(torch_forward.call_count, 1)

    def test_packed_models_refuse_updates_lora_and_step_caching(self):
        from sglang.multimodal_gen.runtime.pipelines_core.lora.pipeline import (
            LoRAPipeline,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
            DenoisingStage,
        )

        cache_dit = unittest.mock.Mock(return_value=None)
        with kt.sglang_on_cpu():
            model = kt.tiny_wan(layers=1)
        stage = types.SimpleNamespace(
            transformer=model,
            transformer_2=None,
            _cache_dit_requested_for_batch=lambda batch: batch.cache_dit,
        )
        pipeline = types.SimpleNamespace(modules={"transformer": model})
        reject = unittest.mock.Mock(return_value=None)
        with (
            patch.object(LoRAPipeline, "_reject_lora_on_packed_weights", reject),
            _hooked(loop_stage=cache_dit) as cls,
        ):
            for packed in (False, True):
                if packed:
                    model.__dict__[hook._STATE] = object()
                with self.subTest(packed=packed):
                    calls = (
                        lambda: cls.validate_weight_update_source(
                            model, weights_path=None
                        ),
                        lambda: cls.validate_lora_layers(model, ["blocks.0.to_q"]),
                        lambda: LoRAPipeline._reject_lora_on_packed_weights(pipeline),
                    )
                    for call in calls:
                        if packed:
                            self.assertRaisesRegex(ValueError, "packed", call)
                        else:
                            self.assertIsNone(call())
                    for caching in (None, "Cache-DiT", "Spectrum", "TeaCache"):
                        request = types.SimpleNamespace(
                            cache_dit=caching == "Cache-DiT",
                            enable_spectrum=caching == "Spectrum",
                            enable_teacache=caching == "TeaCache",
                        )
                        call = functools.partial(
                            DenoisingStage._maybe_enable_cache_dit, stage, 40, request
                        )
                        if packed and caching:
                            self.assertRaisesRegex(ValueError, caching, call)
                        else:
                            self.assertIsNone(call())
        self.assertEqual(reject.call_count, 1)  # the unpacked call reached sglang
        self.assertEqual(cache_dit.call_count, 5)  # all but the refused requests

    def test_enable_flag_stays_out_of_the_compile_cache_key(self):
        """Flipping the kernel's enable keeps every persisted torch.compile
        executable: the kernel-inputs digest is unchanged (a layout option,
        carried by the op name, still changes it)."""
        from sglang_tpu import compile_cache

        with (
            patch.object(compile_cache, "_distribution_version", lambda name: "0"),
            patch.object(compile_cache, "_tpu_pci_device_ids", return_value=["0x0076"]),
        ):
            base = compile_cache.tpu_kernel_inputs_digest()
            with envs.SGLANG_TPU_ENABLE_WAN_MEGAKERNEL.override(True):
                self.assertEqual(compile_cache.tpu_kernel_inputs_digest(), base)
            with envs.SGLANG_TPU_OPT_WAN_MEGAKERNEL_MASK_SCORES.override(True):
                self.assertNotEqual(compile_cache.tpu_kernel_inputs_digest(), base)

    def test_worker_requires_the_hooks_when_enabled(self):
        import ast
        import inspect

        from sglang_tpu import patches
        from sglang_tpu.multimodal_gen import worker

        # Stub every install the worker makes, found from its own source: a real
        # one patches sglang for the rest of the process.
        tree = ast.parse(inspect.getsource(worker.install_runtime_patches))
        imported = {
            alias.asname or alias.name: f"{node.module}.{alias.name}"
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom)
            for alias in node.names
        }
        installs = [
            imported[node.value.id]
            for node in ast.walk(tree)
            if isinstance(node, ast.Attribute) and node.attr == "install"
        ]
        self.assertIn("sglang_tpu.multimodal_gen.rope", installs)

        def install(wan_on: bool) -> None:
            with contextlib.ExitStack() as stack:
                stack.enter_context(patch.object(patches, "_register_aten_fallbacks"))
                stack.enter_context(patch.object(torch, "set_float32_matmul_precision"))
                for name in installs:
                    module = importlib.import_module(name)
                    stack.enter_context(patch.object(module, "install"))
                stack.enter_context(
                    envs.SGLANG_TPU_ENABLE_WAN_MEGAKERNEL.override(wan_on)
                )
                worker.install_runtime_patches()

        install(False)
        # Enabled without the plugin's hooks: no silent fallback to torch.
        with (
            patch.object(HookRegistry, "_patched", set()),
            self.assertRaisesRegex(RuntimeError, "tpu_oot_hooks"),
        ):
            install(True)
        with _hooked():
            install(True)


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestCrossKv(CustomTestCase):
    """hook._cross_kv: the text side of cross-attention, kept for the request in
    its loop state."""

    def setUp(self):
        self.calls = []

        def text_embedder(t):
            self.calls.append(t.shape)
            return t

        self.models = [
            types.SimpleNamespace(
                condition_embedder=types.SimpleNamespace(text_embedder=text_embedder)
            )
            for _ in range(2)
        ]
        self.state = types.SimpleNamespace(config=None, tiling=Tiling())
        cross_kv = patch.object(
            pack, "cross_kv", lambda m, ctx: (ctx.float().sum(), ctx.shape)
        )
        cross_keys = patch.object(pack, "cross_keys", lambda k2, v2, c: (c, None))
        for p in (cross_kv, cross_keys):
            p.start()
            self.addCleanup(p.stop)

    def kv(self, text, loop, model=0, b=0, batch=1):
        return hook._cross_kv(self.models[model], self.state, text, b, batch, loop)

    def test_kept_for_the_same_tensor(self):
        loop, pos, neg = {}, torch.ones(1, 4, 8), torch.zeros(1, 4, 8)
        for _ in range(3):  # one rank serving both CFG branches, step after step
            self.assertEqual(float(self.kv(pos, loop)[0]), 32.0)
            self.assertEqual(float(self.kv(neg, loop)[0]), 0.0)
        self.assertEqual(len(self.calls), 2)
        self.assertEqual(self.kv(pos, loop)[2:], ((64, 128, 256), None))
        # The entry holds its tensor: an equal new one is another tensor.
        self.assertEqual(float(self.kv(torch.ones(1, 4, 8), loop)[0]), 32.0)
        self.assertEqual(len(self.calls), 3)

    def test_samples_models_and_requests(self):
        loop, text = {}, torch.arange(16.0).reshape(2, 1, 8)
        self.assertEqual(
            [float(self.kv(text, loop, b=b, batch=2)[0]) for b in range(2)],
            [28.0, 92.0],
        )
        self.kv(text, loop, b=1, batch=2)
        self.assertEqual(len(self.calls), 2)
        # The second expert's first entry drops the first expert's.
        self.kv(text, loop, model=1, b=0, batch=2)
        self.assertEqual({k[0] for k in loop["text_kv"]}, {id(self.models[1])})
        self.kv(text, {}, b=1, batch=2)  # another request: its own state
        self.assertEqual(len(self.calls), 4)
        self.kv(text, None)
        self.kv(text, None)  # no request: nothing kept
        self.assertEqual(len(self.calls), 6)


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestOpCallLog(CustomTestCase):
    """hook._count_op_call: one log line a request and rank once every step ran
    the kernel, counted in the request's loop state."""

    def calls(self, ctx, n, batch=1, cfg_ranks=2):
        loop = hook._loop_state(ctx)
        with self.assertLogs(hook.logger, level="INFO") as cm:
            hook.logger.info("start")
            for _ in range(n):
                hook._count_op_call(ctx, batch, cfg_ranks, loop)
        return [
            r.getMessage() for r in cm.records if "block-stack op" in r.getMessage()
        ]

    def test_warmup_then_request(self):
        warmup, request = _batch("w", steps=2, warmup=True), _batch("r", steps=40)
        self.assertEqual(
            self.calls(warmup, 2),
            ["Wan megakernel: request w ran the block-stack op 2 times (warmup)"],
        )
        self.assertEqual(self.calls(request, 39), [])
        self.assertEqual(
            self.calls(request, 1),
            ["Wan megakernel: request r ran the block-stack op 40 times"],
        )

    def test_samples_and_serial_cfg(self):
        # Two samples a forward; without CFG parallelism one rank runs both branches.
        self.assertEqual(
            self.calls(_batch("b", steps=3), 6, batch=2),
            ["Wan megakernel: request b ran the block-stack op 6 times"],
        )
        serial = _batch("s", steps=3, cfg=True)
        self.assertEqual(self.calls(serial, 5, cfg_ranks=1), [])
        self.assertEqual(
            self.calls(serial, 1, cfg_ranks=1),
            ["Wan megakernel: request s ran the block-stack op 6 times"],
        )


class _ForwardFixture(CustomTestCase):
    """``hook._forward_one`` on a tiny stand-in model, the op recording its inputs."""

    H, C, L = 128, 16, 2

    def setUp(self):
        from torch import nn

        from sglang.multimodal_gen.runtime.layers.visual_embedding import PatchEmbed

        H, C = self.H, self.C
        g = torch.Generator().manual_seed(0)

        def rand(*shape):
            return torch.randn(*shape, generator=g)

        bf = torch.bfloat16
        # sglang's PatchEmbed as Wan builds it (flatten off)
        pe = PatchEmbed(patch_size=(1, 2, 2), in_chans=C, embed_dim=H, flatten=False)
        pe = pe.to(bf)
        lin_t, lin_m, proj = (nn.Linear(H, n).to(bf) for n in (H, 6 * H, 4 * C))
        for m in (pe, lin_t, lin_m, proj):
            for prm in m.parameters():
                prm.data.copy_(rand(*prm.shape) * 0.05)
        freqs = torch.arange(H, dtype=torch.float32) * 0.01
        wrope = torch.arange(64, dtype=torch.float32) * 0.1
        norm = nn.LayerNorm(H, elementwise_affine=False, eps=1e-6)

        def norm_out(x, shift, scale):
            return (norm(x.float()) * (1 + scale) + shift).to(bf)

        def rope(pos):
            a = pos.float().sum(1, keepdim=True) * wrope
            return torch.cos(a), torch.sin(a)

        self.model = types.SimpleNamespace(
            patch_size=(1, 2, 2),
            patch_embedding=pe,
            condition_embedder=types.SimpleNamespace(
                time_embedder=lambda t, _: lin_t(
                    torch.sin(t[:, None].float() * freqs).to(bf)
                ),
                time_modulation=lambda temb: lin_m(torch.nn.functional.silu(temb)),
                text_embedder=lambda t: t,
            ),
            rotary_emb=types.SimpleNamespace(forward_uncached=rope),
            scale_shift_table=rand(1, 2, H) * 0.1,
            norm_out=norm_out,
            proj_out=lambda x: (proj(x), None),
        )
        self.cfg = ref.Config(
            layers=self.L, hidden=H, heads=1, head_dim=128, text_len=8
        )
        self.tables = rand(self.L, 6, H)
        k2 = rand(self.L, 1, 8, 128).to(bf)
        self.tilings = []

        def build_stack_op(cfg, cfg_ranks, sp, tiling, trace):
            self.tilings.append((sp, tiling))
            return self.op

        import sglang.multimodal_gen.runtime.distributed as sgl_dist
        from sglang_tpu.multimodal_gen.wan.megakernel import op as stack_op

        for p in (
            patch.object(pack, "cross_kv", lambda model, ctx: (k2, k2 + 1)),
            patch.object(
                pack,
                "cross_keys",
                lambda a, b, counts: (
                    torch.full((1,), 8, dtype=torch.int32),
                    torch.ones(8, 1),
                ),
            ),
            patch.object(stack_op, "build_stack_op", build_stack_op),
            patch.dict(hook._OPS, clear=True),
            patch.object(
                sgl_dist, "sequence_model_parallel_all_gather", lambda x, dim: x
            ),
        ):
            p.start()
            self.addCleanup(p.stop)

    def op(self, xs, cos, sin, e, k2, v2, keys, key_weights, valid, *weights):
        self.seen.append([xs, cos, sin, e, k2, v2, keys, key_weights, valid])
        return xs

    def state(self):
        weights = {name: torch.zeros(1) for name in pack.WEIGHT_ORDER}
        return hook._Megakernel(self.cfg, Tiling(), weights, self.tables, 1)


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestStepConstants(_ForwardFixture):
    """Each shape's tiling and op come once from ``for_tokens``, and its real-row
    count goes up once through ``sglang_tpu.host_upload.upload`` (without
    waiting for queued work): a step makes no blocking copy."""

    def test_once_a_shape(self):
        from sglang_tpu import host_upload

        state = self.state()
        self.seen, self.tilings, uploads, blocking = [], [], [], []
        real = torch.tensor

        def tensor(*args, **kwargs):
            blocking.append("device" in kwargs)
            return real(*args, **kwargs)

        def upload(t, device):
            uploads.append((t.dtype, t.tolist(), str(device)))
            return t.to(device)

        ctx = _batch("r", steps=3)
        text = torch.ones(1, 8, self.H, dtype=torch.bfloat16)
        g = torch.Generator().manual_seed(1)
        with (
            patch.object(torch, "tensor", tensor),
            patch.object(host_upload, "upload", upload),
        ):
            for frames, h, w in ((3, 8, 12), (2, 48, 48)):
                for step in range(3):
                    lat = torch.randn(1, self.C, frames, h, w, generator=g)
                    t = torch.full((1,), 999.0 - 10 * step)
                    args = (lat.to(torch.bfloat16), text, 0, 1, t, ctx, 1, 0)
                    hook._forward_one(self.model, state, *args)
            hook._forward_one(self.model, self.state(), *args)  # the other expert
        self.assertEqual(len(self.seen), 7)
        self.assertEqual(blocking, [False] * 3)
        self.assertEqual(uploads, [(torch.int32, [n], "cpu") for n in (72, 1152, 1152)])
        self.assertEqual(
            self.tilings,
            [(1, for_tokens(n, 1, Tiling())[0]) for n in (72, 1152)],
        )
        valid = [step[8] for step in self.seen]
        self.assertTrue(all(v is valid[0] for v in valid[:3]))
        self.assertEqual([int(v) for v in valid], [72] * 3 + [1152] * 4)


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestRowEmbed(_ForwardFixture):
    """sglang's PatchEmbed (flatten off, as Wan builds it) gives its rows as the
    linear makes them and each rank pads only its own: the op's rows are the
    channels-first embedding's, flattened, bit for bit on every rank, whether
    they are all real, partly past the sequence's end or all padding."""

    def rows(self, sp, rank, lat):
        import sglang.multimodal_gen.runtime.distributed as sgl_dist

        self.seen = []
        with patch.object(
            sgl_dist,
            "sequence_model_parallel_all_gather",
            lambda x, dim: torch.cat([x] * sp, dim=dim),
        ):
            hook._forward_one(
                self.model,
                self.state(),
                lat,
                torch.ones(1, 8, self.H, dtype=torch.bfloat16),
                0,
                1,
                torch.full((1,), 999.0),
                _batch(),
                sp,
                rank,
            )
        return self.seen[0][0]

    def test_same_rows_every_rank(self):
        g = torch.Generator().manual_seed(2)
        # 3 x 10 x 50 = 1,500 tokens: 1,024 rows a device at 2 and 4 devices (rank
        # 1 holds 476 real rows, ranks 2-3 none), 2,048 at 1 device.
        lat = torch.randn(1, self.C, 3, 20, 100, generator=g).to(torch.bfloat16)
        stock = self.model.patch_embedding(lat).flatten(2).transpose(1, 2)[0]
        for sp in (1, 2, 4):
            for rank in range(sp):
                got = self.rows(sp, rank, lat)
                n = got.shape[0]
                want = torch.nn.functional.pad(stock, (0, 0, 0, n * sp - 1500))
                with self.subTest(sp=sp, rank=rank):
                    self.assertTrue(torch.equal(got, want[rank * n : (rank + 1) * n]))


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestForward(CustomTestCase):
    """``hook.forward``: each sample in turn, and the refusal of frame-sharded
    latents (sglang shards a latent by frames only for a request with
    ``enable_sequence_shard`` false)."""

    def test_each_sample(self):
        seen = []

        def forward_one(model, state, lat, text, b, batch, t, *rest):
            seen.append((float(t), b))
            return lat

        lat = torch.randn(2, 16, 2, 6, 8)
        model = types.SimpleNamespace(**{hook._STATE: object()})
        with (
            _ranks(),
            set_forward_context(0, None, _batch()),
            patch.object(hook, "_forward_one", forward_one),
        ):
            got = hook.forward(model, lat, None, torch.tensor([1.0, 2.0]))
        self.assertTrue(torch.equal(got, lat))
        self.assertEqual(seen, [(1.0, 0), (2.0, 1)])

    def test_refused(self):
        ctx = _batch()
        ctx.did_sp_shard_latents = True
        model = types.SimpleNamespace(**{hook._STATE: object()})
        with (
            _ranks(sp=2, rank=1),
            set_forward_context(0, None, ctx),
            self.assertRaisesRegex(RuntimeError, "frame-sharded latents"),
        ):
            hook.forward(
                model, torch.zeros(1, 16, 2, 6, 8), torch.zeros(1, 8, 4), torch.zeros(1)
            )


if __name__ == "__main__":
    unittest.main()
