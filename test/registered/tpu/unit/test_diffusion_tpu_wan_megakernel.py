# SPDX-License-Identifier: Apache-2.0
"""CPU tests for the Wan2.2 megakernel (sglang_tpu.multimodal_gen.wan.megakernel).

The kernel runs in Pallas TPU interpret mode (DMAs, semaphores and remote copies
simulated, races detected, a semaphore left non-zero at kernel exit fails) against
``reference`` at a small size, and against itself under each layout option.
``reference`` and ``pack`` are checked against sglang's own Wan blocks. Skipped
where JAX is unavailable, except in CI, where a missing JAX fails the file.
"""

import contextlib
import copy
import dataclasses
import io
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import types
import unittest
import unittest.mock

# Host-CPU tests: in the TPU image the diffusion platform and JAX would
# otherwise select the TPU.
os.environ.setdefault("SGLANG_DIFFUSION_PLATFORM_OVERRIDE", "cpu")
os.environ.setdefault("JAX_PLATFORMS", "cpu")

import numpy as np

from sglang.test.ci.ci_register import register_tpu_ci
from sglang.test.test_utils import CustomTestCase, is_in_ci

register_tpu_ci(
    est_time=420,
    suite="nightly-tpu-4-v7",
    nightly=True,
    labels=["singlehost", "diffusion"],
)

_REPO_ROOT = os.path.abspath(
    os.path.join(os.path.dirname(__file__), os.pardir, os.pardir, os.pardir, os.pardir)
)
if _REPO_ROOT not in sys.path:
    sys.path.append(_REPO_ROOT)

try:
    import jax  # noqa: F401
except ImportError:  # pragma: no cover - outside the TPU image
    if is_in_ci():
        raise
    jax = None
_HAS_JAX = jax is not None
if _HAS_JAX:  # the package itself must import: an error here fails the file
    import jax.numpy as jnp
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.multimodal_gen.wan.megakernel import kernel as mk
    from sglang_tpu.multimodal_gen.wan.megakernel import reference as ref
    from sglang_tpu.multimodal_gen.wan.megakernel.tiling import Tiling

_SKIP = "Requires JAX"
_OPTIONS = {  # every layout option that changes the kernel's code
    "pipelined_epilogues": True,
    "mask_scores": True,
    "zero_ahead": True,
    "up_chunks": 8,
}


def _case(
    layers=1,
    heads=4,
    rows=256,
    devices=1,
    valid_pad=6,
    qk_scale=1.0,
    seed=1,
    ffn=1024,
    text_len=64,
    text_real=None,
    craft=None,
    rope=True,
    e_rows=None,
):
    """Random weights and inputs at a test size, plus the bf16 and f32 references.
    ``text_real``: the context's rows from it on are zero (sglang's T5 padding).
    ``craft(layer, cfg)`` edits each ``reference.pack_layer`` dict in place; ``rope``
    False rotates by nothing; ``e_rows`` sets modulation rows ``{row: value}``."""
    cfg = ref.small_config(layers=layers, heads=heads, ffn=ffn, text_len=text_len)
    rng = np.random.default_rng(seed)
    layers_ = [ref.pack_layer(ref.random_layer(cfg, rng), cfg) for _ in range(layers)]
    for one in layers_:
        one["qn"] = one["qn"] * qk_scale
        one["kn"] = one["kn"] * qk_scale
        if craft is not None:
            craft(one, cfg)
    st = ref.stack_layers(layers_)
    for k in ("wqkv", "wo", "wq2", "wo2", "w1", "w2", "wk2", "wv2"):
        st[k] = np.asarray(jnp.asarray(st[k], jnp.bfloat16).astype(jnp.float32))
    w = {k: jnp.asarray(v) for k, v in st.items()}
    S = rows * devices
    valid = S - valid_pad
    x = (
        jnp.asarray(rng.standard_normal((S, cfg.hidden)), jnp.bfloat16)
        .at[valid:]
        .set(0)
    )
    e = jnp.asarray(
        st["table"] + rng.standard_normal((6, cfg.hidden))[None] * 0.3, jnp.float32
    )
    for row, value in (e_rows or {}).items():
        e = e.at[:, row].set(value)
    ctx = jnp.asarray(
        rng.standard_normal((cfg.text_len, cfg.hidden)), jnp.bfloat16
    ).astype(jnp.float32)
    if text_real is not None:
        ctx = ctx.at[text_real:].set(0)
    kv = [
        ref.cross_kv(ctx, {k: v[i] for k, v in w.items()}, cfg) for i in range(layers)
    ]
    k2 = jnp.stack([a for a, _ in kv])
    v2 = jnp.stack([b for _, b in kv])
    cos, sin = ref.rope_tables(
        ref.rope_angles(S // 128 + 1, 8, 16, cfg)[: valid if rope else 0], rows=S
    )
    cos, sin = jnp.asarray(cos), jnp.asarray(sin)
    want = ref.stack(
        x.astype(jnp.float32), e, k2, v2, cos, sin, w, cfg, keys=valid, mode="bf16"
    )
    gold = ref.stack(
        x.astype(jnp.float32), e, k2, v2, cos, sin, w, cfg, keys=valid, mode="f32"
    )
    return (
        cfg,
        st,
        x,
        e,
        k2,
        v2,
        cos,
        sin,
        valid,
        np.asarray(want.astype(jnp.float32)),
        np.asarray(gold),
    )


def _tiling():
    return Tiling(
        qkv_rows=128,
        mlp_rows=128,
        cols=256,
        block_q=128,
        block_kv=256,
        sub_kv=128,
        down_cols=256,
    )


def _races_found():
    """The race detector's verdict on the last interpreted kernel."""
    from jax._src.pallas.mosaic.interpret import interpret_pallas_call as ipc

    return bool(ipc.races is not None and ipc.races.races_found)


def _rel(a, b, valid):
    a, b = np.asarray(a, np.float64)[:valid], np.asarray(b, np.float64)[:valid]
    return float(np.linalg.norm(a - b) / np.linalg.norm(b))


def _cross_keys(k2h, v2h, counts):
    """``pack.cross_keys`` (torch) on heads-major bf16 K/V, as JAX arrays."""
    import torch

    from sglang_tpu.multimodal_gen.wan.megakernel import pack

    def bf16(a):
        return torch.from_numpy(np.array(a.astype(jnp.float32))).to(torch.bfloat16)

    keys, weights = pack.cross_keys(bf16(k2h), bf16(v2h), counts)
    return jnp.asarray(keys.numpy()), jnp.asarray(weights.numpy())


@contextlib.contextmanager
def _semaphores_checked():
    """Fails if an interpreted kernel left a DMA semaphore with a non-zero count
    at its exit. Interpret mode only prints those (on stdout), so a dropped wait
    would otherwise pass every test."""
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        yield
    left = [ln for ln in out.getvalue().splitlines() if "non-zero count" in ln]
    if left:
        raise AssertionError("semaphores left at kernel exit:\n" + "\n".join(left[:4]))


def _heads_major(a, cfg):
    """``[L, T, H]`` -> ``[L, heads, T, D]`` bf16 (the kernel's K2/V2)."""
    return (
        a.reshape(cfg.layers, cfg.text_len, cfg.heads, cfg.head_dim)
        .transpose(0, 2, 1, 3)
        .astype(jnp.bfloat16)
    )


def _e8(e, cfg):
    """``[L, 6, H]`` modulation rows -> the kernel's ``[L, 8, H]``."""
    return jnp.concatenate(
        [e, jnp.zeros((cfg.layers, 2, cfg.hidden), jnp.float32)], axis=1
    )


def _interpret(case, tiling, softmax="auto", dma=None, x=None, keys=None):
    """One interpreted kernel call on a ``_case``: its output, every row, as
    float32. ``x`` replaces the case's rows; ``keys`` is ``(keys, key_weights)``
    (else every text row is a key); ``dma`` the DMA execution mode (else the
    interpreter's default). Fails on a race or a semaphore left non-zero."""
    cfg, st, x0, e, k2, v2, cos, sin, valid, _, _ = case
    params = {"dma_execution_mode": dma} if dma else {}
    with _semaphores_checked():
        got = mk.stack(
            x0 if x is None else x,
            _e8(e, cfg),
            _heads_major(k2, cfg),
            _heads_major(v2, cfg),
            cos,
            sin,
            mk.pack_kernel_weights(st, cfg, tiling),
            valid,
            *(keys or (None, None)),
            cfg=cfg,
            tiling=tiling,
            interpret=pltpu.InterpretParams(detect_races=True, **params),
            softmax=softmax,
        )
        got = np.asarray(got.astype(jnp.float32))
    if _races_found():
        raise AssertionError(f"a DMA race in the interpreted kernel ({softmax})")
    return got


def _same_bits(test, got, want):
    """``got`` equals ``want`` bit for bit, and ``want`` is finite (NaNs in the
    same places would compare equal)."""
    test.assertTrue(np.isfinite(want).all())
    np.testing.assert_array_equal(got, want)


def _norm_weight(layer, cfg, score):
    """q and k norm weights g = sqrt(score / (sqrt(D) log2(e))): unit-RMS q and k rows
    pointing the same way score ``score`` (log2 units) in every head."""
    g = np.sqrt(score / (np.sqrt(cfg.head_dim) * np.log2(np.e)))
    layer["qn"] = np.full_like(layer["qn"], g)
    layer["kn"] = np.full_like(layer["kn"], g)


def _all_rows_far(layer, cfg):
    """Every query against every key at -102 to -105 (bound ~107: the fixed path),
    values near 0.01: a row's fixed sum is ~2^-95 and most products p v 2^-17 fall
    under 2^-126 (flushed to zero, on TPU and by XLA on CPU)."""
    h, w, b = cfg.hidden, layer["wqkv"], layer["bqkv"]
    w[:, : 2 * h] *= 0.03  # q and k: one shared direction plus a little of the row
    b[:, :h], b[:, h : 2 * h] = 1.0, -1.0
    w[:, 2 * h :] *= 0.01
    b[:, 2 * h :] *= 0.5
    _norm_weight(layer, cfg, 104.0)


def _all_rows_near(layer, cfg):
    """``_all_rows_far`` with k's bias flipped: every score ~+150 (bound past
    FIXED_BOUND: rowfix, its offset keeping exp2 finite), and cross-attention q and
    k along one shared direction, scoring ~+150 too (exp2 overflows without the
    max)."""
    _all_rows_far(layer, cfg)
    layer["bqkv"][:, cfg.hidden : 2 * cfg.hidden] = 1.0
    _norm_weight(layer, cfg, 150.0)
    for w, b, n in (("wq2", "bq2", "qn2"), ("wk2", "bk2", "kn2")):
        layer[w] = layer[w] * 0.03
        layer[b] = np.ones_like(layer[b])
        layer[n] = np.full_like(layer[n], layer["qn"][0, 0])


def _padding_rows_far(layer, cfg):
    """Keys share one direction. A padding row (zeros, so n1 = shift = 0 and its q is
    the bias's direction) has a head-0 query twice as long as a real row's, pointing
    against the keys: score ~ -98, bound ~ 100 (the fixed path), sum ~2^-90. The real
    rows' queries are random: scores within about +-14."""
    h, w, b = cfg.hidden, layer["wqkv"], layer["bqkv"]
    b[:, :h] = 0.0
    b[:, : cfg.head_dim] = -0.05
    w[:, h : 2 * h] *= 0.02
    b[:, h : 2 * h] = 1.0
    _norm_weight(layer, cfg, 49.0)


def _padding_rows_rowfix_far(layer, cfg):
    """``_padding_rows_far`` at twice the scores: a padding row's head-0 score is
    ~-200 and its bound ~204, so the item takes rowfix (bound > FIXED_BOUND) with
    that row offset by ~124: its weights underflow, its sum is 0 and the rowfix
    floor reruns the item online."""
    _padding_rows_far(layer, cfg)
    _norm_weight(layer, cfg, 98.0)


# ------------------------------------------------ sglang's own Wan blocks


@contextlib.contextmanager
def sglang_on_cpu():
    """sglang's Wan DiT on this process's CPU as on one TPU rank: one-rank TP and
    SP groups, ``ServerArgs.from_kwargs``' defaults as the global server args, and
    the ops the TPU platform takes (every CustomOp's ``forward_tpu``, else its
    ``forward_native``, as an out-of-tree TPU platform dispatches; the torch
    scale-shift kernel, ``select_impl``'s choice on TPU). Build the model inside."""
    from sglang.kernels.ops.diffusion.common import fallback_torch
    from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
    from sglang.multimodal_gen.runtime import server_args as server_args_module
    from sglang.multimodal_gen.runtime.distributed import parallel_state
    from sglang.multimodal_gen.runtime.layers import elementwise, layernorm
    from sglang.multimodal_gen.runtime.layers.custom_op import CustomOp

    one_rank = types.SimpleNamespace(
        world_size=1,
        rank_in_group=0,
        ulysses_world_size=1,
        ring_world_size=1,
        all_gather=lambda x, dim=-1: x,
    )
    with contextlib.ExitStack() as stack:
        patch = unittest.mock.patch.object
        for name in ("_TP", "_SP"):
            stack.enter_context(patch(parallel_state, name, one_rank))
        for module in (layernorm, elementwise):
            stack.enter_context(
                patch(
                    module,
                    "fuse_scale_shift_kernel",
                    fallback_torch.fuse_scale_shift_kernel_native,
                )
            )
        stack.enter_context(
            patch(
                CustomOp,
                "dispatch_forward",
                lambda op: op._defined_forward("forward_tpu") or op.forward_native,
            )
        )
        with patch(PipelineConfig, "from_kwargs", return_value=PipelineConfig()):
            server_args = server_args_module.ServerArgs.from_kwargs(model_path="/fake")
        previous = server_args_module._global_server_args
        server_args_module.set_global_server_args(server_args)
        stack.callback(server_args_module.set_global_server_args, previous)
        yield server_args


def tiny_wan(layers=2, heads=2, ffn=512, in_channels=4, text_dim=32, seed=0):
    """A small sglang ``WanTransformer3DModel`` (Wan2.2-A14B's block structure,
    ``heads`` heads of 128, text length 512) with random bf16 weights at Wan-like
    scales. Call inside ``sglang_on_cpu``."""
    import torch

    from sglang.multimodal_gen.configs.models.dits.wanvideo import (
        WanVideoArchConfig,
        WanVideoConfig,
    )
    from sglang.multimodal_gen.runtime.models.dits import wanvideo

    arch = WanVideoArchConfig(
        num_attention_heads=heads,
        attention_head_dim=128,
        in_channels=in_channels,
        out_channels=in_channels,
        text_dim=text_dim,
        freq_dim=32,
        ffn_dim=ffn,
        num_layers=layers,
    )
    model = wanvideo.WanTransformer3DModel(WanVideoConfig(arch_config=arch), {})
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            r = torch.randn(p.shape, generator=g)
            if "norm" in name and name.endswith("weight"):
                p.copy_(1.0 + 0.2 * r)
            elif name.endswith("scale_shift_table"):
                p.copy_(r / p.shape[-1] ** 0.5)
            elif p.dim() >= 2:
                p.copy_(r / (p[0].numel() ** 0.5))
            else:
                p.copy_(0.02 * r)
    return model.to(torch.bfloat16).eval().requires_grad_(False)


def wan_inputs(model, frames=3, height=8, width=12, prompt=40, seed=1):
    """A latent ``[1, C, F, H, W]``, a T5-like prompt embedding ``[1, 512, D]``
    zero past ``prompt`` rows (sglang's padding) and a timestep, all bf16 / f32."""
    import torch

    g = torch.Generator().manual_seed(seed)
    latent = torch.randn(1, model.in_channels, frames, height, width, generator=g)
    text = torch.randn(1, model.text_len, model.config.text_dim, generator=g)
    text[:, prompt:] = 0
    return latent.to(torch.bfloat16), text.to(torch.bfloat16), torch.full((1,), 600.0)


def run_wan(model, latent, text, timestep):
    """``model``'s torch forward, and what its block stack saw: the first block's
    hidden states, the text embedding, the timestep projection and the last
    block's output (``[S, H]``, ``[T, H]``, ``[1, 6, H]``, ``[S, H]``)."""
    import torch

    from sglang.multimodal_gen.runtime.managers.forward_context import (
        set_forward_context,
    )

    seen = {}

    def first(_module, args, kwargs):
        seen["x"], seen["ctx"], seen["temb"] = args[0][0], args[1][0], args[2]

    def last(_module, _args, _kwargs, output):
        seen["out"] = (output[0] if isinstance(output, tuple) else output)[0]

    batch = types.SimpleNamespace(
        enable_sequence_shard=False,
        enable_teacache=False,
        enable_spectrum=False,
        extra={},
    )
    hooks = [
        model.blocks[0].register_forward_pre_hook(first, with_kwargs=True),
        model.blocks[-1].register_forward_hook(last, with_kwargs=True),
    ]
    try:
        with set_forward_context(0, None, batch), torch.no_grad():
            out = model(latent, text, timestep)
    finally:
        for h in hooks:
            h.remove()
    return out, seen


def to_jax(t):
    """A torch tensor as a JAX array of the same dtype (bf16 bit for bit)."""
    import torch

    if t.dtype == torch.bfloat16:
        return jnp.asarray(t.float().numpy()).astype(jnp.bfloat16)
    return jnp.asarray(t.numpy())


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestReference(CustomTestCase):
    def test_qk_order_keeps_scores(self):
        """The even-then-odd head-dim reorder with split RoPE equals interleaved RoPE."""
        cfg = ref.small_config(heads=2)
        rng = np.random.default_rng(0)
        q = rng.standard_normal((5, cfg.heads, cfg.head_dim))
        k = rng.standard_normal((5, cfg.heads, cfg.head_dim))
        ang = rng.standard_normal((5, cfg.head_dim // 2))

        def rope_pairs(x):
            x1, x2 = x[..., 0::2], x[..., 1::2]
            c, s = np.cos(ang)[:, None], np.sin(ang)[:, None]
            out = np.empty_like(x)
            out[..., 0::2] = x1 * c - x2 * s
            out[..., 1::2] = x1 * s + x2 * c
            return out

        want = np.einsum("shd,thd->hst", rope_pairs(q), rope_pairs(k))
        order = ref.qk_order(cfg).reshape(cfg.heads, cfg.head_dim)[0]
        cos, sin = ref.rope_tables(ang)
        qr = np.asarray(
            ref.rope_split(
                jnp.asarray(q[..., order]), jnp.asarray(cos), jnp.asarray(sin)
            )
        )
        kr = np.asarray(
            ref.rope_split(
                jnp.asarray(k[..., order]), jnp.asarray(cos), jnp.asarray(sin)
            )
        )
        got = np.einsum("shd,thd->hst", qr, kr)
        np.testing.assert_allclose(got, want, rtol=1e-4, atol=1e-4)

    def test_gelu_is_torchs_tanh_gelu(self):
        """reference.gelu_tanh and the kernel's own GELU are torch's
        gelu(approximate="tanh"), the GELU of sglang's Wan MLP, to f32 rounding."""
        import torch

        x = np.linspace(-8.0, 8.0, 4097, dtype=np.float32)
        want = torch.nn.functional.gelu(torch.from_numpy(x), approximate="tanh")
        for name, gelu in (("reference", ref.gelu_tanh), ("kernel", mk._gelu_tanh)):
            with self.subTest(name):
                np.testing.assert_allclose(
                    np.asarray(gelu(jnp.asarray(x))), want.numpy(), rtol=2e-6, atol=2e-6
                )


def _raw_layer(block) -> dict:
    """One sglang ``WanTransformerBlock``'s tensors under the checkpoint names
    ``reference.pack_layer`` reads."""

    def f(t):
        return t.detach().float().numpy()

    raw = {"scale_shift_table": f(block.scale_shift_table)}
    for name, linear in (
        ("attn1.to_q", block.to_q),
        ("attn1.to_k", block.to_k),
        ("attn1.to_v", block.to_v),
        ("attn1.to_out.0", block.to_out),
        ("attn2.to_q", block.attn2.to_q),
        ("attn2.to_k", block.attn2.to_k),
        ("attn2.to_v", block.attn2.to_v),
        ("attn2.to_out.0", block.attn2.to_out),
        ("ffn.net.0.proj", block.ffn.fc_in),
        ("ffn.net.2", block.ffn.fc_out),
    ):
        raw[f"{name}.weight"], raw[f"{name}.bias"] = f(linear.weight), f(linear.bias)
    for name, norm in (
        ("attn1.norm_q", block.norm_q),
        ("attn1.norm_k", block.norm_k),
        ("attn2.norm_q", block.attn2.norm_q),
        ("attn2.norm_k", block.attn2.norm_k),
    ):
        raw[f"{name}.weight"] = f(norm.weight)
    norm2 = block.self_attn_residual_norm.norm
    raw["norm2.weight"], raw["norm2.bias"] = f(norm2.weight), f(norm2.bias)
    return raw


# Rows a device and the latent grid of the real-block cases: 3 x 4 x 6 = 72 tokens.
_REAL_GRID, _REAL_ROWS = (3, 4, 6), 256


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestRealBlocks(CustomTestCase):
    """``reference``, ``pack`` and the kernel against sglang's own Wan blocks (a
    tiny random ``WanTransformer3DModel`` on CPU, with the TPU platform's ops): the
    specification, the attribute mapping and the torch-side operand builders are
    each tied to the model the kernel replaces. The yardstick is the rounding
    floor: sglang's bf16 forward against the same model in f32."""

    @classmethod
    def setUpClass(cls):
        import torch

        from sglang_tpu.multimodal_gen.wan.megakernel import pack

        stack = contextlib.ExitStack()
        cls.addClassCleanup(stack.close)
        stack.enter_context(sglang_on_cpu())
        cls.model = tiny_wan()
        f, h, w = _REAL_GRID
        inputs = wan_inputs(cls.model, f, 2 * h, 2 * w)
        _, cls.seen = run_wan(cls.model, *inputs)
        _, truth = run_wan(
            copy.deepcopy(cls.model).float(),
            *(t.float() if t.dtype == torch.bfloat16 else t for t in inputs),
        )
        cls.truth = truth["out"].numpy()
        cls.cfg = pack.config_from_model(cls.model)
        cls.floor = _rel(cls.seen["out"].float().numpy(), cls.truth, len(cls.truth))
        cls.angles = ref.rope_angles(f, h, w, cls.cfg)

    def _reference_weights(self):
        raws = [ref.pack_layer(_raw_layer(b), self.cfg) for b in self.model.blocks]
        return {k: jnp.asarray(v) for k, v in ref.stack_layers(raws).items()}

    def test_reference_is_sglangs_block_stack(self):
        """``reference.stack`` on the blocks' weights is sglang's block stack within
        the rounding floor (an error of the specification, e.g. its modulation
        rows, moves it far past)."""
        cfg, seen = self.cfg, self.seen
        w = self._reference_weights()
        ctx = to_jax(seen["ctx"]).astype(jnp.float32)
        kv = [
            ref.cross_kv(ctx, {k: v[i] for k, v in w.items()}, cfg)
            for i in range(cfg.layers)
        ]
        e = w["table"] + to_jax(seen["temb"])
        cos, sin = ref.rope_tables(self.angles)
        got = ref.stack(
            to_jax(seen["x"]),
            e,
            jnp.stack([k for k, _ in kv]),
            jnp.stack([v for _, v in kv]),
            jnp.asarray(cos),
            jnp.asarray(sin),
            w,
            cfg,
        )
        err = _rel(np.asarray(got.astype(jnp.float32)), self.truth, len(self.truth))
        self.assertLess(err, 1.5 * self.floor, (err, self.floor))

    def test_pack_follows_sglangs_modules(self):
        """``pack.pack_blocks`` lays out the blocks' own parameters as
        ``reference.pack_layer`` + ``kernel.pack_kernel_weights`` do;
        ``pack.cross_kv`` stacks the blocks' cross-attention K and V
        (``project_context_kv``) head-major and ``pack.modulation`` gives their
        ``scale_shift_table + temb`` rows, bit for bit; ``pack.modulation_tables``
        stacks the tables."""
        import torch

        from sglang_tpu.multimodal_gen.wan.megakernel import pack

        cfg, tiling = self.cfg, _tiling()
        got = pack.pack_blocks(
            copy.deepcopy(self.model), cfg, tiling.cols, down_cols=tiling.down_cols
        )
        want = mk.pack_kernel_weights(self._reference_weights(), cfg, tiling)
        for name in pack.WEIGHT_ORDER:
            with self.subTest(name=name):
                np.testing.assert_array_equal(
                    got[name].float().numpy(),
                    np.asarray(jnp.asarray(want[name]).astype(jnp.float32)),
                )
        ctx = self.seen["ctx"].to(torch.bfloat16)
        k2, v2 = pack.cross_kv(self.model, ctx)
        shape = (cfg.layers, cfg.heads, cfg.text_len, cfg.head_dim)
        for t in (k2, v2):
            self.assertEqual((t.dtype, tuple(t.shape)), (torch.bfloat16, shape))
        temb = self.seen["temb"]
        e = pack.modulation(pack.modulation_tables(self.model), temb)
        for i, block in enumerate(self.model.blocks):
            with self.subTest(layer=i), torch.no_grad():
                k, v = block.attn2.project_context_kv(ctx[None])
                self.assertTrue(torch.equal(k2[i], k[0].transpose(0, 1)))
                self.assertTrue(torch.equal(v2[i], v[0].transpose(0, 1)))
                rows = (block.scale_shift_table + temb.float())[0]
                self.assertTrue(torch.equal(e[i, :6], rows))
                self.assertFalse(e[i, 6:].any())

    def test_kernel_is_sglangs_block_stack(self):
        """The kernel (interpret mode) on ``pack``'s operands for the real blocks,
        with ``pack.cross_keys``' 64 keys of the zero-padded prompt, is sglang's
        block stack within the rounding floor."""
        import torch

        from sglang_tpu.multimodal_gen.wan.megakernel import pack

        cfg, tiling, seen = self.cfg, _tiling(), self.seen
        weights = pack.pack_blocks(
            copy.deepcopy(self.model), cfg, tiling.cols, down_cols=tiling.down_cols
        )
        k2, v2 = pack.cross_kv(self.model, seen["ctx"].to(torch.bfloat16))
        keys, key_weights = pack.cross_keys(k2, v2, tiling.cross_keys)
        self.assertEqual(int(keys[0]), 64)
        e = pack.modulation(pack.modulation_tables(self.model), seen["temb"])
        tokens = seen["x"].shape[0]
        x = torch.nn.functional.pad(seen["x"], (0, 0, 0, _REAL_ROWS - tokens))
        cos, sin = ref.rope_tables(self.angles, rows=_REAL_ROWS)
        with _semaphores_checked():
            got = mk.stack(
                to_jax(x),
                to_jax(e),
                to_jax(k2),
                to_jax(v2),
                jnp.asarray(cos),
                jnp.asarray(sin),
                {n: to_jax(t) for n, t in weights.items()},
                tokens,
                to_jax(keys)[0],
                to_jax(key_weights),
                cfg=cfg,
                tiling=tiling,
                interpret=pltpu.InterpretParams(detect_races=True),
            )
            got = np.asarray(got.astype(jnp.float32))
        self.assertFalse(_races_found())
        self.assertTrue(np.isfinite(got).all())
        err = _rel(got, self.truth, tokens)
        self.assertLess(err, 1.5 * self.floor, (err, self.floor))


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestKernelInterpret(CustomTestCase):
    def _run(
        self,
        softmax="auto",
        qk_scale=1.0,
        tiling=None,
        dma="on_wait",
        heads=4,
        text_len=64,
        text_real=None,
        unique=False,
        valid_pad=6,
    ):
        """The kernel against the references; ``unique``: cross-attention over the
        keys of ``pack.cross_keys`` (else every text row). Returns the real rows'
        output and the keys attended to."""
        case = _case(
            qk_scale=qk_scale,
            heads=heads,
            text_len=text_len,
            text_real=text_real,
            valid_pad=valid_pad,
        )
        cfg, st, x, e, k2, v2, cos, sin, valid, want, gold = case
        tiling = tiling or _tiling()
        keys = None
        if unique:
            k, w = _cross_keys(
                _heads_major(k2, cfg), _heads_major(v2, cfg), tiling.cross_keys
            )
            keys = (k[0], w)
        got = _interpret(case, tiling, softmax, dma, keys=keys)
        # Padding rows too: they are the next layer's masked keys.
        self.assertTrue(np.isfinite(got).all())
        err, ref_err = _rel(got, gold, valid), _rel(want, gold, valid)
        # The kernel's error against the f32 model is the bf16 reference's own.
        self.assertLess(err, 1.1 * ref_err + 1e-4, (err, ref_err))
        self.assertLess(_rel(got, want, valid), 1e-2)
        return got[:valid], None if keys is None else int(keys[0])

    def test_auto_softmax(self):
        self._run()

    def test_each_softmax_variant(self):
        for variant in ("fixed", "rowfix", "online"):
            with self.subTest(variant=variant):
                self._run(softmax=variant, qk_scale=0.25)

    def test_large_scores_fall_back(self):
        self._run(qk_scale=3.0)

    def test_near_overflow_keeps_rowfix(self):
        """Every score near +150 (``_all_rows_near``): every item takes rowfix, and
        those whose row sums clear the floor keep its output (exp2 without its
        offset, or the cross-attention's without the max, overflows); the f32
        model's error is the bf16 reference's own."""
        case = _case(
            rows=512, craft=_all_rows_near, rope=False, e_rows={ref.GATE: 50.0}
        )
        valid, want, gold = case[-3:]
        got = _interpret(case, _tiling())
        self.assertTrue(np.isfinite(got).all())
        self.assertLess(_rel(got, gold, valid), 1.1 * _rel(want, gold, valid) + 1e-4)

    def test_no_padding(self):
        """Every row real: no key tile holds padding. Both DMA orders: eagerly,
        a copy started past the last key tile and never waited is left at exit."""
        for dma in ("on_wait", "eager"):
            with self.subTest(dma=dma):
                self._run(valid_pad=0, dma=dma)

    def test_trimmed_last_query_tile(self):
        """Trimming the final query tile (``block_q_last``) matches the untrimmed
        kernel bit for bit on all real rows with no races or leaked semaphores."""
        valid = 360
        case = _case(
            rows=512, valid_pad=512 - valid, layers=1, heads=4, ffn=512, text_len=32
        )
        base = Tiling(
            qkv_rows=128,
            mlp_rows=128,
            cols=256,
            block_q=256,
            block_kv=128,
            sub_kv=128,
            down_cols=256,
            cross_keys=(16,),
            cross_step=2,
            pipelined_epilogues=True,
            mask_scores=True,
            zero_ahead=True,
        )
        want = _interpret(case, base, dma="on_wait")
        trimmed = dataclasses.replace(base, block_q_last=128)
        for dma in ("on_wait", "eager"):
            with self.subTest(dma=dma):
                got = _interpret(case, trimmed, dma=dma)
                self.assertTrue(np.isfinite(got).all())
                _same_bits(self, got[:valid], want[:valid])

    def test_padding_rows_do_not_reach_real_rows(self):
        """The real rows' output is the same bits whatever the padding rows hold
        (zeros, or random values like real rows'), under each softmax variant
        forced (fixed, with and without mask_scores; rowfix; online), two
        layers (the second layer's keys from the first's padding rows), with 6
        padding rows (in one key tile) and with 262 (past a whole key tile):
        every padding key weighs 0. (Under "auto" the padding rows' queries can
        move an item's bound and so its path, which is why the variants are
        forced.)"""
        base = _tiling()
        for pad, rows in ((6, 256), (base.block_kv + 6, 512)):
            case = _case(layers=2, rows=rows, valid_pad=pad, qk_scale=0.25)
            x, valid = case[2], case[8]
            noise = np.random.default_rng(7).standard_normal(x.shape)
            filled = x.at[valid:].set(jnp.asarray(noise[valid:], jnp.bfloat16))
            for variant, opts in (
                ("fixed", {}),
                ("fixed", {"mask_scores": True}),
                ("rowfix", {}),
                ("online", {}),
            ):
                tiling = dataclasses.replace(base, **opts)
                with self.subTest(padding=pad, variant=variant, **opts):
                    zeros = _interpret(case, tiling, variant)
                    other = _interpret(case, tiling, variant, x=filled)
                    self.assertTrue(np.isfinite(other).all())
                    _same_bits(self, other[:valid], zeros[:valid])

    def test_floor_guard(self):
        """The fixed path's sums are floored like rowfix's: a real row under ROW_FLOOR
        reruns its item with a running max (the output is the online path's, bit for
        bit), padding rows do not count, and normal sums leave the fixed output as is.
        On the rowfix path every row counts: a padding row whose sum underflows to 0
        reruns its item instead of leaving 0 / 0 for the next layer's keys."""
        tiling = _tiling()
        with self.subTest("normal sums: the fixed output"):
            case = _case(qk_scale=0.25)
            _same_bits(
                self, _interpret(case, tiling), _interpret(case, tiling, "fixed")
            )
        with self.subTest("tiny sums in padding rows only: the fixed output"):
            case = _case(craft=_padding_rows_far, rope=False, e_rows={ref.SHIFT: 0.0})
            _same_bits(
                self, _interpret(case, tiling), _interpret(case, tiling, "fixed")
            )
        with self.subTest("tiny sums in real rows: the online output"):
            # gate 50: the attention term dominates the block's output.
            case = _case(
                rows=512, craft=_all_rows_far, rope=False, e_rows={ref.GATE: 50.0}
            )
            valid, want, gold = case[-3:]
            got = _interpret(case, tiling)
            _same_bits(self, got, _interpret(case, tiling, "online"))
            ref_err = _rel(want, gold, valid)
            self.assertLess(_rel(got, gold, valid), 1.1 * ref_err + 1e-4)
            # What the floor prevents: the fixed path loses most of its products.
            fixed = _interpret(case, tiling, "fixed")
            self.assertGreater(_rel(fixed, gold, valid), 10 * ref_err)
        with self.subTest("a zero rowfix sum in a padding row: the online rerun"):
            # Only the items whose rowfix sum underflows rerun (the others keep
            # their path), so the output is not the forced online one; the rerun
            # items' real rows are the f32 model's within the reference's error.
            case = _case(
                craft=_padding_rows_rowfix_far, rope=False, e_rows={ref.SHIFT: 0.0}
            )
            valid, want, gold = case[-3:]
            got = _interpret(case, tiling)
            self.assertTrue(np.isfinite(got).all())
            ref_err = _rel(want, gold, valid)
            self.assertLess(_rel(got, gold, valid), 1.1 * ref_err + 1e-4)
            self.assertFalse(np.isfinite(_interpret(case, tiling, "rowfix")).all())

    def test_layout_options(self):
        """Tiling.pipelined_epilogues lays the same arithmetic out differently: on
        every softmax path the output is the default layout's bit for bit.
        128-column weight tiles: four tiles a phase C projection and eight MLP up
        tiles, so the pipelined streams reach their steady state."""
        base = dataclasses.replace(_tiling(), cols=128)
        options = ({"pipelined_epilogues": True},)
        cases = {
            "fixed": _case(qk_scale=0.25),
            "rowfix, then online": _case(qk_scale=3.0),
            "online rerun": _case(
                rows=512, craft=_all_rows_far, rope=False, e_rows={ref.GATE: 50.0}
            ),
        }
        for name, case in cases.items():
            want = _interpret(case, base)
            for opts in options:
                with self.subTest(name, **opts):
                    got = _interpret(case, dataclasses.replace(base, **opts))
                    _same_bits(self, got, want)

    def test_more_layout_options(self):
        """Tiling.mask_scores and zero_ahead lay the same arithmetic out
        differently: on every softmax path the output is the default layout's
        bit for bit, alone, and with every option at once (pipelined
        epilogues, up_chunks 8). 512 rows: a full key tile before the masked
        one; 256 rows: the masked key tile alone. (dma_bounds_checks and
        semaphore_checks change only compiler parameters, which interpret mode
        does not read: test_check_flags_reach_the_compiler.)"""
        options = ({"mask_scores": True}, {"zero_ahead": True}, _OPTIONS)
        cases = {
            "fixed": _case(qk_scale=0.25),
            "fixed, two key tiles": _case(qk_scale=0.25, rows=512),
            "rowfix, then online": _case(qk_scale=3.0),
            "online rerun": _case(
                rows=512, craft=_all_rows_far, rope=False, e_rows={ref.GATE: 50.0}
            ),
        }
        base = dataclasses.replace(_tiling(), cols=128)
        for name, case in cases.items():
            want = _interpret(case, base)
            for opts in options:
                with self.subTest(name, **opts):
                    got = _interpret(case, dataclasses.replace(base, **opts))
                    _same_bits(self, got, want)

    def test_up_chunks(self):
        """Tiling.up_chunks runs each MLP up-projection step's matmul and GELU by
        row chunks (with pipelined_epilogues): the same output as the default
        layout bit for bit, on every softmax path, in both DMA orders, with one
        tile a stream (cols 512) and several (cols 128). Chunks of 32 rows or more
        (128-row tiles), and of 16 (8 chunks)."""
        cases = {
            "fixed": _case(qk_scale=0.25),
            "rowfix, then online": _case(qk_scale=3.0),
            "online rerun": _case(
                rows=512, craft=_all_rows_far, rope=False, e_rows={ref.GATE: 50.0}
            ),
        }
        for cols in (128, 512):
            base = dataclasses.replace(_tiling(), cols=cols, pipelined_epilogues=True)
            for name, case in cases.items():
                want = _interpret(case, base)
                for n, dma in ((4, "on_wait"), (2, "eager"), (8, "on_wait")):
                    with self.subTest(name, cols=cols, up_chunks=n, dma=dma):
                        got = _interpret(
                            case, dataclasses.replace(base, up_chunks=n), dma=dma
                        )
                        _same_bits(self, got, want)

    def test_masked_scores_each_variant(self):
        """mask_scores with every softmax variant forced: the fixed path's masked
        tile subtracts its column, rowfix and online keep the select; each gives
        the default layout's output bit for bit (rowfix and online subtract an
        offset after the scale, where a column would change the rounding)."""
        case = _case(qk_scale=3.0)
        base = dataclasses.replace(_tiling(), cols=128)
        ms = dataclasses.replace(base, mask_scores=True)
        for variant in ("fixed", "rowfix", "online"):
            with self.subTest(variant=variant):
                _same_bits(
                    self, _interpret(case, ms, variant), _interpret(case, base, variant)
                )

    def test_pipelined_epilogues_dma_orders(self):
        """The pipelined streams with one and with several tiles a stream (cols 512:
        one phase C projection tile, two MLP up tiles; cols 128: four and eight), in
        both DMA orders: no race, and the default layout's output bit for bit."""
        case = _case()
        for cols in (512, 128):
            base = dataclasses.replace(_tiling(), cols=cols)
            pipe = dataclasses.replace(base, pipelined_epilogues=True)
            want = _interpret(case, base)
            for dma in ("eager", "on_wait"):
                with self.subTest(cols=cols, dma=dma):
                    _same_bits(self, _interpret(case, pipe, dma=dma), want)

    def test_cross_unique_keys(self):
        """A prompt zero-padded to the text length (sglang's T5 padding) attends to
        its distinct keys (pack.cross_keys) and matches the references: 40 of 256
        rows -> 64 keys, the copies weighted by the binary digits of 216 (the
        all-rows kernel's output up to f32 rounding of the sums); 62 -> 64 keys in
        equal shares; with six heads (three K2/V2 groups of two, so the slots
        alternate, each in steps of one head) and eager DMAs, 100 -> 128 keys."""
        full, _ = self._run(text_len=256, text_real=40)
        got, keys = self._run(text_len=256, text_real=40, unique=True)
        self.assertEqual(keys, 64)
        self.assertLess(_rel(got, full, len(got)), 1e-3)
        _, keys = self._run(text_len=256, text_real=62, unique=True)
        self.assertEqual(keys, 64)
        _, keys = self._run(
            heads=6,
            text_len=256,
            text_real=100,
            dma="eager",
            unique=True,
            tiling=dataclasses.replace(_tiling(), cross_step=1),
        )
        self.assertEqual(keys, 128)

    def test_cross_keys_256_of_512(self):
        """At sglang's text length (512 rows) a 200-row prompt attends to 256 keys,
        the largest count's loop: the all-rows output up to f32 rounding of the
        sums."""
        full, _ = self._run(text_len=512, text_real=200)
        got, keys = self._run(text_len=512, text_real=200, unique=True)
        self.assertEqual(keys, 256)
        self.assertLess(_rel(got, full, len(got)), 1e-3)

    def test_cross_keys_arguments(self):
        """keys and key_weights go together, with the [T, 1] f32 weights."""
        cfg, st, x, e, k2, v2, cos, sin, valid, _, _ = _case()
        tiling = _tiling()
        kw = mk.pack_kernel_weights(st, cfg, tiling)
        T = cfg.text_len
        k2, v2 = (
            t.reshape(1, T, cfg.heads, cfg.head_dim)
            .transpose(0, 2, 1, 3)
            .astype(jnp.bfloat16)
            for t in (k2, v2)
        )
        good = jnp.ones((T, 1), jnp.float32)
        for keys, weights in (
            (32, None),
            (None, good),
            (32, jnp.ones((T,), jnp.float32)),
            (32, jnp.ones((T, 1), jnp.bfloat16)),
            (32.0, good),
        ):
            with self.subTest(
                keys=keys, weights=None if weights is None else weights.shape
            ):
                with self.assertRaises(ValueError):
                    mk.stack(
                        x,
                        e,
                        k2,
                        v2,
                        cos,
                        sin,
                        kw,
                        valid,
                        keys,
                        weights,
                        cfg=cfg,
                        tiling=tiling,
                        interpret=True,
                    )

    def test_rows_and_text_arguments(self):
        """A real-row count outside [1, S] (phase B's key tiles), K2/V2 of other
        than cfg.text_len rows (phase C's buffers) or an unknown softmax variant
        is refused before the kernel."""
        cfg, st, x, e, k2, v2, cos, sin, valid, _, _ = _case()
        tiling = _tiling()
        kw = mk.pack_kernel_weights(st, cfg, tiling)
        k2, v2 = (
            t.reshape(1, cfg.text_len, cfg.heads, cfg.head_dim)
            .transpose(0, 2, 1, 3)
            .astype(jnp.bfloat16)
            for t in (k2, v2)
        )
        longer = (jnp.concatenate([k2, k2], axis=2),) * 2
        for kv, n, softmax, why in (
            ((k2, v2), 0, "auto", "valid"),
            ((k2, v2), x.shape[0] + 1, "auto", "valid"),
            (longer, valid, "auto", "text rows"),
            ((k2, v2), valid, "fixd", "softmax"),
        ):
            with self.subTest(text=kv[0].shape[2], valid=n, softmax=softmax):
                with self.assertRaisesRegex(ValueError, why):
                    args = (x, e, *kv, cos, sin, kw, n)
                    mk.stack(
                        *args, cfg=cfg, tiling=tiling, softmax=softmax, interpret=True
                    )

    def test_odd_tile_counts(self):
        """Three QKV weight tiles (the ring's parity runs on across row tiles), one
        tile a phase-C projection (each stream's tile 0 goes into the slot the
        previous stream just read), four phase-C row tiles (x slots and prefetched
        inputs reused) and four MLP output tiles (an x slot is refilled only after
        its write-back). Eager DMAs land at start, deferred ones at their wait: each
        order exposes one hazard."""
        tiling = Tiling(
            qkv_rows=128,
            mlp_rows=64,
            cols=512,
            block_q=128,
            block_kv=256,
            sub_kv=128,
            down_cols=128,
        )
        for dma in ("eager", "on_wait"):
            with self.subTest(dma=dma):
                self._run(tiling=tiling, dma=dma)

    def test_v_staging_reuse(self):
        """Four phase-A tiles a projection (cols 128), so the v staging slots are
        reused inside the loop: their old sends are waited before the slot is
        written, in both DMA orders."""
        tiling = dataclasses.replace(_tiling(), cols=128)
        for dma in ("eager", "on_wait"):
            with self.subTest(dma=dma):
                self._run(tiling=tiling, dma=dma)


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestLowering(CustomTestCase):
    def _lowered(self, tiling, trace=0):
        """The module text of ``kernel.stack`` lowered for a TPU7x target on CPU."""
        from sglang_tpu.pallas_export import tpu_info_for_cpu_export

        case = _case()
        cfg, st, x, e, k2, v2, cos, sin, valid, _, _ = case
        weights = mk.pack_kernel_weights(st, cfg, tiling)

        def fn(x, e, k2, v2, cos, sin, *w):
            w = dict(zip(mk.KERNEL_WEIGHTS, w))
            return mk.stack(
                x, e, k2, v2, cos, sin, w, valid, cfg=cfg, tiling=tiling, trace=trace
            )

        args = (x, _e8(e, cfg), _heads_major(k2, cfg), _heads_major(v2, cfg), cos, sin)
        args += tuple(weights[n] for n in mk.KERNEL_WEIGHTS)
        with (
            unittest.mock.patch(
                "sglang_tpu.pallas_export.get_pallas_tpu_device_kind",
                return_value="TPU7x",
            ),
            tpu_info_for_cpu_export(),
        ):
            lowered = jax.jit(fn).trace(*args).lower(lowering_platforms=("tpu",))
        return lowered.as_text()

    def test_check_flags_reach_the_compiler(self):
        """dma_bounds_checks=False and semaphore_checks=False each add their one
        Mosaic compiler flag to the kernel's custom call and change nothing else
        (interpret mode does not read compiler parameters); trace 2 adds the
        kernel's xprof regions."""
        import re

        base = self._lowered(_tiling())
        for field, flag in (
            ("dma_bounds_checks", "disable_bounds_checks"),
            ("semaphore_checks", "disable_semaphore_checks"),
        ):
            with self.subTest(field):
                key = re.compile(r",\s*\\22" + flag + r"\\22:\s*true")
                self.assertIsNone(key.search(base))
                text = self._lowered(dataclasses.replace(_tiling(), **{field: False}))
                self.assertEqual(len(key.findall(text)), 1)
                self.assertEqual(key.sub("", text), base)
        self.assertNotEqual(self._lowered(_tiling(), trace=2), base)


def _child_run(mesh, out, case, tiling=None, keys=(64,), branch_text=None):
    """One interpreted kernel call in a child process with several host devices
    (``_on_devices``); saves the output to ``out`` and returns its summary.

    ``mesh``: 1 (no mesh), ``[d]`` (a ``("sp",)`` mesh of ``d`` devices, as
    ``kernel.stack`` is called under shard_map) or ``[c, d]`` (``op.sharded_stack``
    over a ``("cfg", "sp")`` mesh: CFG group ``c`` runs the prompt of
    ``branch_text[c]`` real text rows, the same rows and weights). ``keys``: each
    sp device's (or CFG group's) cross-key count."""
    import functools

    from jax.sharding import Mesh
    from jax.sharding import PartitionSpec as P

    from sglang_tpu.multimodal_gen.wan.megakernel import op

    tiling = dataclasses.replace(_tiling(), cross_step=2, **(tiling or {}))
    interp = pltpu.InterpretParams(detect_races=True, dma_execution_mode="on_wait")
    texts = branch_text or [case.get("text_real")]
    cases = [_case(**{**case, "text_real": t}) for t in texts]
    cfg, st, x, e, k2, v2, cos, sin, valid, want, gold = cases[0]
    weights = mk.pack_kernel_weights(st, cfg, tiling)
    w = [weights[n] for n in mk.KERNEL_WEIGHTS]
    kv = [(_heads_major(c[4], cfg), _heads_major(c[5], cfg)) for c in cases]
    per = [
        _cross_keys(*kv[i if len(texts) > 1 else 0], (k,)) for i, k in enumerate(keys)
    ]
    key_counts, key_weights = (jnp.concatenate(a) for a in zip(*per))
    with _semaphores_checked():
        if mesh == 1:
            got = mk.stack(
                x,
                _e8(e, cfg),
                *kv[0],
                cos,
                sin,
                dict(zip(mk.KERNEL_WEIGHTS, w)),
                valid,
                key_counts[0],
                key_weights,
                cfg=cfg,
                tiling=tiling,
                interpret=interp,
            )
        elif len(mesh) == 1:
            devices = mesh[0]

            def body(x_, c_, s_, e_, k_, v_, keys_, kw_, *w_):
                return mk.stack(
                    x_,
                    e_,
                    k_,
                    v_,
                    c_,
                    s_,
                    dict(zip(mk.KERNEL_WEIGHTS, w_)),
                    valid,
                    keys_[0],
                    kw_,
                    cfg=cfg,
                    tiling=tiling,
                    axis="sp",
                    devices=devices,
                    interpret=interp,
                )

            specs = (P("sp"),) * 3 + (P(),) * 3 + (P("sp"),) * 2 + (P(),) * len(w)
            f = jax.shard_map(
                body,
                mesh=Mesh(np.asarray(jax.devices()[:devices]), ("sp",)),
                in_specs=specs,
                out_specs=P("sp"),
                check_vma=False,
            )
            got = jax.jit(f)(
                x, cos, sin, _e8(e, cfg), *kv[0], key_counts, key_weights, *w
            )
        else:
            groups, devices = mesh
            # op.local_stack calls kernel.stack: here in interpret mode.
            mk.stack = functools.partial(mk.stack, interpret=interp)
            m = Mesh(
                np.asarray(jax.devices()[: groups * devices]).reshape(mesh), op.AXES
            )
            f = jax.jit(op.sharded_stack(m, cfg, tiling, devices))
            got = f(
                jnp.concatenate([x] * groups),
                jnp.concatenate([cos] * groups),
                jnp.concatenate([sin] * groups),
                _e8(e, cfg),
                jnp.concatenate([k for k, _ in kv]),
                jnp.concatenate([v for _, v in kv]),
                key_counts,
                key_weights,
                jnp.asarray([valid], jnp.int32),
                *w,
            )
        got = np.asarray(got.astype(jnp.float32))
    np.save(out, got)
    return {
        "err": _rel(got, gold, valid),
        "ref_err": _rel(want, gold, valid),
        "races": _races_found(),
        "keys": [int(k) for k in key_counts],
        "finite": bool(np.isfinite(got).all()),
    }


def _on_devices(devices: int, runs: list, timeout: int = 1800) -> list:
    """``_child_run(**run)`` for each run in a child process with ``devices`` host
    devices; returns each run's summary with its output (``"got"``)."""
    with tempfile.TemporaryDirectory() as directory:
        runs = [
            {**run, "out": os.path.join(directory, f"{i}.npy")}
            for i, run in enumerate(runs)
        ]
        script = textwrap.dedent(f"""
            import json, os, sys, types, unittest
            os.environ["XLA_FLAGS"] = "--xla_force_host_platform_device_count={devices}"
            os.environ["JAX_PLATFORMS"] = "cpu"
            sys.path.insert(0, {_REPO_ROOT!r})
            sys.path.insert(0, {os.path.dirname(__file__)!r})
            import test_diffusion_tpu_wan_megakernel as t
            runs = json.loads(sys.argv[1])
            print("RESULT " + json.dumps([t._child_run(**run) for run in runs]))
        """)
        out = subprocess.run(
            [sys.executable, "-c", script, json.dumps(runs)],
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        line = next(
            (ln for ln in out.stdout.splitlines() if ln.startswith("RESULT ")), None
        )
        if line is None:
            raise AssertionError(out.stdout[-2000:] + out.stderr[-4000:])
        results = json.loads(line[len("RESULT ") :])
        for run, result in zip(runs, results):
            result["got"] = np.load(run["out"])
        return results


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestKernelInterpretMultiDevice(CustomTestCase):
    """Two layers over two devices of 256 rows (Ulysses exchange, bulk head
    streaming, races and semaphores watched), and a 2 x 2 ("cfg", "sp") mesh."""

    CASE = dict(layers=2, devices=2, text_len=256, text_real=40, valid_pad=6)
    TRIMMED_CASE = {**CASE, "rows": 512, "valid_pad": 152}

    @classmethod
    def setUpClass(cls):
        one_device = {**cls.CASE, "devices": 1, "rows": 512}
        trim_tiling = {**_OPTIONS, "block_q": 256, "block_kv": 128, "sub_kv": 128}
        cls.results = _on_devices(
            2,
            [
                dict(mesh=[2], case=cls.CASE, keys=(64, 128)),
                dict(mesh=[2], case=cls.CASE, keys=(64, 64)),
                dict(mesh=[2], case=cls.CASE, keys=(64, 64), tiling=_OPTIONS),
                dict(mesh=1, case=one_device, keys=(64,)),
                dict(
                    mesh=[2], case=cls.TRIMMED_CASE, keys=(64, 64), tiling=trim_tiling
                ),
                dict(
                    mesh=[2],
                    case=cls.TRIMMED_CASE,
                    keys=(64, 64),
                    tiling={**trim_tiling, "block_q_last": 128},
                ),
            ],
        )

    def test_two_devices_bulk_exchange(self):
        """A zero-padded prompt, with each device's own cross keys: 64 on device 0,
        128 on device 1 (one kernel, a code path a device), its heads in steps of
        two; the f32 model's error is the bf16 reference's own."""
        r = self.results[0]
        self.assertEqual((r["races"], r["keys"], r["finite"]), (False, [64, 128], True))
        self.assertLess(r["err"], 1.1 * r["ref_err"] + 1e-4)

    def test_two_devices_trimmed_last_query_tile(self):
        """Trimming the last query tile on rank P - 1 over two ranks and two
        layers (two query tiles a rank, so the last rank owns both a full tile
        and the trimmed tail) matches the untrimmed kernel bit for bit on every
        real row with no races or leaked semaphores."""
        untrimmed, trimmed = self.results[4], self.results[5]
        valid = (
            self.TRIMMED_CASE["devices"] * self.TRIMMED_CASE["rows"]
            - self.TRIMMED_CASE["valid_pad"]
        )
        self.assertEqual((trimmed["races"], trimmed["finite"]), (False, True))
        _same_bits(self, trimmed["got"][:valid], untrimmed["got"][:valid])

    def test_two_devices_match_one_device(self):
        """Each row's arithmetic is the same whichever device holds it: the
        two-device output is the one-device output of the same rows bit for bit."""
        _same_bits(self, self.results[1]["got"], self.results[3]["got"])

    def test_layout_options_on_two_devices(self):
        """Every layout option at once (pipelined epilogues, up_chunks 8, masked
        score tiles, zero-ahead sums) beside the remote exchange: the default
        layout's two-device output bit for bit."""
        self.assertFalse(self.results[2]["races"])
        _same_bits(self, self.results[2]["got"], self.results[1]["got"])

    def test_four_devices_match_one_device(self):
        """Ulysses 4 (8 heads, two a device: every owner but one parks a head in
        ``kv_mine``, a slot a peer, for phase B), three layers (the third reuses
        the first's exchange buffers), every row real (two full key tiles, so the
        order of the sums shows): the one-device output of the same rows bit for
        bit."""
        case = dict(layers=3, devices=4, heads=8, rows=128, text_len=64, valid_pad=0)
        four, one = _on_devices(
            4,
            [
                dict(mesh=[4], case=case, keys=(64,) * 4),
                dict(mesh=1, case={**case, "devices": 1, "rows": 512}, keys=(64,)),
            ],
        )
        self.assertFalse(four["races"])
        _same_bits(self, four["got"], one["got"])

    def test_cfg_sp_mesh_through_op(self):
        """``op.sharded_stack`` over a 2 x 2 ("cfg", "sp") mesh, a different prompt
        a CFG group (40 real text rows: 64 keys; 100: 128): each group's rows are
        that prompt's two-device ``sp`` output bit for bit."""
        case = {**self.CASE, "text_real": None}
        branch_text = [40, 100]
        mesh_run, *branches = _on_devices(
            4,
            [dict(mesh=[2, 2], case=case, keys=(64, 128), branch_text=branch_text)]
            + [
                dict(mesh=[2], case={**case, "text_real": t}, keys=(k, k))
                for t, k in zip(branch_text, (64, 128))
            ],
        )
        self.assertEqual(mesh_run["keys"], [64, 128])
        rows = mesh_run["got"].shape[0] // 2
        for c, branch in enumerate(branches):
            with self.subTest(cfg=c):
                _same_bits(
                    self, mesh_run["got"][c * rows : (c + 1) * rows], branch["got"]
                )
        self.assertFalse(np.array_equal(branches[0]["got"], branches[1]["got"]))


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestPack(CustomTestCase):
    def _model(self, cfg, raws):
        """Blocks with sglang's ``WanTransformerBlock`` attribute names around
        ``raws``' tensors (bf16; the tables f32)."""
        import torch

        def lin(name):
            return types.SimpleNamespace(
                weight=torch.from_numpy(raws_[name + ".weight"]).to(torch.bfloat16),
                bias=torch.from_numpy(raws_[name + ".bias"]).to(torch.bfloat16),
            )

        def norm(name, bias=False):
            n = types.SimpleNamespace(
                weight=torch.from_numpy(raws_[name + ".weight"]).to(torch.bfloat16),
                variance_epsilon=1e-6,
            )
            if bias:
                n.bias = torch.from_numpy(raws_[name + ".bias"]).to(torch.bfloat16)
            return n

        blocks = []
        for raws_ in raws:
            b = types.SimpleNamespace(
                to_q=lin("attn1.to_q"),
                to_k=lin("attn1.to_k"),
                to_v=lin("attn1.to_v"),
                to_out=lin("attn1.to_out.0"),
                norm_q=norm("attn1.norm_q"),
                norm_k=norm("attn1.norm_k"),
                self_attn_residual_norm=types.SimpleNamespace(
                    norm=norm("norm2", bias=True)
                ),
                attn2=types.SimpleNamespace(
                    to_q=lin("attn2.to_q"),
                    to_k=lin("attn2.to_k"),
                    to_v=lin("attn2.to_v"),
                    to_out=lin("attn2.to_out.0"),
                    norm_q=norm("attn2.norm_q"),
                    norm_k=norm("attn2.norm_k"),
                ),
                ffn=types.SimpleNamespace(
                    fc_in=lin("ffn.net.0.proj"), fc_out=lin("ffn.net.2")
                ),
                scale_shift_table=torch.from_numpy(raws_["scale_shift_table"]).float(),
                to=lambda device: None,  # pack_blocks' host staging: CPU already
            )
            blocks.append(b)
        return types.SimpleNamespace(
            blocks=blocks, num_attention_heads=cfg.heads, text_len=cfg.text_len
        )

    def setUp(self):
        self.cfg = ref.small_config(layers=2, heads=4, ffn=1024, text_len=64)
        rng = np.random.default_rng(3)
        self.raws = [ref.random_layer(self.cfg, rng) for _ in range(self.cfg.layers)]

    def test_pack_matches_reference_layout(self):
        """pack.pack_blocks (torch, sglang module attributes) == reference + kernel layout."""
        import torch

        from sglang_tpu.multimodal_gen.wan.megakernel import pack

        cfg, tiling = self.cfg, _tiling()
        model = self._model(cfg, self.raws)

        def bf(v):
            return np.asarray(
                torch.from_numpy(np.asarray(v, np.float32)).to(torch.bfloat16).float()
            )

        raws16 = [
            {k: (bf(v) if k != "scale_shift_table" else v) for k, v in r.items()}
            for r in self.raws
        ]
        st = ref.stack_layers([ref.pack_layer(r, cfg) for r in raws16])
        got = pack.pack_blocks(model, cfg, tiling.cols, down_cols=tiling.down_cols)
        want = mk.pack_kernel_weights(st, cfg, tiling)
        self.assertEqual(pack.WEIGHT_ORDER, mk.KERNEL_WEIGHTS)
        for name in pack.WEIGHT_ORDER:
            with self.subTest(name=name):
                a = got[name].float().numpy()
                b = np.asarray(jnp.asarray(want[name]).astype(jnp.float32))
                self.assertEqual(a.shape, b.shape)
                np.testing.assert_array_equal(a, b)
        np.testing.assert_array_equal(
            pack.modulation_tables(model).numpy(), st["table"]
        )

    def test_frees_the_packed_projections(self):
        """Exactly the eight packed projections' weights are emptied: biases,
        norms, tables and the cross-attention K/V projections (``pack.cross_kv``
        reads them every request) stay."""
        import torch

        from sglang_tpu.multimodal_gen.wan.megakernel import pack

        cfg, tiling = self.cfg, _tiling()
        kept = self._model(cfg, self.raws)
        model = self._model(cfg, self.raws)
        pack.pack_blocks(model, cfg, tiling.cols, down_cols=tiling.down_cols)
        freed = {
            "to_q.weight",
            "to_k.weight",
            "to_v.weight",
            "to_out.weight",
            "attn2.to_q.weight",
            "attn2.to_out.weight",
            "ffn.fc_in.weight",
            "ffn.fc_out.weight",
        }

        def tensors(module, prefix=""):
            for key, value in vars(module).items():
                if isinstance(value, torch.Tensor):
                    yield prefix + key, value
                elif isinstance(value, types.SimpleNamespace):
                    yield from tensors(value, f"{prefix}{key}.")

        for b, b_kept in zip(model.blocks, kept.blocks):
            old = dict(tensors(b_kept))
            for name, t in tensors(b):
                with self.subTest(name=name):
                    if name in freed:
                        self.assertEqual(t.numel(), 0)
                    else:
                        self.assertTrue(torch.equal(t, old[name]))


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestCrossKeys(CustomTestCase):
    """pack.cross_keys: the keys a zero-padded prompt's cross-attention attends to."""

    def kv(self, n, T=512):
        """Random ``[L, heads, T, D]`` K/V whose rows from ``n`` on repeat the last."""
        import torch

        g = torch.Generator().manual_seed(n)
        k, v = (torch.randn(2, 3, T, 16, generator=g).bfloat16() for _ in range(2))
        k[:, :, n:], v[:, :, n:] = k[:, :, -1:], v[:, :, -1:]
        return k, v

    def test_counts_and_weights(self):
        import torch

        from sglang_tpu.multimodal_gen.wan.megakernel import pack

        cases = {  # distinct rows -> keys, the copies' leading weights
            40: (64, [8, 16, 64, 128, 256, 0]),  # 472's binary digits, then 0
            1: (64, [1, 2, 4, 8, 16, 32, 64, 128, 256, 0]),
            64: (128, [64, 128, 256, 0]),  # exactly a count: the next one up
            62: (64, [225, 225]),  # 450 has 4 digits for 2 copies: equal shares
            98: (128, [2, 4, 8, 16, 128, 256, 0]),
            300: (512, [1, 1]),  # above every count: every row, weights 1
        }
        for n, (want, lead) in cases.items():
            with self.subTest(n=n):
                k, v = self.kv(n)
                keys, w = pack.cross_keys(k, v, (64, 128, 256))
                self.assertEqual(keys.dtype, torch.int32)
                self.assertEqual((w.dtype, tuple(w.shape)), (torch.float32, (512, 1)))
                self.assertEqual(int(keys[0]), want)
                w = w[:want, 0].double()
                self.assertEqual(w[:n].tolist(), [1.0] * n)
                self.assertEqual(w[n : n + len(lead)].tolist(), lead)
                self.assertEqual(float(w.sum()), 512.0)
                # The weighted softmax over the first keys rows is the all-rows one.
                q = torch.randn(3, 5, 16, dtype=torch.float64)

                def attend(k_, v_, w_):
                    s = torch.einsum("hqd,hkd->hqk", q, k_.double())
                    p = torch.exp(s - s.amax(-1, keepdim=True)) * w_
                    return (
                        torch.einsum("hqk,hkd->hqd", p, v_.double())
                        / p.sum(-1)[..., None]
                    )

                torch.testing.assert_close(
                    attend(k[0, :, :want], v[0, :, :want], w),
                    attend(k[0], v[0], torch.ones(512, dtype=torch.float64)),
                    rtol=1e-12,
                    atol=1e-12,
                )

    def test_only_equal_rows_collapse(self):
        """Rows are compared exactly: a differing padding row ends the repeated run."""
        from sglang_tpu.multimodal_gen.wan.megakernel import pack

        k, v = self.kv(40)
        v[1, 2, 100, 5] += 1  # rows 101.. still repeat: 128 keys
        self.assertEqual(int(pack.cross_keys(k, v, (64, 128))[0][0]), 128)
        k[0, 0, 511, 0] += 1  # the last row is unique: every row
        keys, w = pack.cross_keys(k, v, (64, 128))
        self.assertEqual(int(keys[0]), 512)
        self.assertEqual(w.unique().tolist(), [1.0])

    def test_counts_upload(self):
        """The counts go up through sglang_tpu.host_upload.upload (torch_tpu copies
        the host bytes during the call, without waiting for queued work)."""
        import torch

        from sglang_tpu import host_upload
        from sglang_tpu.multimodal_gen.wan.megakernel import pack

        uploads = []

        def upload(t, device):
            uploads.append((t.tolist(), t.device.type, torch.device(device).type))
            return t.to(device)

        k, v = self.kv(40)
        with unittest.mock.patch.object(host_upload, "upload", upload):
            keys, _ = pack.cross_keys(k, v, (64, 128, 256))
        self.assertEqual(uploads, [([64, 128, 256, 512], "cpu", "cpu")])
        self.assertEqual(int(keys[0]), 64)


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestTiling(CustomTestCase):
    def test_production_shape(self):
        Tiling().check(8192, 4, 5120, 13824, 40)
        opts = Tiling(pipelined_epilogues=True)
        for devices in (4, 2, 1):  # 4 / 2 / 1 chips (the staging tile fits VMEM)
            opts.check(32768 // devices, devices, 5120, 13824, 40)
        self.assertEqual(opts.opt_suffix(), "_pe")
        self.assertEqual(Tiling(dma_bounds_checks=False).opt_suffix(), "_nb")
        self.assertEqual(
            Tiling(pipelined_epilogues=True, dma_bounds_checks=False).opt_suffix(),
            "_pe_nb",
        )
        more = Tiling(
            dma_bounds_checks=False,
            semaphore_checks=False,
            **_OPTIONS,
        )
        self.assertEqual(more.opt_suffix(), "_pe_nb_ns_ms_za_up8")
        for devices in (4, 2, 1):
            more.check(32768 // devices, devices, 5120, 13824, 40)

    def test_for_tokens(self):
        """Rows a device and attention tiles a token count runs with."""
        from sglang_tpu.multimodal_gen.wan.megakernel.tiling import for_tokens

        cases = {  # (tokens, devices) -> rows a device, block_q, block_kv, sub_kv
            (21 * 30 * 52, 4): (8192, 8192, 1024, 512),  # 832x480x81
            (21 * 30 * 52, 8): (4096, 4096, 2048, 1024),  # CFG 1 x Ulysses 8
            (21 * 45 * 80, 4): (19456, 9728, 1024, 512),  # 1280x720x81: 2.9% padding
            (21 * 45 * 80, 8): (10240, 10240, 1024, 512),
            (5 * 30 * 52, 4): (2048, 2048, 2048, 1024),  # 832x480x17
            (4 * 23 * 1024 - 100, 4): (
                24576,
                8192,
                1024,
                512,
            ),  # 23 x 1024 splits 1024s
        }
        for (tokens, devices), want in cases.items():
            with self.subTest(tokens=tokens, devices=devices):
                tiling, rows = for_tokens(
                    tokens, devices, Tiling(pipelined_epilogues=True)
                )
                got = (rows, tiling.block_q, tiling.block_kv, tiling.sub_kv)
                self.assertEqual(got, want)
                self.assertTrue(tiling.pipelined_epilogues)
                self.assertGreaterEqual(rows * devices, tokens)
                tiling.check(rows, devices, 5120, 13824, 40)
        t4, _ = for_tokens(21 * 45 * 80, 4, Tiling(pipelined_epilogues=True))
        self.assertEqual(t4.block_q_last, 7680)
        t8, _ = for_tokens(21 * 45 * 80, 8, Tiling(pipelined_epilogues=True))
        self.assertEqual(t8.block_q_last, 4096)
        t480, _ = for_tokens(21 * 30 * 52, 4, Tiling(pipelined_epilogues=True))
        self.assertEqual(t480.block_q_last, 0)

    def test_rejects_misfit(self):
        with self.assertRaises(ValueError):
            Tiling().check(1024, 4, 5120, 13824, 40)  # rows below the query tile
        big = Tiling(block_q=19456, block_kv=512, sub_kv=512)
        with self.assertRaises(
            ValueError
        ):  # phase B over VMEM (fails to compile on v7x)
            big.check(19456, 4, 5120, 13824, 40)
        Tiling(block_q=19456, block_kv=512, sub_kv=256).check(19456, 4, 5120, 13824, 40)
        with self.assertRaises(ValueError):  # phases C and C2 over VMEM
            Tiling(mlp_rows=2048).check(8192, 4, 5120, 13824, 40)
        for counts in ((64, 40), (128, 64), (64, 72)):  # ascending multiples of 16
            with self.assertRaises(ValueError):
                Tiling(cross_keys=counts).check(8192, 4, 5120, 13824, 40)
        with self.assertRaises(ValueError):
            Tiling(cross_step=3).check(8192, 4, 5120, 13824, 40)
        for n in (0, 3, 128):  # chunks of 16k rows of the 1,024-row tiles
            with self.assertRaisesRegex(ValueError, "chunks of 16k rows"):
                Tiling(pipelined_epilogues=True, up_chunks=n).check(
                    8192, 4, 5120, 13824, 40
                )
        with self.assertRaisesRegex(ValueError, "needs pipelined_epilogues"):
            Tiling(up_chunks=8).check(8192, 4, 5120, 13824, 40)
        with self.assertRaisesRegex(ValueError, "2 heads or more a device"):
            Tiling().check(4096, 8, 1024, 13824, 8)  # one head a device
        with self.assertRaisesRegex(ValueError, "dividing 1536 and 8960"):
            Tiling().check(8192, 4, 1536, 8960, 12)  # Wan2.1-T2V-1.3B
        for hidden, heads in ((5120, 80), (128 * 136, 136)):  # 64-dim, 136 heads
            with self.assertRaisesRegex(ValueError, "heads of 128 dims"):
                Tiling().check(8192, 4, hidden, 13824, heads)
        for tiling, rows, devices, why in (
            (Tiling(qkv_rows=96), 12288, 4, "multiples of 64"),
            (Tiling(block_kv=3072), 8192, 4, "block_kv must divide"),
            (Tiling(sub_kv=768), 8192, 4, "sub_kv must divide"),
            (Tiling(down_cols=384), 8192, 4, "down_cols must divide"),
            (Tiling(), 8192, 3, "3 devices must divide 40 heads"),
            (Tiling(block_q=4096, block_q_last=4096), 8192, 4, "block_q_last must be"),
            (Tiling(block_q=4096, block_q_last=500), 8192, 4, "block_q_last must be"),
            (
                Tiling(block_q=8192, block_q_last=4096),
                8192,
                1,
                "at least two query tiles",
            ),
        ):
            with self.subTest(why), self.assertRaisesRegex(ValueError, why):
                tiling.check(rows, devices, 5120, 13824, 40)
        up8 = Tiling(pipelined_epilogues=True, up_chunks=8)
        self.assertEqual(up8.opt_suffix(), "_pe_up8")
        for devices in (4, 2, 1):
            up8.check(32768 // devices, devices, 5120, 13824, 40)


@unittest.skipUnless(_HAS_JAX, _SKIP)
class TestOp(CustomTestCase):
    def test_name_and_partition_specs(self):
        """``op.build_stack_op`` registers one op a (CFG, Ulysses, tiling, trace)
        over a ("cfg", "sp") mesh: rows split over every device, a CFG group's text
        side (K2/V2, keys, key weights) over its group, the rest replicated, in
        the kernel's operand order; the op passes its arguments on in that order.
        torch_tpu, the export and the shard_map are stand-ins."""
        import inspect

        import torch
        from jax.sharding import Mesh
        from jax.sharding import PartitionSpec as P

        from sglang_tpu.multimodal_gen.wan.megakernel import op

        meshes, exported = [], {}

        def get_pallas_mesh(axes, shape):
            meshes.append((axes, shape))
            return Mesh(np.asarray(jax.devices()[:1]).reshape(1, 1), axes)

        def export(name, function, **kwargs):
            exported.update(kwargs, name=name, function=function)
            return "op"

        pallas = types.ModuleType("torch_tpu._internal.pallas")
        pallas.get_pallas_mesh = get_pallas_mesh
        pallas_jax_op = types.ModuleType("sglang_tpu.pallas_jax_op")
        pallas_jax_op.cpu_export_jax_op = export
        tiling = Tiling(
            block_q=8192,
            block_kv=1024,
            sub_kv=512,
            dma_bounds_checks=False,
            semaphore_checks=False,
            **_OPTIONS,
        )
        with (
            unittest.mock.patch.dict(
                sys.modules,
                {
                    "torch_tpu": types.ModuleType("torch_tpu"),
                    "torch_tpu._internal": types.ModuleType("torch_tpu._internal"),
                    "torch_tpu._internal.pallas": pallas,
                    "sglang_tpu.pallas_jax_op": pallas_jax_op,
                },
            ),
            unittest.mock.patch.object(
                torch, "tpu", types.SimpleNamespace(pallas=pallas), create=True
            ),
            unittest.mock.patch.object(
                op, "sharded_stack", lambda *a, **k: lambda *args: args
            ),
        ):
            self.assertEqual(op.build_stack_op(ref.Config(), 2, 4, tiling, 2), "op")
            full_exported = dict(exported)
            trimmed = dataclasses.replace(tiling, block_q_last=4096)
            self.assertEqual(op.build_stack_op(ref.Config(), 2, 4, trimmed, 2), "op")
            trimmed_exported = dict(exported)
        self.assertEqual(meshes, [(("cfg", "sp"), (2, 4))] * 2)
        self.assertEqual(
            full_exported["name"],
            "sglang_tpu_pallas::wan_stack_cfg2_sp4_L40_q8192_kv1024_s512_r1024x1024"
            "_pe_nb_ns_ms_za_up8_tr2",
        )
        self.assertEqual(
            trimmed_exported["name"],
            "sglang_tpu_pallas::wan_stack_cfg2_sp4_L40_q8192_ql4096_kv1024_s512_r1024x1024"
            "_pe_nb_ns_ms_za_up8_tr2",
        )
        rows, branch, rep = P(("cfg", "sp")), P("cfg"), P()
        self.assertEqual(
            full_exported["input_partition_specs"],
            (rows,) * 3 + (rep,) + (branch,) * 4 + (rep,) * 8,
        )
        self.assertEqual(full_exported["output_partition_specs"], (rows,))
        names = list(inspect.signature(full_exported["function"]).parameters)
        self.assertEqual(
            names,
            ["x", "cos", "sin", "e", "k2", "v2", "keys", "key_weights", "valid"]
            + list(mk.KERNEL_WEIGHTS),
        )
        self.assertEqual(full_exported["function"](*names), tuple(names))


if __name__ == "__main__":
    unittest.main()
