# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the DeepSeek-V4.1 fused EP wiring (SGLANG_TPU_DSV41_FUSED_EP).

sglang_tpu/models/deepseek_v41/fused_ep_op.py converts the FP4 experts in the
gmm layout (see fused_ep.py) into fused_ep_moe_v2 operands at load and sets
each prepared layer's ``mlp.dp_local_forward``, through which the non-CUDA
DeepSeek V4 decoder layer replaces its DP gather -> gmm_v2 -> all-reduce ->
scatter by gate on local rows -> one fused EP op -> + TP1 shared expert.
Nothing here needs a TPU: torch_tpu's mesh and op export are replaced by a CPU
JAX mesh and an eager runner that hands the op body the global arrays
torch_tpu would, and the kernel by dsv41_fused_ep_reference.reference_moe
(fused_ep_op.kernel_override).

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
"""

import ast
import copy
import functools
import inspect
import os
import re
import sys
import types
import zlib
from types import SimpleNamespace

# CPU JAX (bit-exact checks as CPU XLA computes them; the chip is torch_tpu's)
# with four virtual devices for the EP meshes; no effect once JAX is initialized.
if "jax" not in sys.modules:
    os.environ["JAX_PLATFORMS"] = "cpu"
    if "device_count" not in os.environ.get("XLA_FLAGS", ""):
        os.environ["XLA_FLAGS"] = (
            os.environ.get("XLA_FLAGS", "")
            + " --xla_force_host_platform_device_count=4"
        ).strip()

import numpy as np
import pytest

try:
    from sglang.test.ci.ci_register import register_tpu_ci
except ImportError:  # minimal env without SGLang's runtime dependencies

    def register_tpu_ci(*_args, **_kwargs):
        return None


# The TPU unit lane has jax and ml_dtypes; the CPU lane does not.
register_tpu_ci(est_time=30, suite="stage-a-test-tpu-unit", chips=1)

jax = pytest.importorskip("jax")
pytest.importorskip("ml_dtypes")
torch = pytest.importorskip("torch")

import dsv41_fused_ep_reference as ref  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from sglang_tpu.models.deepseek_v41 import fused_ep as fe  # noqa: E402
from sglang_tpu.models.deepseek_v41 import fused_ep_op as op_mod  # noqa: E402
from sglang_tpu.models.deepseek_v41 import hooks as dsv41_hooks  # noqa: E402

FP4_X2 = torch.float4_e2m1fn_x2
IMAGE_TOKEN_ID = 7
# Tiny served structure: H and the padded intermediate are one 512 block each,
# the logical intermediate is padded inside each gate/up half like V4.1's.
E, H, I, TOPK, SCALE = 4, 512, 384, 2, 1.5
IP = 512
SHARED_I = 64


# --------------------------------------------------------------------------- #
# gmm-layout experts and an independent decode of the gmm layout.
# --------------------------------------------------------------------------- #
def _checkpoint_experts(num_experts, hidden, inter, seed):
    """Block-32 MXFP4 experts as SGLang's loader leaves them (as in
    test_dsv41_fused_ep_weights.py)."""
    rng = np.random.default_rng(seed)
    w13 = rng.integers(0, 256, (num_experts, 2 * inter, hidden // 2), dtype=np.uint8)
    w2 = rng.integers(0, 256, (num_experts, hidden, inter // 2), dtype=np.uint8)
    e13 = rng.integers(117, 122, (num_experts, 2 * inter, hidden // 32), dtype=np.uint8)
    e2 = rng.integers(117, 122, (num_experts, hidden, inter // 32), dtype=np.uint8)
    return (
        torch.from_numpy(w13),
        ref.e8m0_to_float32(e13),
        torch.from_numpy(w2),
        ref.e8m0_to_float32(e2),
    )


_GMM_CACHE = {}


def _gmm_prepared(num_experts, hidden, inter):
    """The real gmm preparation on random checkpoint experts -> numpy tensors."""
    key = (num_experts, hidden, inter)
    if key not in _GMM_CACHE:
        ckpt = _checkpoint_experts(*key, seed=zlib.crc32(repr(key).encode()) % 1000)
        out = ref.run_gmm_prep(*(t.clone() for t in ckpt))
        _GMM_CACHE[key] = {k: v.numpy() for k, v in out.items()}
    return _GMM_CACHE[key]


def _gmm_layout_dequant(packed_kn, scale):
    """gmm-layout (E, K/2, N) bytes + (E, K/512, 1, N) scale -> f32 [E, K, N]
    with the preparation's own code table (independent of the code under test)."""
    lut = torch.tensor(
        ref.load_gmm_mxfp4_prep().module._FP4_E2M1_LUT, dtype=torch.float32
    )
    w_nk = torch.from_numpy(np.ascontiguousarray(packed_kn)).permute(0, 2, 1)
    low, high = (w_nk & 0x0F).long(), ((w_nk >> 4) & 0x0F).long()
    w32 = torch.stack((lut[low], lut[high]), dim=-1).flatten(-2)  # [E, N, K]
    s = torch.from_numpy(np.ascontiguousarray(scale)).squeeze(2).permute(0, 2, 1)
    deq = (w32.unflatten(-1, (-1, 512)) * s.unsqueeze(-1)).flatten(-2)
    return deq.permute(0, 2, 1).contiguous().numpy()


def _bits(a):
    return np.asarray(a, dtype=np.float32).view(np.uint32)


def _x2_to_float4(t):
    """What torch_tpu hands JAX for a float4_e2m1fn_x2 [..., N/2] tensor:
    float4_e2m1fn [..., N], low nibble = even column (fp4_moe's convention)."""
    b = t.contiguous().view(torch.uint8).numpy()
    codes = np.stack((b & 0x0F, b >> 4), axis=-1).reshape(*b.shape[:-1], -1)
    return ref.codes_to_float4(np.ascontiguousarray(codes))


# --------------------------------------------------------------------------- #
# A V4.1 DeepseekV2MoE stand-in (duck-typed like fused_ep_op expects).
# --------------------------------------------------------------------------- #
class FakeGate(torch.nn.Module):
    def __init__(self, weight, bias, bias_vl):
        super().__init__()
        self.weight = torch.nn.Parameter(weight, requires_grad=False)
        self.e_score_correction_bias = torch.nn.Parameter(bias, requires_grad=False)
        self.e_score_correction_bias_vl = torch.nn.Parameter(
            bias_vl, requires_grad=False
        )

    def forward(self, x, gemm_output_zero_allocator=None, forward_batch=None):
        # MoEGate.forward off CUDA with the weight in the model dtype.
        return F.linear(x, self.weight, None)


class FakeShared(torch.nn.Module):
    """A replicated (TP1) clamped-SwiGLU MLP."""

    def __init__(self, gate_up, down):
        super().__init__()
        self.gate_up = torch.nn.Parameter(gate_up, requires_grad=False)
        self.down = torch.nn.Parameter(down, requires_grad=False)

    def forward(self, x):
        gate, up = F.linear(x, self.gate_up).float().chunk(2, dim=-1)
        act = F.silu(gate.clamp(max=10.0)) * up.clamp(-10.0, 10.0)
        return F.linear(act.to(x.dtype), self.down)


class FakeExperts(torch.nn.Module):
    def __init__(self, gmm, first, count):
        super().__init__()
        for name, value in gmm.items():
            local = torch.from_numpy(np.ascontiguousarray(value[first : first + count]))
            self.register_parameter(
                name, torch.nn.Parameter(local.clone(), requires_grad=False)
            )
        self.num_local_experts = count
        self.quant_method = SimpleNamespace(is_fp4_expert=True)


def _config(**overrides):
    values = dict(
        model_type="deepseek_v41",
        n_routed_experts=E,
        num_experts_per_tok=TOPK,
        norm_topk_prob=True,
        routed_scaling_factor=SCALE,
        scoring_func="sqrtsoftplus",
        swiglu_limit=10.0,
        moe_intermediate_size=I,
        hidden_size=H,
        image_token_id=IMAGE_TOKEN_ID,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class FakeMoE(torch.nn.Module):
    is_deepseek_v4 = True

    def __init__(self, config, gate, experts, shared, *, layer_id=3, tp1=True):
        super().__init__()
        self.config = config
        self.layer_id = layer_id
        self.gate = gate
        self.experts = experts
        self.shared_experts = shared
        self.routed_scaling_factor = config.routed_scaling_factor
        self.num_fused_shared_experts = 0
        self._shared_expert_tp1 = tp1
        self.is_hash = False
        self.is_nextn = False
        self.dp_local_forward = None
        from sglang.srt.layers.moe.topk import TopKConfig

        self.topk = SimpleNamespace(
            topk_config=TopKConfig(
                top_k=config.num_experts_per_tok,
                renormalize=config.norm_topk_prob,
                routed_scaling_factor=config.routed_scaling_factor,
                apply_routed_scaling_factor_on_output=False,
                scoring_func=config.scoring_func,
                layer_id=layer_id,
            ),
            # No padding bound and no expert-location dispatch, as resolved
            # outside a forward with trivial expert placement.
            routing_inputs=lambda: (None, None),
        )

    def _forward_shared_experts(self, hidden_states):
        if hidden_states.shape[0] == 0:
            return None
        return self.shared_experts(hidden_states)


def _parts(dtype, seed=0):
    g = torch.Generator().manual_seed(seed)
    gate = FakeGate(
        (torch.randn(E, H, generator=g) * 0.08).to(dtype),
        torch.randn(E, generator=g) * 0.1,
        torch.randn(E, generator=g) * 0.1,
    )
    shared = FakeShared(
        (torch.randn(2 * SHARED_I, H, generator=g) * 0.05).to(dtype),
        (torch.randn(H, SHARED_I, generator=g) * 0.05).to(dtype),
    )
    return gate, shared


def _moe(gmm, gate, shared, *, first=0, count=E, **kwargs):
    return FakeMoE(_config(), gate, FakeExperts(gmm, first, count), shared, **kwargs)


# --------------------------------------------------------------------------- #
# The current (switch off) semantics, as the TPU path computes them.
# --------------------------------------------------------------------------- #
def _current_path(moe, x, input_ids, gmm):
    """gate -> vision_topk (TPU torch fallback) -> gmm_v2 experts on the
    gmm-layout weights (dense f32 here) -> x routed_scaling_factor
    (deepseek_v2.py forward_normal, after the experts, in the activation dtype)
    -> + the TP1 shared expert, on the gathered rows."""
    from sglang.srt.multimodal.dsv41.vl_routing import vision_topk

    logits = moe.gate(x)
    topk = vision_topk(moe, logits, input_ids)
    weights, ids = topk.topk_weights, topk.topk_ids
    w1 = torch.from_numpy(
        _gmm_layout_dequant(gmm["w13_weight"], gmm["w13_weight_scale"])
    )
    w2 = torch.from_numpy(_gmm_layout_dequant(gmm["w2_weight"], gmm["w2_weight_scale"]))
    x32 = x.float()
    routed = torch.zeros_like(x32)
    for e in range(w1.shape[0]):
        coef = (weights * (ids == e)).sum(-1, keepdim=True)
        h = x32 @ w1[e]
        act = F.silu(h[:, :I].clamp(max=10.0)) * h[:, IP : IP + I].clamp(-10.0, 10.0)
        routed += coef * (act @ w2[e, :I])
    routed = routed.to(x.dtype)
    routed *= moe.routed_scaling_factor
    return routed + moe._forward_shared_experts(x)


# --------------------------------------------------------------------------- #
# torch_tpu stand-ins: CPU mesh, global-array runner, reference kernel.
# --------------------------------------------------------------------------- #
def _to_jax(t):
    if t.dtype == FP4_X2:
        return jnp.asarray(_x2_to_float4(t))
    if t.dtype == torch.bfloat16:
        return jnp.asarray(t.float().numpy()).astype(jnp.bfloat16)
    return jnp.asarray(t.numpy())


def _to_torch(a):
    if a.dtype == jnp.bfloat16:
        return torch.from_numpy(np.array(a.astype(jnp.float32))).to(torch.bfloat16)
    return torch.from_numpy(np.array(a))


def _global_args(per_rank_args, specs, mesh):
    """The global arrays torch_tpu builds from every rank's local tensors: a
    sharded operand is the concatenation of the ranks' shards in mesh order,
    a replicated one is any rank's copy (checked equal)."""
    out = []
    for i, spec in enumerate(specs):
        locals_ = [_to_jax(args[i]) for args in per_rank_args]
        if spec == P():
            for other in locals_[1:]:
                np.testing.assert_array_equal(
                    np.asarray(other, np.float32), np.asarray(locals_[0], np.float32)
                )
            value = locals_[0]
        else:
            value = jnp.concatenate(locals_, axis=0)
        out.append(jax.device_put(value, NamedSharding(mesh, spec)))
    return out


class _Exported:
    """Stands in for cpu_export_jax_op's op: one rank calls it eagerly."""

    def __init__(self, name, fn, mesh, in_specs, out_specs):
        self.name, self.fn, self.mesh = name, fn, mesh
        self.in_specs, self.out_specs = in_specs, out_specs
        self.fake = None
        self.calls = []

    def register_fake(self, fn):
        self.fake = fn

    def __call__(self, *args):
        self.calls.append(args)
        if self.mesh.shape["ep"] != 1:
            # Several emulated ranks: collect, run the body once afterwards.
            if len(self.out_specs) == 2:
                return torch.zeros_like(args[0]), torch.zeros_like(args[-1])
            return torch.zeros_like(args[0])
        out = self.fn(*_global_args([args], self.in_specs, self.mesh))
        if isinstance(out, tuple):
            return tuple(_to_torch(o) for o in out)
        return _to_torch(out)


@pytest.fixture
def cpu_op(monkeypatch):
    """Patch torch_tpu's mesh and export; returns the exports made."""
    try:
        ref.import_fused_moe_v2(isolated=True)
    except Exception as exc:  # pragma: no cover - environment dependent
        pytest.skip(f"fused_moe_v2 does not import here: {exc!r}")
    exports = []
    meshes = {}

    def get_mesh(world_size, axis_name="ep"):
        if len(jax.devices()) < world_size:
            pytest.skip(f"needs {world_size} CPU devices")
        key = (world_size, axis_name)
        if key not in meshes:
            meshes[key] = Mesh(np.asarray(jax.devices()[:world_size]), (axis_name,))
        return meshes[key]

    def export(name, fn, *, mesh, input_partition_specs, output_partition_specs):
        exported = _Exported(
            name, fn, mesh, input_partition_specs, output_partition_specs
        )
        exports.append(exported)
        return exported

    monkeypatch.setattr(op_mod, "_get_mesh", get_mesh)
    monkeypatch.setattr(op_mod, "_export_op", export)
    return exports


class ReferenceKernel:
    """fused_ep_moe_v2's contract on global arrays, computed by reference_moe."""

    def __init__(self):
        self.calls = []

    def __call__(self, x, w1, w2, w1_scale, w2_scale, gating, **kw):
        self.calls.append(dict(kw, w1=w1, w2=w2, w1_scale=w1_scale, w2_scale=w2_scale))
        out = ref.reference_moe(
            x,
            gating,
            ref.dequantize_kernel_layout(w1, w1_scale),
            ref.dequantize_kernel_layout(w2, w2_scale),
            kw["score_bias"],
            topk=kw["topk"],
            renormalize=kw["renormalize"],
            routed_scaling_factor=kw["routed_scaling_factor"],
            logical_intermediate_size=kw["logical_intermediate_size"],
        )
        return out.astype(x.dtype)


class PlacedReferenceKernel(ReferenceKernel):
    """The static-placement contract: weights in physical-slot order,
    ``expert_slot[e, 0]`` the slot of logical expert e; ``expert_load`` returns
    ``(out, load + routed rows per slot)``. Computed by undoing the placement
    and running the logical-order reference."""

    def __call__(self, x, w1, w2, w1_scale, w2_scale, gating, **kw):
        slot = kw.pop("expert_slot", None)
        load = kw.pop("expert_load", None)
        assert slot is not None and slot.shape == (gating.shape[1], 1)
        phys_of = slot[:, 0]  # logical expert -> physical slot
        self.calls.append(dict(kw, w1=w1, w2=w2, expert_slot=slot))
        # Dequantize in slot order, then gather (no gather on float4 arrays).
        out = ref.reference_moe(
            x,
            gating,
            ref.dequantize_kernel_layout(w1, w1_scale)[phys_of],
            ref.dequantize_kernel_layout(w2, w2_scale)[phys_of],
            kw["score_bias"],
            topk=kw["topk"],
            renormalize=kw["renormalize"],
            routed_scaling_factor=kw["routed_scaling_factor"],
            logical_intermediate_size=kw["logical_intermediate_size"],
        ).astype(x.dtype)
        if load is None:
            return out
        scores = jnp.sqrt(jax.nn.softplus(gating)) + kw["score_bias"]
        ids = jax.lax.top_k(scores, kw["topk"])[1]
        real = jnp.isfinite(gating).any(axis=-1)
        phys = phys_of[ids]
        hits = (phys[..., None] == jnp.arange(gating.shape[1])) & real[:, None, None]
        return out, load + hits.sum(axis=(0, 1)).astype(load.dtype)


class MaxLen:
    def __init__(self, max_len=True):
        self.max_len = max_len

    def is_max_len(self):
        return self.max_len


def _rel_rows(got, want):
    got, want = got.float(), want.float()
    return ((got - want).norm(dim=-1) / want.norm(dim=-1)).max().item()


# --------------------------------------------------------------------------- #
# Switch off: nothing registered, nothing touched.
# --------------------------------------------------------------------------- #
_LOADER = "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights"


def test_switch_off_registers_no_hook(monkeypatch):
    from sglang.srt.plugins.hook_registry import HookType

    monkeypatch.delenv("SGLANG_TPU_DSV41_FUSED_EP", raising=False)
    assert dsv41_hooks.fused_ep_hook_specs() == []
    off = dsv41_hooks.hook_specs()
    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP", "0")
    assert dsv41_hooks.hook_specs() == off

    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP", "1")
    monkeypatch.setenv("SGLANG_SHARED_EXPERT_TP1", "1")
    on = dsv41_hooks.hook_specs()
    assert on[: len(off)] == off, "the default hooks keep their order"
    assert [(t, h, ht) for t, h, ht in on[len(off) :]] == [
        (_LOADER, dsv41_hooks.prepare_tpu_dsv41_fused_ep, HookType.AFTER),
    ]


def test_missing_shared_expert_tp1_fails_at_startup(monkeypatch):
    """The switch without SGLANG_SHARED_EXPERT_TP1=1 fails while the server args
    resolve, not after the weights load; building the hook specs must not raise,
    since load_plugins would only log it and drop every TPU hook."""
    from sglang_tpu.tpu_platform import TpuSRTPlatform

    # Its DSV4 resolution-hook registration imports every TPU hook module.
    dsv4_hooks = types.ModuleType("sglang_tpu.hooks.dsv4")
    dsv4_hooks.register_tpu_dsv4_resolution_hooks = lambda: None
    monkeypatch.setitem(sys.modules, dsv4_hooks.__name__, dsv4_hooks)
    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP", "1")
    monkeypatch.delenv("SGLANG_SHARED_EXPERT_TP1", raising=False)
    assert dsv41_hooks.fused_ep_hook_specs()
    with pytest.raises(ValueError, match="needs SGLANG_SHARED_EXPERT_TP1=1"):
        TpuSRTPlatform().apply_server_args_defaults(SimpleNamespace())
    monkeypatch.setenv("SGLANG_SHARED_EXPERT_TP1", "1")
    op_mod.check_dsv41_fused_ep_env()
    monkeypatch.delenv("SGLANG_TPU_DSV41_FUSED_EP")
    monkeypatch.delenv("SGLANG_SHARED_EXPERT_TP1")
    op_mod.check_dsv41_fused_ep_env()


def test_hook_target_and_seam_exist():
    from sglang.srt.model_loader.loader import DefaultModelLoader

    assert isinstance(DefaultModelLoader.__dict__["postprocess_weights"], staticmethod)
    params = list(inspect.signature(DefaultModelLoader.postprocess_weights).parameters)
    assert params == ["model", "target_device"]
    # deepseek_v4 does not import in the minimal env; read its source instead.
    # TPU runs DeepseekV4PlatformDecoderLayer, whose MoE step is this mixin's.
    path = os.path.join(
        os.path.dirname(fe.__file__),
        *[".."] * 3,
        "python/sglang/srt/models/deepseek_v4_platform_stage.py",
    )
    with open(path) as f:
        tree = ast.parse(f.read())
    (layer,) = [
        n
        for n in tree.body
        if isinstance(n, ast.ClassDef) and n.name == "NonCudaDecoderMixin"
    ]
    (method,) = [
        n
        for n in layer.body
        if isinstance(n, ast.FunctionDef) and n.name == "_run_moe_ffn_dp_sync"
    ]
    body = ast.unparse(method)
    assert "dp_local_forward = self.mlp.dp_local_forward" in body
    assert "dp_local_forward(hidden_states, forward_batch, input_ids=input_ids)" in body


def test_hook_applies_like_the_registry_does(monkeypatch):
    """AFTER on a staticmethod, through HookRegistry itself, on a stand-in."""
    from sglang.srt.plugins.hook_registry import HookRegistry, HookType

    mod = types.ModuleType("_fake_dsv41_targets")

    class Loader:
        @staticmethod
        def postprocess_weights(model, target_device):
            model.append("postprocessed")

    mod.Loader = Loader
    monkeypatch.setitem(sys.modules, mod.__name__, mod)
    prepared = []
    monkeypatch.setattr(
        op_mod, "prepare_model_for_dsv41_fused_ep", lambda m: prepared.append(m)
    )
    saved_hooks = {k: list(v) for k, v in HookRegistry._hooks.items()}
    saved_patched = set(HookRegistry._patched)
    try:
        HookRegistry.reset()
        HookRegistry.register(
            f"{mod.__name__}.Loader.postprocess_weights",
            dsv41_hooks.prepare_tpu_dsv41_fused_ep,
            HookType.AFTER,
        )
        HookRegistry.apply_hooks()
    finally:
        HookRegistry.reset()
        HookRegistry._hooks.update(saved_hooks)
        HookRegistry._patched.update(saved_patched)

    assert isinstance(Loader.__dict__["postprocess_weights"], staticmethod)
    model = []
    Loader.postprocess_weights(model, torch.device("cpu"))
    assert model == ["postprocessed"] and prepared == []
    Loader.postprocess_weights(model, SimpleNamespace(type="tpu"))
    assert prepared == [model]

    # A refusal (unmet requirement) leaves the hooked loader step, so it fails
    # model loading and with it server start; the AFTER wrapper swallows nothing.
    def refuse(m):
        raise ValueError("SGLANG_TPU_DSV41_FUSED_EP=1 needs X")

    monkeypatch.setattr(op_mod, "prepare_model_for_dsv41_fused_ep", refuse)
    with pytest.raises(ValueError, match="SGLANG_TPU_DSV41_FUSED_EP=1 needs X"):
        Loader.postprocess_weights(model, SimpleNamespace(type="tpu"))


def test_switch_off_prepares_nothing(monkeypatch):
    monkeypatch.delenv("SGLANG_TPU_DSV41_FUSED_EP", raising=False)
    gate, shared = _parts(torch.bfloat16)
    moe = _moe(_gmm_prepared(E, H, I), gate, shared)
    before = {
        n: (p.data_ptr(), p.shape, p.dtype) for n, p in moe.experts.named_parameters()
    }
    model = torch.nn.ModuleDict({"mlp": moe})
    assert op_mod.prepare_model_for_dsv41_fused_ep(model) == 0
    assert not getattr(moe, op_mod.READY_ATTR, False)
    for name, param in moe.experts.named_parameters():
        assert (param.data_ptr(), param.shape, param.dtype) == before[name]
    assert not dict(moe.experts.named_buffers())


# --------------------------------------------------------------------------- #
# Weights.
# --------------------------------------------------------------------------- #
def test_relayout_matches_numpy_bridge():
    rng = np.random.default_rng(5)
    packed = rng.integers(0, 256, (5, 24, 40), dtype=np.uint8)
    want = ref.gmm_to_torch_fp4_x2_bytes(packed)
    got = op_mod.kpacked_to_npacked_fp4_bytes(torch.from_numpy(packed))
    np.testing.assert_array_equal(got.numpy(), want)
    as_int8 = torch.from_numpy(packed).view(torch.int8)
    for chunk in (1, 2, 3, 8):
        np.testing.assert_array_equal(
            op_mod.relayout_gmm_weight(as_int8, chunk).numpy(), want
        )
    x2 = op_mod.materialize_float4_x2(got)
    assert x2.dtype == FP4_X2 and x2.shape == got.shape
    assert x2.untyped_storage().data_ptr() != got.untyped_storage().data_ptr()
    np.testing.assert_array_equal(
        _x2_to_float4(x2).view(np.uint8), ref.unpack_kpacked_fp4_codes(packed)
    )


@pytest.mark.parametrize(
    "geometry", [(4, 1024, 768), (2, 5120, 2304)], ids=["reduced", "real"]
)
def test_prepared_layer_dequantizes_like_gmm_layout(monkeypatch, geometry):
    num_experts, hidden, inter = geometry
    ip = -(-inter // 512) * 512
    gmm = _gmm_prepared(*geometry)
    built = []
    monkeypatch.setattr(op_mod, "_build_op", lambda *key: built.append(key) or "op")
    g = torch.Generator().manual_seed(1)
    gate = FakeGate(
        torch.zeros(num_experts * 2, hidden, dtype=torch.bfloat16),
        torch.randn(num_experts * 2, generator=g),
        torch.randn(num_experts * 2, generator=g),
    )
    config = _config(
        n_routed_experts=2 * num_experts,
        hidden_size=hidden,
        moe_intermediate_size=inter,
    )
    moe = FakeMoE(
        config,
        gate,
        FakeExperts(gmm, 0, num_experts),
        FakeShared(torch.zeros(2, hidden), torch.zeros(hidden, 1)),
    )
    experts = moe.experts

    # The old tensor is freed before the float4 copy of the new one is made.
    seen = []
    materialize = op_mod.materialize_float4_x2

    def spy(packed_n):
        seen.append(
            (experts.w13_weight.numel(), experts.w2_weight.numel(), packed_n.shape)
        )
        return materialize(packed_n)

    monkeypatch.setattr(op_mod, "materialize_float4_x2", spy)
    with op_mod.kernel_override(None):
        assert op_mod.prepare_moe_layer_for_fused_ep(
            moe, ep=2, ep_rank=1, multimodal_enabled=False
        )
        assert built == [(2, TOPK, True, SCALE, inter, "ep")]
        # Idempotent.
        assert op_mod.prepare_moe_layer_for_fused_ep(
            moe, ep=2, ep_rank=1, multimodal_enabled=False
        )
        assert len(built) == 1
    assert seen[0][:2] == (0, gmm["w2_weight"].size) and seen[1][:2] == (0, 0)

    for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"):
        assert getattr(experts, name).numel() == 0, f"{name} must be freed"
    w1, w2 = getattr(experts, op_mod.W1), getattr(experts, op_mod.W2)
    s1, s2 = getattr(experts, op_mod.W1_SCALE), getattr(experts, op_mod.W2_SCALE)
    assert w1.dtype == w2.dtype == FP4_X2
    assert w1.shape == (num_experts, hidden, ip)  # float4 [E, H, 2*Ip]
    assert w2.shape == (num_experts, ip, hidden // 2)  # float4 [E, Ip, H]
    rows_h, rows_i = (
        fe.fp4_scale_rows(hidden, padded=True),
        fe.fp4_scale_rows(ip, padded=True),
    )
    assert s1.dtype == s2.dtype == torch.float32
    assert s1.shape == (num_experts * rows_h, 2 * ip)
    assert s2.shape == (num_experts * rows_i, hidden)
    rank = getattr(experts, op_mod.RANK)
    assert rank.dtype == torch.int32 and rank.tolist() == [[1]]
    assert set(dict(experts.named_buffers())) == {
        op_mod.W1,
        op_mod.W2,
        op_mod.W1_SCALE,
        op_mod.W2_SCALE,
        op_mod.RANK,
    }
    assert "_fused_ep_w1" not in experts.state_dict()

    # Same operands as fused_ep's host relayout, and bit-identical values.
    want = ref.gmm_to_fused_ep_weights(
        gmm["w13_weight"],
        gmm["w13_weight_scale"],
        gmm["w2_weight"],
        gmm["w2_weight_scale"],
    )
    f1, f2 = _x2_to_float4(w1), _x2_to_float4(w2)
    np.testing.assert_array_equal(f1.view(np.uint8), want.w1.view(np.uint8))
    np.testing.assert_array_equal(f2.view(np.uint8), want.w2.view(np.uint8))
    np.testing.assert_array_equal(_bits(s1.numpy()), _bits(want.w1_scale))
    np.testing.assert_array_equal(_bits(s2.numpy()), _bits(want.w2_scale))
    for w, s, packed, src in (
        (f1, s1.numpy(), gmm["w13_weight"], gmm["w13_weight_scale"]),
        (f2, s2.numpy(), gmm["w2_weight"], gmm["w2_weight_scale"]),
    ):
        np.testing.assert_array_equal(
            _bits(ref.dequantize_kernel_layout(w, s)),
            _bits(_gmm_layout_dequant(packed, src)),
        )


# --------------------------------------------------------------------------- #
# Eligibility.
# --------------------------------------------------------------------------- #
def _parallel(**overrides):
    values = dict(
        attn_tp_size=1,
        attn_dp_size=8,
        moe_ep_size=8,
        moe_ep_rank=3,
        pp_size=1,
        attn_cp_size=1,
        world_group=SimpleNamespace(world_size=8),
    )
    values.update(overrides)
    return SimpleNamespace(**values)


def _exec(eplb=False, redundant=0, replay=False, **overrides):
    """The server-arg defaults (ExecMoe / ExecFeatures) with these changes."""
    import msgspec

    from sglang.srt.arg_groups.fields.exec_ import ExecFeatures, ExecMoe

    moe_keys = {"expert_distribution_recorder_mode", "init_expert_location"}
    moe = {k: v for k, v in overrides.items() if k in moe_keys}
    features = {k: v for k, v in overrides.items() if k not in moe_keys}
    return SimpleNamespace(
        moe=msgspec.structs.replace(
            ExecMoe(), enable_eplb=eplb, ep_num_redundant_experts=redundant, **moe
        ),
        features=msgspec.structs.replace(
            ExecFeatures(), enable_decoder_swa_bounded_replay=replay, **features
        ),
    )


A2A_NONE = SimpleNamespace(is_none=lambda: True)


def test_global_requirements():
    check = op_mod.unmet_global_requirements
    assert check(_parallel(), _exec(), A2A_NONE) == []
    assert check(_parallel(attn_tp_size=2, attn_dp_size=4), _exec(), A2A_NONE) == [
        "attention TP size 1",
        "attention DP size == EP size (4 vs 8)",
    ]
    assert check(
        _parallel(moe_ep_size=4, world_group=SimpleNamespace(world_size=8)),
        _exec(),
        A2A_NONE,
    )[0].startswith("MoE EP size == world size")
    assert check(_parallel(), _exec(eplb=True), A2A_NONE) == [
        "EPLB and redundant experts off"
    ]
    # Decoder SWA bounded replay is allowed: the tail's real rows are a
    # contiguous prefix and its num_token_non_padded is swapped on entry.
    assert check(_parallel(), _exec(replay=True), A2A_NONE) == []
    # Fused layers skip TopK: no routed-experts capture, no recorder, and the
    # experts are laid out in logical order.
    assert check(_parallel(), _exec(enable_return_routed_experts=True), A2A_NONE) == [
        "--enable-return-routed-experts off (fused layers capture no routing)"
    ]
    for mode in ("stat", "per_token"):
        assert check(
            _parallel(), _exec(expert_distribution_recorder_mode=mode), A2A_NONE
        ) == [
            "--expert-distribution-recorder-mode unset (fused layers record no routing)"
        ]
    assert check(
        _parallel(), _exec(init_expert_location="/tmp/location.json"), A2A_NONE
    ) == ["--init-expert-location trivial (experts in logical order)"]
    a2a = SimpleNamespace(is_none=lambda: False)
    assert check(_parallel(pp_size=2), _exec(), a2a) == [
        "pipeline parallel size 1",
        "no MoE all-to-all backend",
    ]


def test_layer_requirements_and_skips():
    gate, shared = _parts(torch.bfloat16)
    gmm = _gmm_prepared(E, H, I)
    check = op_mod.unmet_layer_requirements
    assert check(_moe(gmm, gate, shared), ep=1, multimodal_enabled=False) == []
    assert check(_moe(gmm, gate, shared, count=2), ep=2, multimodal_enabled=False) == []
    # Vision routing may run unless multimodal serving is explicitly off.
    for mm in (None, True):
        (unmet,) = check(_moe(gmm, gate, shared), ep=1, multimodal_enabled=mm)
        assert unmet.startswith("text-only serving")
    (unmet,) = check(_moe(gmm, gate, shared, tp1=False), ep=1, multimodal_enabled=False)
    assert "SGLANG_SHARED_EXPERT_TP1=1" in unmet
    moe = _moe(gmm, gate, shared)
    moe.experts.quant_method.is_fp4_expert = False
    (unmet,) = check(moe, ep=1, multimodal_enabled=False)
    assert "SGLANG_DSV4_FP4_EXPERTS=1" in unmet
    moe = _moe(gmm, gate, shared)
    moe.config.swiglu_limit = 7.0
    assert check(moe, ep=1, multimodal_enabled=False) == [
        "swiglu_limit 10 (fixed in the kernel's activation)"
    ]
    assert check(_moe(gmm, gate, shared), ep=3, multimodal_enabled=False) == [
        "routed experts split evenly over EP"
    ]

    # A hash-routed gate has no correction bias (MoEGate), so such a layer is
    # refused even if is_hash were not set: the op ignores input_ids.
    no_bias_gate, _ = _parts(torch.bfloat16)
    no_bias_gate.e_score_correction_bias = None
    assert check(_moe(gmm, no_bias_gate, shared), ep=1, multimodal_enabled=False) == [
        "fp32 correction bias over every routed expert"
    ]

    # Hash and draft layers keep gmm_v2; a refused layer raises.
    for attr in ("is_hash", "is_nextn"):
        moe = _moe(gmm, gate, shared)
        setattr(moe, attr, True)
        assert not op_mod.prepare_moe_layer_for_fused_ep(
            moe, ep=1, ep_rank=0, multimodal_enabled=False
        )
        assert moe.experts.w13_weight.numel() > 0
        assert moe.dp_local_forward is None
    with pytest.raises(ValueError, match="SGLANG_SHARED_EXPERT_TP1"):
        op_mod.prepare_moe_layer_for_fused_ep(
            _moe(gmm, gate, shared, tp1=False),
            ep=1,
            ep_rank=0,
            multimodal_enabled=False,
        )


def test_prepare_model_checks_and_counts(monkeypatch):
    import sglang.srt.layers.moe as moe_pkg
    import sglang.srt.runtime_context as rc

    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP", "1")
    monkeypatch.setattr(op_mod, "_build_op", lambda *key: "op")
    monkeypatch.setattr(op_mod, "_multimodal_enabled", lambda: False)
    monkeypatch.setattr(rc, "get_exec", lambda: _exec())
    monkeypatch.setattr(moe_pkg, "get_moe_a2a_backend", lambda: A2A_NONE)
    gate, shared = _parts(torch.bfloat16)
    gmm = _gmm_prepared(E, H, I)
    hashed = _moe(gmm, gate, shared, count=2, layer_id=0)
    hashed.is_hash = True
    # DSpark draft stages and MTP layers build their MoE with is_nextn=True.
    draft = _moe(gmm, gate, shared, count=2, layer_id=3)
    draft.is_nextn = True
    layers = (
        [hashed] + [_moe(gmm, gate, shared, count=2, layer_id=i) for i in (1, 2)]
    ) + [draft]
    model = torch.nn.ModuleList(layers)

    monkeypatch.setattr(rc, "get_parallel", lambda: _parallel(attn_tp_size=2))
    with pytest.raises(ValueError, match="attention TP size 1"):
        op_mod.prepare_model_for_dsv41_fused_ep(model)
    assert not any(getattr(m, op_mod.READY_ATTR, False) for m in layers)

    parallel = _parallel(
        attn_dp_size=2,
        moe_ep_size=2,
        moe_ep_rank=1,
        world_group=SimpleNamespace(world_size=2),
    )
    monkeypatch.setattr(rc, "get_parallel", lambda: parallel)
    monkeypatch.setattr(
        rc, "get_exec", lambda: _exec(enable_return_routed_experts=True)
    )
    with pytest.raises(
        ValueError, match="SGLANG_TPU_DSV41_FUSED_EP=1 needs --enable-return-routed"
    ):
        op_mod.prepare_model_for_dsv41_fused_ep(model)
    assert not any(getattr(m, op_mod.READY_ATTR, False) for m in layers)

    monkeypatch.setattr(rc, "get_exec", lambda: _exec())
    with op_mod.kernel_override(None):
        assert op_mod.prepare_model_for_dsv41_fused_ep(model) == 2
    assert [getattr(m, op_mod.READY_ATTR, False) for m in layers] == [
        False,
        True,
        True,
        False,
    ]
    # Only prepared layers take the seam in _run_moe_ffn_dp_sync; hash-routed
    # and draft layers keep their gmm_v2 experts.
    for m in (hashed, draft):
        assert m.experts.w13_weight.numel() > 0
        assert m.dp_local_forward is None
    for m in layers[1:3]:
        assert m.dp_local_forward.func is op_mod.forward_fused_ep_moe
        assert m.dp_local_forward.args == (m,)
    # A model without V4.1 MoE layers (e.g. a draft) is left alone.
    assert op_mod.prepare_model_for_dsv41_fused_ep(torch.nn.Linear(2, 2)) == 0


# --------------------------------------------------------------------------- #
# Pad rows, equal shapes, op naming.
# --------------------------------------------------------------------------- #
def test_pad_rows_get_minus_inf_logits():
    gate, shared = _parts(torch.bfloat16)
    moe = _moe(_gmm_prepared(E, H, I), gate, shared)
    x = torch.randn(8, H).to(torch.bfloat16)
    full = gate(x).float()
    for n in (0, 5, 8):
        for dtype in (torch.int32, torch.int64):
            got = op_mod.local_gating_logits(moe, x, torch.tensor(n, dtype=dtype))
            assert got.dtype == torch.float32
            np.testing.assert_array_equal(
                _bits(got[:n].numpy()), _bits(full[:n].numpy())
            )
            assert torch.isneginf(got[n:]).all()
    np.testing.assert_array_equal(
        _bits(op_mod.local_gating_logits(moe, x, None).numpy()), _bits(full.numpy())
    )


def test_equal_rows_are_checked():
    check = op_mod.check_equal_dp_rows
    check(
        16, SimpleNamespace(dp_padding_mode=MaxLen(), global_num_tokens_cpu=[16] * 4), 4
    )
    check(16, SimpleNamespace(dp_padding_mode=None, global_num_tokens_cpu=None), 1)
    for fb, match in (
        (
            SimpleNamespace(
                dp_padding_mode=MaxLen(False), global_num_tokens_cpu=[16] * 4
            ),
            "MAX_LEN",
        ),
        (
            SimpleNamespace(
                dp_padding_mode=MaxLen(), global_num_tokens_cpu=[16, 16, 8, 16]
            ),
            "equal rows",
        ),
        (
            SimpleNamespace(dp_padding_mode=MaxLen(), global_num_tokens_cpu=[16] * 2),
            "4 per-rank",
        ),
        (
            SimpleNamespace(dp_padding_mode=MaxLen(), global_num_tokens_cpu=None),
            "global_num_tokens_cpu",
        ),
    ):
        with pytest.raises(RuntimeError, match=match):
            check(16, fb, 4)


def test_zero_rows_skip_the_op(monkeypatch):
    moe = SimpleNamespace(**{op_mod._KEY_ATTR: (2, TOPK, True, SCALE, I, "ep")})
    monkeypatch.setattr(op_mod, "_get_op", lambda *k: pytest.fail("op called"))
    fb = SimpleNamespace(dp_padding_mode=MaxLen(), global_num_tokens_cpu=[0, 0])
    out = op_mod.forward_fused_ep_moe(moe, torch.empty(0, H, dtype=torch.bfloat16), fb)
    assert out.shape == (0, H) and out.dtype == torch.bfloat16


def test_op_names_are_unique_and_cached(monkeypatch):
    keys = [
        (8, 6, True, 1.5, 2304),
        (4, 6, True, 1.5, 2304),
        (8, 8, True, 1.5, 2304),
        (8, 6, False, 1.5, 2304),
        (8, 6, True, 2.5, 2304),
        (8, 6, True, 1.5, 2048),
        (8, 6, True, 1.5, 2304, "model"),
    ]
    names = [op_mod._op_name(*k) for k in keys]
    assert len(set(names)) == len(names)
    assert (
        names[0]
        == "sglang_tpu_pallas::dsv41_fused_ep_ep8_k6_r1_s1_5_i2304_c128_q512_ep"
    )
    for name in names:
        assert re.fullmatch(r"sglang_tpu_pallas::[A-Za-z0-9_]+", name)

    built = []
    monkeypatch.setattr(op_mod, "_build_op", lambda *k: built.append(k) or object())
    with op_mod.kernel_override(None):
        a = op_mod._get_op(8, 6, True, 1.5, 2304)
        assert op_mod._get_op(8, 6, True, 1.5, 2304) is a
        assert op_mod._get_op(8.0, 6, 1, 1.5, 2304) is a  # normalized key
        assert op_mod._get_op(8, 6, True, 2.5, 2304) is not a
        assert built == [(8, 6, True, 1.5, 2304, "ep"), (8, 6, True, 2.5, 2304, "ep")]
    assert (8, 6, True, 1.5, 2304, "ep") not in op_mod._OPS  # override restored


def test_build_op_specs_and_signature(cpu_op):
    with op_mod.kernel_override(ReferenceKernel()):
        op = op_mod._get_op(1, TOPK, True, SCALE, I)
    (exported,) = cpu_op
    assert op is exported
    assert exported.name == op_mod._op_name(1, TOPK, True, SCALE, I)
    rows = P("ep")
    assert exported.in_specs == (rows,) * 6 + (P(), rows)
    assert exported.out_specs == (rows,)
    sig = inspect.signature(exported.fn)
    assert list(sig.parameters) == [
        "x",
        "gating",
        "w1",
        "w2",
        "w1_scale",
        "w2_scale",
        "score_bias",
        "rank",
    ]
    # cpu_export_jax_op treats a parameter not annotated jax.Array as static.
    assert all(p.annotation is jax.Array for p in sig.parameters.values())
    x = torch.empty(16, H, dtype=torch.bfloat16)
    fake = exported.fake(x, *[None] * 7)
    assert fake.shape == x.shape and fake.dtype == x.dtype


# --------------------------------------------------------------------------- #
# The fused forward against today's semantics.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["f32", "bf16"])
def test_fused_forward_matches_current_path(cpu_op, dtype):
    gmm = _gmm_prepared(E, H, I)
    gate, shared = _parts(dtype, seed=2)
    moe = _moe(gmm, gate, shared)
    kernel = ReferenceKernel()
    g = torch.Generator().manual_seed(9)
    x = torch.randn(8, H, generator=g).to(dtype)
    ids = torch.randint(10, 100, (8,), generator=g)  # no image token
    fb = SimpleNamespace(
        num_token_non_padded=torch.tensor(6, dtype=torch.int32),
        global_num_tokens_cpu=None,
        dp_padding_mode=None,
    )
    with op_mod.kernel_override(kernel):
        assert op_mod.prepare_moe_layer_for_fused_ep(
            moe, ep=1, ep_rank=0, multimodal_enabled=False
        )
        # As NonCudaDecoderMixin._run_moe_ffn_dp_sync calls it.
        got = moe.dp_local_forward(x, fb, input_ids=ids)
    assert got.dtype == dtype and got.shape == x.shape

    want = _current_path(_moe(gmm, gate, shared), x, ids, gmm)
    tol = 2e-5 if dtype == torch.float32 else 1e-2
    assert _rel_rows(got[:6], want[:6]) < tol
    # Padding rows: routed part exactly 0, so only the shared expert remains.
    np.testing.assert_array_equal(
        # shared() over the same full batch: a CPU matmul over 2 rows may sum in
        # another order than over all 8 and differ in the last f32 bits.
        _bits(got[6:].float().numpy()),
        _bits(shared(x)[6:].float().numpy()),
    )

    (call,) = kernel.calls
    assert call["topk"] == TOPK and call["renormalize"] is True
    assert call["routed_scaling_factor"] == SCALE
    assert call["logical_intermediate_size"] == I
    assert call["mesh_ep_ranks"] == (0,) and call["dispatch"] == "all_gather"
    np.testing.assert_array_equal(np.asarray(call["rank"]), [[0]])
    np.testing.assert_array_equal(
        np.asarray(call["score_bias"]), gate.e_score_correction_bias.numpy()
    )
    (exported,) = cpu_op
    (args,) = exported.calls
    assert args[0] is x and args[6] is gate.e_score_correction_bias
    assert args[1].dtype == torch.float32 and torch.isneginf(args[1][6:]).all()


def test_two_ranks_against_gathered_current_path(cpu_op):
    """EP2 emulated in one process: each rank prepares its half of the experts
    and calls the op with its own rows (rank 1 idle, every row padding); the
    op body then runs once on the global arrays over a 2-device mesh."""
    dtype = torch.bfloat16
    gmm = _gmm_prepared(E, H, I)
    gate, shared = _parts(dtype, seed=4)
    kernel = ReferenceKernel()
    g = torch.Generator().manual_seed(11)
    t_local = 8
    xs = [torch.randn(t_local, H, generator=g).to(dtype) for _ in range(2)]
    real = [5, 0]
    outs, moes = [], []
    with op_mod.kernel_override(kernel):
        for rank in range(2):
            moe = _moe(gmm, gate, shared, first=2 * rank, count=2)
            assert op_mod.prepare_moe_layer_for_fused_ep(
                moe, ep=2, ep_rank=rank, multimodal_enabled=False
            )
            fb = SimpleNamespace(
                num_token_non_padded=torch.tensor(real[rank], dtype=torch.int32),
                global_num_tokens_cpu=[t_local, t_local],
                dp_padding_mode=MaxLen(),
            )
            outs.append(moe.dp_local_forward(xs[rank], fb, input_ids=None))
            moes.append(moe)
        (exported,) = cpu_op  # one op for both ranks (same key)
        assert len(exported.calls) == 2
        assert [c[7].tolist() for c in exported.calls] == [[[0]], [[1]]]
        routed = exported.fn(
            *_global_args(exported.calls, exported.in_specs, exported.mesh)
        )
    (call,) = kernel.calls
    np.testing.assert_array_equal(np.asarray(call["rank"]), [[0], [1]])
    assert call["w1"].shape == (E, H, 2 * IP) and call["w2"].shape == (E, IP, H)
    assert call["mesh"] is exported.mesh and call["mesh_ep_ranks"] == (0, 1)
    routed = _to_torch(routed)
    fused = [routed[r * t_local : (r + 1) * t_local] + outs[r] for r in range(2)]

    want = _current_path(
        _moe(gmm, gate, shared), torch.cat(xs), torch.full((2 * t_local,), 11), gmm
    )
    assert _rel_rows(fused[0][:5], want[:5]) < 1e-2
    assert not routed[5:t_local].any() and not routed[t_local:].any()
    for r in range(2):
        np.testing.assert_array_equal(
            _bits(outs[r].float().numpy()), _bits(shared(xs[r]).float().numpy())
        )


# --------------------------------------------------------------------------- #
# Static expert placement (expert_layout): a permuted layer gives the same
# output as the contiguous one.
# --------------------------------------------------------------------------- #
class PlacedExperts(FakeExperts):
    """A rank's experts in layout slot order, as the placed loader stores them."""

    def __init__(self, gmm, experts, rank):
        torch.nn.Module.__init__(self)
        from sglang_tpu.models.deepseek_v41 import expert_layout

        for name, value in gmm.items():
            local = torch.from_numpy(np.ascontiguousarray(value[list(experts)]))
            self.register_parameter(
                name, torch.nn.Parameter(local.clone(), requires_grad=False)
            )
        self.num_local_experts = len(experts)
        self.quant_method = SimpleNamespace(is_fp4_expert=True)
        self.layer_id = 3
        setattr(self, expert_layout.LAYOUT_RANK_ATTR, rank)
        setattr(
            self,
            expert_layout.FILLED_ATTR,
            {name: dict.fromkeys(range(len(experts)), 1) for name in gmm},
        )


_LAYOUT = {3: [[3, 0], [1, 2]]}  # rank 0 holds experts 3, 0; rank 1 holds 1, 2


def _two_rank_routed(cpu_op, kernel, make_experts, *, real=(5, 3)):
    dtype = torch.bfloat16
    gmm = _gmm_prepared(E, H, I)
    gate, shared = _parts(dtype, seed=4)
    g = torch.Generator().manual_seed(11)
    t_local = 8
    xs = [torch.randn(t_local, H, generator=g).to(dtype) for _ in range(2)]
    with op_mod.kernel_override(kernel):
        for rank in range(2):
            # Each rank owns its router (gate routing permutes it in place).
            moe = FakeMoE(
                _config(), copy.deepcopy(gate), make_experts(gmm, rank), shared
            )
            assert op_mod.prepare_moe_layer_for_fused_ep(
                moe, ep=2, ep_rank=rank, multimodal_enabled=False
            )
            fb = SimpleNamespace(
                num_token_non_padded=torch.tensor(real[rank], dtype=torch.int32),
                global_num_tokens_cpu=[t_local, t_local],
                dp_padding_mode=MaxLen(),
            )
            moe.dp_local_forward(xs[rank], fb, input_ids=None)
        exported = cpu_op[-1]
        routed = exported.fn(
            *_global_args(exported.calls, exported.in_specs, exported.mesh)
        )
    return exported, routed


def test_placed_layer_matches_contiguous(cpu_op, monkeypatch):
    from sglang_tpu.models.deepseek_v41 import expert_layout

    monkeypatch.setattr(expert_layout, "active_layout", lambda: _LAYOUT)
    _, want = _two_rank_routed(
        cpu_op,
        ReferenceKernel(),
        lambda gmm, rank: FakeExperts(gmm, 2 * rank, 2),
    )
    kernel = PlacedReferenceKernel()
    exported, got = _two_rank_routed(
        cpu_op,
        kernel,
        lambda gmm, rank: PlacedExperts(gmm, _LAYOUT[3][rank], rank),
    )
    assert exported.name.endswith("_placed")
    assert inspect.signature(exported.fn).return_annotation is jax.Array
    assert exported.in_specs == (P("ep"),) * 6 + (P(), P("ep"), P())
    # Both ranks pass the same replicated table: logical e -> physical slot.
    for args in exported.calls:
        assert args[8].tolist() == [[1], [2], [3], [0]]
    np.testing.assert_array_equal(
        np.asarray(kernel.calls[0]["expert_slot"]), [[1], [2], [3], [0]]
    )
    got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
    np.testing.assert_array_equal(_bits(got), _bits(want))


def test_placed_layer_refuses_incomplete_load(cpu_op, monkeypatch):
    from sglang_tpu.models.deepseek_v41 import expert_layout

    monkeypatch.setattr(expert_layout, "active_layout", lambda: _LAYOUT)
    gmm = _gmm_prepared(E, H, I)
    gate, shared = _parts(torch.bfloat16, seed=4)
    experts = PlacedExperts(gmm, _LAYOUT[3][0], 0)
    getattr(experts, expert_layout.FILLED_ATTR)["w2_weight"].pop(1)
    moe = FakeMoE(_config(), gate, experts, shared)
    with op_mod.kernel_override(PlacedReferenceKernel()):
        with pytest.raises(ValueError, match="'w2_weight': '1 unwritten"):
            op_mod.prepare_moe_layer_for_fused_ep(
                moe, ep=2, ep_rank=0, multimodal_enabled=False
            )


def test_gate_routing_layout_matches_contiguous(cpu_op, monkeypatch):
    """ "gate" routing: the router rows and score bias move to slot order and
    the default (unplaced) op runs; outputs equal the contiguous layer's."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import expert_layout

    monkeypatch.setattr(expert_layout, "active_layout", lambda: _LAYOUT)
    _, want = _two_rank_routed(
        cpu_op, ReferenceKernel(), lambda gmm, rank: FakeExperts(gmm, 2 * rank, 2)
    )
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING.override("gate"):
        exported, got = _two_rank_routed(
            cpu_op,
            ReferenceKernel(),
            lambda gmm, rank: PlacedExperts(gmm, _LAYOUT[3][rank], rank),
        )
    assert not exported.name.endswith("_placed")
    assert exported.in_specs == (P("ep"),) * 6 + (P(), P("ep"))
    got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
    np.testing.assert_array_equal(_bits(got), _bits(want))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))


# --------------------------------------------------------------------------- #
# TARGET_VERIFY: only the live requests' verify rows are real.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16], ids=["f32", "bf16"])
def test_live_count_keeps_real_rows_bit_identical(cpu_op, dtype):
    """Masking the padding rows changes nothing on the live rows: the fused
    forward with count = live rows equals the one counting every row, bitwise,
    on the live rows; the padding rows then carry the shared expert only."""
    gmm = _gmm_prepared(E, H, I)
    gate, shared = _parts(dtype, seed=3)
    moe = _moe(gmm, gate, shared)
    g = torch.Generator().manual_seed(11)
    x = torch.randn(8, H, generator=g).to(dtype)
    ids = torch.randint(10, 100, (8,), generator=g)

    def run(count):
        fb = SimpleNamespace(
            num_token_non_padded=torch.tensor(count, dtype=torch.int32),
            global_num_tokens_cpu=None,
            dp_padding_mode=None,
        )
        return moe.dp_local_forward(x, fb, input_ids=ids)

    with op_mod.kernel_override(ReferenceKernel()):
        assert op_mod.prepare_moe_layer_for_fused_ep(
            moe, ep=1, ep_rank=0, multimodal_enabled=False
        )
        all_rows = run(8)
        live = run(6)
    np.testing.assert_array_equal(
        _bits(live[:6].float().numpy()), _bits(all_rows[:6].float().numpy())
    )
    np.testing.assert_array_equal(
        _bits(live[6:].float().numpy()), _bits(shared(x)[6:].float().numpy())
    )


def test_set_live_verify_rows(monkeypatch):
    fb = SimpleNamespace(
        num_token_non_padded=torch.tensor(48, dtype=torch.int32),
        global_num_token_non_padded=torch.tensor(48, dtype=torch.int32),
        global_num_token_non_padded_cpu=48,
    )
    monkeypatch.setattr(op_mod, "is_dsv41_fused_ep_enabled", lambda: False)
    op_mod.set_live_verify_rows(fb, 6)
    assert int(fb.num_token_non_padded) == 48
    monkeypatch.setattr(op_mod, "is_dsv41_fused_ep_enabled", lambda: True)
    op_mod.set_live_verify_rows(fb, 6)  # one live request x 6 verify rows
    assert int(fb.num_token_non_padded) == 6
    assert fb.num_token_non_padded.dtype == torch.int32
    assert fb.num_token_non_padded.shape == torch.Size([])
    assert int(fb.global_num_token_non_padded) == 6
    assert fb.global_num_token_non_padded_cpu == 6
    op_mod.set_live_verify_rows(fb, 0)  # idle DP rank: in lockstep, routes none
    assert int(fb.num_token_non_padded) == 0
    none = SimpleNamespace(num_token_non_padded=None)
    op_mod.set_live_verify_rows(none, 6)
    assert none.num_token_non_padded is None


def test_push_options_from_envs(monkeypatch):
    """One set of push options for either expert format (K32Z push runs K512's
    push path; test_make_fused_ep_moe_k32z_push_runs_k512_push_path checks the
    builder hands both the same)."""
    for name in fe.PUSH_ENV_OPTIONS:
        monkeypatch.delenv(
            f"SGLANG_TPU_DSV41_FUSED_EP_PUSH_{name.upper()}", raising=False
        )
    for name in (
        "SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS",
        "SGLANG_TPU_DSV41_FUSED_EP_SHARED_ABSMAX_REUSE",
    ):
        monkeypatch.delenv(name, raising=False)
    tuned = fe.tuned_push_options(48)
    # Either format: the tuned keys plus the fast paths; dispatch_ahead 25.
    options = fe.push_options(48)
    assert set(options) == set(tuned) | set(fe.PUSH_ENV_OPTIONS) | set(
        fe.K512_PUSH_OPTIONS
    ) | {"decode_skip_rows"}
    assert {k: v for k, v in options.items() if k != "dispatch_ahead"} == {
        **{k: v for k, v in tuned.items() if k != "dispatch_ahead"},
        "onehot_scale_slab": True,
        "pair_kernel": True,
        "wide_pair_kernel": True,
        "decode_combine": True,
        "large_schedule_min_rows": 0,
        "split_exchange": True,
        "decode_trims": True,
        "decode_skip_rows": (),
        "small_rung": 0,
        "small_rung_max_rows": 64,
        "tables_ep_major": False,
        "wide_pad": "",
    }
    assert options["dispatch_ahead"] == 25
    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP_PUSH_EARLY_SCALE_SCATTER", "1")
    assert fe.push_options(48)["early_scale_scatter"] == 1
    # env_options replaces the env read (the builder reads it once).
    assert fe.push_options(48, {"split_exchange": False})["split_exchange"] is False


def _pad_key(fmt, dispatch, bound=0):
    return op_mod._op_key(
        2, TOPK, True, SCALE, I, "ep", fmt, 4, dispatch, bound or fe.PUSH_MAX_ROWS
    )


def test_push_pad_rows_buckets(monkeypatch):
    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS", "16,32,48")
    k512, k32z = fe.EXPERT_FORMAT_K512, fe.EXPERT_FORMAT_K32Z
    push = _pad_key(k512, fe.DISPATCH_PUSH)
    assert [op_mod.push_pad_rows(t, push) for t in (6, 12, 16, 24, 48, 96, 512)] == [
        16,
        16,
        16,
        32,
        48,
        96,
        512,
    ]
    assert op_mod.push_pad_rows(6, _pad_key(k512, fe.DISPATCH)) == 6
    assert op_mod.push_pad_rows(6, (2, TOPK, True, SCALE, I, "ep")) == 6
    # K32Z push runs K512's push path and pads like it; its all-gather does not.
    assert op_mod.push_pad_rows(6, _pad_key(k32z, fe.DISPATCH_PUSH)) == 16
    assert op_mod.push_pad_rows(24, _pad_key(k32z, fe.DISPATCH_AUTO, 1024)) == 32
    assert op_mod.push_pad_rows(6, _pad_key(k32z, fe.DISPATCH)) == 6
    assert op_mod.push_pad_rows(6, _pad_key(k512, fe.DISPATCH_AUTO, 1024)) == 16
    assert op_mod.push_pad_rows(6, _pad_key(k512, fe.DISPATCH_AUTO, 8)) == 6
    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS", "")
    assert op_mod.push_pad_rows(6, push) == 6


def test_pad_rows_line_prints_under_the_direct_tracer(monkeypatch):
    """direct_compile sets torch.compiler's is_compiling flag while it traces the
    served forward: the pad line must still print there (only Dynamo skips it),
    once per t_local, with used=False when no larger bucket pads."""
    import torch

    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS", "16,32")
    monkeypatch.setattr(op_mod, "_PAD_LOGGED", set())
    lines = []
    monkeypatch.setattr(op_mod.logger, "info", lambda fmt, *a: lines.append(fmt % a))
    monkeypatch.setattr(torch.compiler, "_is_compiling_flag", True)
    assert torch.compiler.is_compiling() and not torch.compiler.is_dynamo_compiling()
    push = _pad_key(fe.EXPERT_FORMAT_K512, fe.DISPATCH_PUSH)
    for t in (6, 6, 48):
        op_mod.push_pad_rows(t, push)
    assert lines == [
        "[moe] site=push_pad_rows used=True t_local=6 rows=16",
        "[moe] site=push_pad_rows used=False t_local=48 rows=48 "
        "reason=no larger PAD_ROWS bucket or t_local in the set",
    ]


def test_push_pad_rows_pads_the_op_and_slices(monkeypatch):
    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS", "16")
    t, e = 6, 8
    moe = SimpleNamespace(
        **{
            op_mod._KEY_ATTR: _pad_key(fe.EXPERT_FORMAT_K512, fe.DISPATCH_PUSH),
            op_mod._DRAFT_ATTR: False,
            op_mod._LARGE_KEY_ATTR: None,
        },
        _forward_shared_experts=lambda h: torch.ones_like(h),
    )
    fb = SimpleNamespace(dp_padding_mode=MaxLen(), global_num_tokens_cpu=[t, t])
    gating = torch.randn(t, e)
    gating[5] = float("-inf")  # a padding row of the batch itself
    monkeypatch.setattr(op_mod, "local_gating_logits", lambda m, h, n: gating)
    monkeypatch.setattr(op_mod, "real_row_count", lambda fb: None)
    seen = {}

    def fake_apply(m, h, g, *, key):
        seen["shape"] = (tuple(h.shape), tuple(g.shape))
        seen["pad_inf"] = bool(torch.isneginf(g[t:]).all())
        return h * 2 * torch.isfinite(g[:, :1])

    monkeypatch.setattr(op_mod, "apply_fused_ep", fake_apply)
    h = torch.randn(t, H)
    out = op_mod.forward_fused_ep_moe(moe, h, fb)
    assert seen["shape"] == ((16, H), (16, e)) and seen["pad_inf"]
    ref = h * 2 * torch.isfinite(gating[:, :1]) + 1
    assert out.shape == (t, H) and torch.equal(out, ref)


def test_push_large_schedule_options():
    from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import layer_k512 as L

    assert L.large_schedule_options(2048, 0) == {}
    assert L.large_schedule_options(512, 1024) == {}
    assert L.large_schedule_options(1024, 1024) == L.LARGE_SCHEDULE
    assert L.large_schedule_options(2048, 1024) == dict(
        early_ship=2, defer_push=True, run_sems=8, self_direct=True
    )
    # EP16 splits into two groups of 8; ep 1 (a core's local partial) cannot,
    # so its run semaphores are off and the rest of the schedule stays.
    assert L.large_schedule_options(2048, 1024, 16) == L.LARGE_SCHEDULE
    assert L.large_schedule_options(2048, 1024, 1) == dict(
        early_ship=2, defer_push=True, run_sems=0, self_direct=True
    )


def test_push_options_accept_every_env_forwarded_option():
    """Every push option fused_ep forwards from an env passes fused_ep_moe_v2's
    push_options check (large_schedule_min_rows once failed it and halted every
    rank at boot)."""
    from sglang_tpu.models.deepseek_v41 import fused_ep
    from sglang_tpu.moe.pallas.fused_moe_v2 import layer as v2
    from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import PUSH_OPTIONS

    forwarded = set(fused_ep.PUSH_ENV_OPTIONS) | set(fused_ep.K512_PUSH_OPTIONS)
    assert "large_schedule_min_rows" in forwarded
    assert forwarded <= set(PUSH_OPTIONS), sorted(forwarded - set(PUSH_OPTIONS))
    options = {name: 0 for name in forwarded}
    assert (
        v2._check_dispatch(
            "push",
            push_options=options,
            shared_expert=None,
            shared_limit=None,
            stage="fused",
            routed=None,
            gather_positions=None,
        )
        == options
    )


def test_shared_inop_key_and_name():
    base = (8, TOPK, True, SCALE, I, "ep")
    plain = op_mod._op_key(*base, dispatch=fe.DISPATCH_PUSH)
    shared = op_mod._op_key(*base, dispatch=fe.DISPATCH_PUSH, shared_limit=10.0)
    assert not op_mod.key_has_shared(plain) and len(plain) == 10
    assert op_mod.key_has_shared(shared) and len(shared) == 13
    assert shared[10:] == (False, False, 10.0)
    name = op_mod._op_name(*base, dispatch=fe.DISPATCH_PUSH, shared_limit=10.0)
    assert name.endswith("_sh10") and name != op_mod._op_name(
        *base, dispatch=fe.DISPATCH_PUSH
    )
    placed = op_mod._op_key(
        *base, dispatch=fe.DISPATCH_PUSH, placed=True, shared_limit=10.0
    )
    assert placed[10:] == (True, False, 10.0)


def test_k32z_op_name_tile_rows():
    """A K32Z op names the tile rows it runs: a push op K512's push tiles
    (fe.CAPACITY); all-gather and auto their all-gather tiles
    (fe.K32Z_CAPACITY; auto pushes at fe.CAPACITY)."""
    base = (8, TOPK, True, SCALE, I, "ep")

    def name(dispatch):
        return op_mod._op_name(
            *base,
            expert_format=fe.EXPERT_FORMAT_K32Z,
            gate_up_bits=4,
            dispatch=dispatch,
        )

    assert name(fe.DISPATCH_PUSH).endswith(f"_k32z_g4_c{fe.CAPACITY}_push_ep")
    assert name(fe.DISPATCH).endswith(f"_k32z_g4_c{fe.K32Z_CAPACITY}_ep")
    assert name(fe.DISPATCH_AUTO).endswith(
        f"_k32z_g4_c{fe.K32Z_CAPACITY}_auto{fe.PUSH_MAX_ROWS}_ep"
    )
    assert fe.CAPACITY != fe.K32Z_CAPACITY


def test_shared_inop_forward_skips_the_outside_add(monkeypatch):
    t = 6
    key = op_mod._op_key(
        2, TOPK, True, SCALE, I, "ep", dispatch=fe.DISPATCH_PUSH, shared_limit=10.0
    )
    moe = SimpleNamespace(
        **{
            op_mod._KEY_ATTR: key,
            op_mod._DRAFT_ATTR: False,
            op_mod._LARGE_KEY_ATTR: None,
        },
        _forward_shared_experts=lambda h: pytest.fail("outside shared add ran"),
    )
    fb = SimpleNamespace(dp_padding_mode=MaxLen(), global_num_tokens_cpu=[t, t])
    monkeypatch.setattr(
        op_mod, "local_gating_logits", lambda m, h, n: torch.zeros(t, 8)
    )
    monkeypatch.setattr(op_mod, "real_row_count", lambda fb: None)
    monkeypatch.setattr(op_mod, "apply_fused_ep", lambda m, h, g, *, key: h * 3)
    h = torch.randn(t, H)
    assert torch.equal(op_mod.forward_fused_ep_moe(moe, h, fb), h * 3)


def test_shared_inop_operands_and_limit_checks():
    k, n_inter = 64, 32

    def lin(kk, nn, block=None):
        return SimpleNamespace(
            weight=torch.zeros(kk, nn, dtype=torch.float8_e4m3fn),
            weight_scale=torch.ones(nn, 1, dtype=torch.float32),
            weight_block_size=block,
        )

    mlp = SimpleNamespace(
        swiglu_limit=10.0, gate_up_proj=lin(k, 2 * n_inter), down_proj=lin(n_inter, k)
    )
    moe = SimpleNamespace(shared_experts=mlp)
    assert op_mod.shared_inop_limit(moe) == 10.0
    w13, s13, w2, s2 = op_mod.shared_inop_operands(moe)
    assert w13.shape == (k, 2 * n_inter) and s13.shape == (2 * n_inter,)
    assert w2.shape == (n_inter, k) and s2.shape == (k,)
    mlp.down_proj = lin(n_inter, k, block=[128, 128])
    with pytest.raises(ValueError, match="block-FP8"):
        op_mod.shared_inop_limit(moe)
    mlp.down_proj = lin(n_inter, k)
    mlp.swiglu_limit = None
    with pytest.raises(ValueError, match="swiglu_limit"):
        op_mod.shared_inop_limit(moe)


# --------------------------------------------------------------------------- #
# The DSpark drafter on fused EP (SGLANG_TPU_DSV41_DRAFT_FUSED_EP).
# --------------------------------------------------------------------------- #
def test_draft_switch_prerequisites_fail_at_startup(monkeypatch):
    """The draft switch without fused EP or without live-row masking fails at
    startup; off, it adds no requirement."""
    monkeypatch.setenv("SGLANG_SHARED_EXPERT_TP1", "1")
    monkeypatch.delenv("SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS", raising=False)
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP", "1")
    monkeypatch.delenv("SGLANG_TPU_DSV41_FUSED_EP", raising=False)
    with pytest.raises(ValueError, match="needs SGLANG_TPU_DSV41_FUSED_EP=1"):
        op_mod.check_dsv41_fused_ep_env()
    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP", "1")
    with pytest.raises(ValueError, match="FUSED_EP_LIVE_ROWS=1"):
        op_mod.check_dsv41_fused_ep_env()
    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS", "1")
    op_mod.check_dsv41_fused_ep_env()
    monkeypatch.delenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP")
    monkeypatch.delenv("SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS")
    op_mod.check_dsv41_fused_ep_env()


def test_draft_switch_needs_target_layout(monkeypatch):
    """TpuDsparkDraftWorker refuses the switch for a SINGLE_GROUP drafter before
    any draft weight loads."""
    from sglang.srt.configs.draft_parallel import DraftTPExecution
    from sglang_tpu.experimental.speculative.dspark import dspark_draft_worker

    worker = object.__new__(dspark_draft_worker.TpuDsparkDraftWorker)
    for compressed_kv, switch, want in (
        (False, "0", DraftTPExecution.SINGLE_GROUP),
        (True, "1", DraftTPExecution.TARGET_LAYOUT),
        (False, "1", None),
    ):
        monkeypatch.setattr(
            dspark_draft_worker,
            "draft_uses_compressed_kv_attention",
            lambda value=compressed_kv: value,
        )
        monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP", switch)
        if want is None:
            with pytest.raises(ValueError, match="TARGET_LAYOUT"):
                worker._draft_tp_execution()
        else:
            assert worker._draft_tp_execution() is want


def test_draft_only_model_skips_global_requirements(monkeypatch):
    """With the draft switch off, a drafter whose every MoE layer is skipped
    must load under any draft scope: its SINGLE_GROUP parallel state (attention
    TP 8, DP 1) fails the global requirements, which must not be read."""
    import sglang.srt.runtime_context as rc

    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP", "1")
    monkeypatch.delenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP", raising=False)
    monkeypatch.setattr(op_mod, "_build_op", lambda *key: pytest.fail("op built"))
    single_group = _parallel(attn_tp_size=8, attn_dp_size=1)
    monkeypatch.setattr(rc, "get_parallel", lambda: single_group)
    monkeypatch.setattr(rc, "get_exec", lambda: _exec())
    gate, shared = _parts(torch.bfloat16)
    gmm = _gmm_prepared(E, H, I)
    stages = [_moe(gmm, gate, shared, layer_id=i) for i in range(3)]
    for stage in stages:
        stage.is_nextn = True
    assert op_mod.prepare_model_for_dsv41_fused_ep(torch.nn.ModuleList(stages)) == 0
    for stage in stages:
        assert stage.dp_local_forward is None
        assert stage.experts.w13_weight.numel() > 0


def _layout_model(monkeypatch):
    import sglang.srt.layers.moe.fused_moe_triton.layer as layer_mod

    class FakeFusedMoE(torch.nn.Module):
        def __init__(self, layer_id):
            super().__init__()
            self.layer_id = layer_id
            self.moe_ep_size, self.moe_ep_rank = 2, 1
            self.num_experts = 8
            self.num_fused_shared_experts = 0

    monkeypatch.setattr(layer_mod, "FusedMoE", FakeFusedMoE)
    gate, shared = _parts(torch.bfloat16)
    target = FakeMoE(_config(), gate, FakeFusedMoE(0), shared, layer_id=0)
    draft = FakeMoE(_config(), gate, FakeFusedMoE(0), shared, layer_id=0)
    draft.is_nextn = True
    # Any family's NextN MoE, not only V4.1's.
    other = FakeMoE(
        _config(model_type="glm4_moe"), gate, FakeFusedMoE(0), shared, layer_id=0
    )
    other.is_nextn = True
    return target, draft, other, torch.nn.ModuleList([target, draft, other])


def test_layout_tags_target_layers_only(monkeypatch):
    """With the draft fused-EP switch on, draft stages reuse target layer ids
    (stage i is layer i) and a listed id must not place the draft's experts,
    which load in logical order."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    target, draft, other, model = _layout_model(monkeypatch)
    layout = {0: [[5, 0, 7, 2], [1, 6, 3, 4]]}
    with tpu_envs.SGLANG_TPU_DSV41_DRAFT_FUSED_EP.override(True):
        assert el.tag_target_layers(model, layout) == 1
    assert getattr(target.experts, el.LAYOUT_RANK_ATTR) == 1
    assert not hasattr(draft.experts, el.LAYOUT_RANK_ATTR)
    assert not hasattr(other.experts, el.LAYOUT_RANK_ATTR)


def test_layout_tagging_unchanged_with_the_draft_switch_off(monkeypatch):
    """Default off must keep the base tagging byte-identical: every listed
    FusedMoE is tagged, NextN or not."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    target, draft, other, model = _layout_model(monkeypatch)
    layout = {0: [[5, 0, 7, 2], [1, 6, 3, 4]]}
    with tpu_envs.SGLANG_TPU_DSV41_DRAFT_FUSED_EP.override(False):
        assert el.tag_target_layers(model, layout) == 3
    for m in (target, draft, other):
        assert getattr(m.experts, el.LAYOUT_RANK_ATTR) == 1


def test_layout_with_spare_slots_refused_before_load(monkeypatch):
    """A layout that lists more slots than experts / EP per rank is refused at
    tagging, before any layer is tagged."""
    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    target, draft, other, model = _layout_model(monkeypatch)
    spares = {0: [[5, 0, 7, 2, 6], [1, 6, 3, 4, 5]]}
    with pytest.raises(ValueError, match="2 shards of 4"):
        el.tag_target_layers(model, spares)
    assert not hasattr(target.experts, el.LAYOUT_RANK_ATTR)


def _draft_block_batch(monkeypatch, *, live_bs, padded_bs, width, dp):
    """The ForwardBatch TpuBlockSpecWorker._forward_draft_block hands the draft
    runner (forward_draft_rows), with the DP metadata the compile policy sets
    under attention DP."""
    import sglang_tpu.compilation.decoder_compile_policy as dcp
    from sglang_tpu.compilation.decoder_compile_policy import DecoderTpuCompilePolicy
    from sglang_tpu.experimental.speculative import draft_forward
    from sglang_tpu.experimental.speculative.spec_types import (
        DraftBlockInputs,
        TpuSpecVerifyInput,
    )

    policy = SimpleNamespace(
        _dp_count_tensor=lambda field, counts: torch.tensor(counts)
    )

    def set_bucket_dp_metadata(fb, *, runner, num_tokens, bs, mode):
        DecoderTpuCompilePolicy.set_dp_attention_metadata(
            policy, fb, num_tokens, bs, mode
        )

    monkeypatch.setattr(draft_forward, "set_bucket_dp_metadata", set_bucket_dp_metadata)
    monkeypatch.setattr(draft_forward, "enable_num_token_non_padded", lambda: True)
    monkeypatch.setattr(dcp, "dp_gather_width", lambda: dp)
    rows = padded_bs * width
    zeros = functools.partial(torch.zeros, dtype=torch.int64)
    verify_input = TpuSpecVerifyInput(
        verify_cache_candidates=None,
        verify_cache_candidates_cpu=None,
        committed_lens=None,
        committed_lens_cpu=None,
        req_pool_indices=zeros(padded_bs),
        req_pool_indices_cpu=zeros(padded_bs),
        seq_lens_cpu=torch.full((live_bs,), 10, dtype=torch.int64),
        host_len_slack=0,
        future_indices=None,
    )
    inputs = DraftBlockInputs(
        input_ids=zeros(rows),
        positions=zeros(rows),
        cache_locs=zeros(rows),
        seq_lens=zeros(padded_bs),
        extend_prefix_lens=torch.zeros(padded_bs, dtype=torch.int32),
        extend_seq_lens=torch.zeros(padded_bs, dtype=torch.int32),
    )
    seen = []
    runner = SimpleNamespace(
        forward=lambda fb: seen.append(fb) or SimpleNamespace(logits_output=None)
    )
    draft_forward.forward_draft_rows(
        draft_runner=runner,
        spec_algorithm=None,
        inputs=inputs,
        req_pool_indices=zeros(padded_bs),
        verify_input=verify_input,
        offset=0,
        width=width,
        spec_info=None,
        capture_hidden_mode=None,
    )
    return seen[0]


@pytest.mark.parametrize("live_bs", [3, 0], ids=["live", "idle_rank"])
def test_draft_block_batch_masks_all_but_live_rows(monkeypatch, live_bs):
    """A draft layer routes only live requests x draft width rows (0 on an idle
    rank) of its [padded bs x width] rows, and every rank runs that row count;
    no verify count is carried onto the draft batch."""
    padded_bs, width, dp = 8, 5, 4
    fb = _draft_block_batch(
        monkeypatch, live_bs=live_bs, padded_bs=padded_bs, width=width, dp=dp
    )
    t_local = padded_bs * width
    op_mod.check_equal_dp_rows(t_local, fb, dp)
    assert op_mod.LIVE_VERIFY_ROWS_ATTR not in fb.__dict__
    assert fb.global_num_token_non_padded is None  # never re-derived
    live = op_mod.draft_live_rows(fb)
    assert int(live) == live_bs * width
    gate, shared = _parts(torch.bfloat16)
    moe = _moe(_gmm_prepared(E, H, I), gate, shared)
    logits = op_mod.local_gating_logits(
        moe, torch.randn(t_local, H, dtype=torch.bfloat16), live
    )
    finite_rows = torch.isfinite(logits).all(-1)
    assert finite_rows[: live_bs * width].all()
    assert torch.isneginf(logits[live_bs * width :]).all()


def test_draft_layer_refuses_unmasked_forward(monkeypatch):
    t = 6
    moe = SimpleNamespace(
        **{
            op_mod._KEY_ATTR: (2, TOPK, True, SCALE, I, "ep"),
            op_mod._DRAFT_ATTR: True,
            op_mod._LARGE_KEY_ATTR: None,
        }
    )
    fb = SimpleNamespace(
        dp_padding_mode=MaxLen(),
        global_num_tokens_cpu=[t, t],
        num_token_non_padded=None,
    )
    monkeypatch.setattr(op_mod, "_get_op", lambda *k: pytest.fail("op called"))
    with pytest.raises(RuntimeError, match="no live row count"):
        op_mod.forward_fused_ep_moe(moe, torch.randn(t, H), fb)


def _draft_push_moe(monkeypatch, shared_limit):
    key = op_mod._op_key(
        2, 3, True, SCALE, I, "ep", dispatch=fe.DISPATCH_PUSH, shared_limit=shared_limit
    )
    moe = SimpleNamespace(
        **{
            op_mod.READY_ATTR: True,
            op_mod._KEY_ATTR: key,
            op_mod._DRAFT_ATTR: True,
            op_mod._LARGE_KEY_ATTR: op_mod._all_gather_key(key),
        },
        layer_id=1,
        _forward_shared_experts=lambda h: torch.ones_like(h),
    )
    return moe, key


def test_draft_rows_above_push_max_take_the_all_gather_op(monkeypatch, caplog):
    """Draft forwards above PUSH_MAX_ROWS rows per rank run the all-gather op on
    the same weights and add the shared expert outside; at or below, the push
    op with its in-op shared expert. A target push layer pushes every size."""
    monkeypatch.setattr(fe, "PUSH_MAX_ROWS", 8)
    moe, push_key = _draft_push_moe(monkeypatch, shared_limit=10.0)
    monkeypatch.setattr(op_mod, "draft_live_rows", lambda fb: None)
    monkeypatch.setattr(
        op_mod, "local_gating_logits", lambda m, h, n: torch.zeros(h.shape[0], 8)
    )
    keys = []

    def fake_apply(m, h, g, *, key):
        keys.append(key)
        return h * 3

    monkeypatch.setattr(op_mod, "apply_fused_ep", fake_apply)
    monkeypatch.setattr(op_mod, "_DRAFT_LOGGED", set())
    from sglang.srt.model_executor.forward_mode import ForwardMode

    caplog.set_level("INFO", op_mod.logger.name)
    for t, want_key, want_add in ((8, push_key, 0), (16, None, 1)):
        fb = SimpleNamespace(
            dp_padding_mode=MaxLen(),
            global_num_tokens_cpu=[t, t],
            forward_mode=ForwardMode.TARGET_VERIFY,
            global_num_token_non_padded_cpu=t,
        )
        h = torch.randn(t, H)
        out = op_mod.forward_fused_ep_moe(moe, h, fb)
        assert torch.equal(out, h * 3 + want_add)
    all_gather = op_mod._all_gather_key(push_key)
    assert keys == [push_key, all_gather]
    # Trace-time engagement: the op's row count, no traced live count.
    assert [
        r.getMessage() for r in caplog.records if "draft_fused_ep" in r.message
    ] == [
        "[moe] site=dsv41_draft_fused_ep layer=1 mode=decode t_local=8 op_rows=8 "
        "used=True reason=push+shared_inop",
        "[moe] site=dsv41_draft_fused_ep layer=1 mode=decode t_local=16 op_rows=16 "
        "used=True reason=all_gather (push rows > PUSH_MAX_ROWS 8)",
    ]
    assert len(all_gather) == 6 and not op_mod.key_has_shared(all_gather)
    assert all_gather[:6] == push_key[:6]  # same op geometry and weights
    # Push padding counts: 4 rows padded past the limit take the all-gather op.
    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS", "12")
    assert op_mod._forward_key(moe, 4) == all_gather
    # A target push layer (no all-gather key) pushes every size.
    target = SimpleNamespace(
        **{op_mod._KEY_ATTR: push_key, op_mod._LARGE_KEY_ATTR: None}
    )
    assert op_mod._forward_key(target, 16) == push_key


def test_draft_program_inventory(monkeypatch, caplog):
    """One fused EP op shape per draft block warmup (padded bs x draft width),
    so the draft warmups compile every draft program; above PUSH_MAX_ROWS the
    all-gather op."""
    moe, push_key = _draft_push_moe(monkeypatch, shared_limit=10.0)
    model = torch.nn.Module()
    model.modules = lambda: iter([model, moe])
    width = 5
    counts = [bs * width for bs in (8, 16, 24, 32, 40, 48, 64)]
    inventory = op_mod.draft_program_inventory(model, counts + [fe.PUSH_MAX_ROWS + 8])
    push_name = op_mod._op_name(*push_key)
    # The host-side engagement line (the compiled forward logs nothing).
    with caplog.at_level("INFO", op_mod.logger.name):
        op_mod.log_draft_programs(model, [40])
    assert [
        r.getMessage() for r in caplog.records if "draft_fused_ep" in r.message
    ] == [
        "[moe] site=dsv41_draft_fused_ep layer=1 mode=decode t_local=40 op_rows=40 "
        f"used=True reason=push+shared_inop op={push_name}"
    ]
    assert inventory[:-1] == [(t, t, push_name) for t in counts]
    assert inventory[-1] == (
        fe.PUSH_MAX_ROWS + 8,
        fe.PUSH_MAX_ROWS + 8,
        op_mod._op_name(*op_mod._all_gather_key(push_key)),
    )
    # Push pad buckets apply to draft row counts too.
    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS", "48,96")
    assert [r for _, r, _ in op_mod.draft_program_inventory(model, [40, 80])] == [
        48,
        96,
    ]
    # A pad bucket above PUSH_MAX_ROWS sends the draft forward to all-gather.
    monkeypatch.setenv(
        "SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS", str(fe.PUSH_MAX_ROWS + 1024)
    )
    ((t, rows, name),) = op_mod.draft_program_inventory(model, [320])
    assert (t, rows) == (320, 320)
    assert name == op_mod._op_name(*op_mod._all_gather_key(push_key))
    monkeypatch.delenv("SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS")
    # Every draft layer counts: one keeping its shared expert outside the op
    # runs a different push program at the same row count.
    outside, outside_key = _draft_push_moe(monkeypatch, shared_limit=0.0)
    model.modules = lambda: iter([model, moe, outside])
    assert [n for _, _, n in op_mod.draft_program_inventory(model, [40])] == sorted(
        [push_name, op_mod._op_name(*outside_key)]
    )
    target = torch.nn.Module()
    target.modules = lambda: iter(
        [SimpleNamespace(**{op_mod.READY_ATTR: True, op_mod._DRAFT_ATTR: False})]
    )
    assert op_mod.draft_program_inventory(target, counts) == []


def _draft_stage(gmm, gate, shared, *, layer_id, topk=3, count=2):
    """A DSpark stage's MoE: is_nextn, built from the drafter's own config
    (_dspark_stage_config: its routed-expert count and top-k)."""
    stage = FakeMoE(
        _config(num_experts_per_tok=topk),
        gate,
        FakeExperts(gmm, 0, count),
        shared,
        layer_id=layer_id,
    )
    stage.is_nextn = True
    return stage


def _prepare_env(monkeypatch, *, ep=2):
    import sglang.srt.layers.moe as moe_pkg
    import sglang.srt.runtime_context as rc

    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP", "1")
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP", "1")
    monkeypatch.setattr(op_mod, "_build_op", lambda *key: "op")
    monkeypatch.setattr(op_mod, "_multimodal_enabled", lambda: False)
    monkeypatch.setattr(rc, "get_exec", lambda: _exec())
    monkeypatch.setattr(moe_pkg, "get_moe_a2a_backend", lambda: A2A_NONE)
    parallel = _parallel(
        attn_dp_size=ep,
        moe_ep_size=ep,
        moe_ep_rank=1,
        world_group=SimpleNamespace(world_size=ep),
    )
    monkeypatch.setattr(rc, "get_parallel", lambda: parallel)


def _dspark_model(stages):
    """A DeepseekV4ForCausalLMDSpark holding ``stages`` (no other state)."""
    from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark

    model = DeepseekV4ForCausalLMDSpark.__new__(DeepseekV4ForCausalLMDSpark)
    torch.nn.Module.__init__(model)
    model.stages = torch.nn.ModuleList(stages)
    return model


def test_draft_switch_engages_only_dspark_draft_stages(monkeypatch):
    """NextN layers of any other model (MTP / EAGLE drafts, whose forwards the
    draft switch was not built for) keep gmm_v2; a DSpark drafter with no layer
    on fused EP fails its startup."""
    _prepare_env(monkeypatch)
    monkeypatch.setattr(op_mod, "_build_op", lambda *key: pytest.fail("op built"))
    gate, shared = _parts(torch.bfloat16)
    gmm = _gmm_prepared(E, H, I)
    stages = [_draft_stage(gmm, gate, shared, layer_id=i) for i in range(2)]
    assert op_mod.prepare_model_for_dsv41_fused_ep(torch.nn.ModuleList(stages)) == 0
    assert all(stage.dp_local_forward is None for stage in stages)
    with pytest.raises(ValueError, match="no MoE layer of the draft"):
        op_mod.check_draft_fused_ep_engaged(_dspark_model(stages))
    # A draft config that is not V4.1 matches no layer at all: the error points
    # at the preparation's "has no DeepSeek-V4.1 MoE layer" line instead.
    for stage in stages:
        stage.config = copy.copy(stage.config)
        stage.config.model_type = "deepseek_v4"
    with pytest.raises(ValueError, match="has no DeepSeek-V4.1 MoE layer"):
        op_mod.check_draft_fused_ep_engaged(_dspark_model(stages))
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP", "0")
    op_mod.check_draft_fused_ep_engaged(_dspark_model(stages))


def test_draft_switch_prepares_draft_stages_with_their_own_config(monkeypatch, caplog):
    """On, each draft stage takes fused EP with the drafter's top-k (its op is
    not the target's) and logs its engagement; the target layers' ops are the
    same as with the switch off."""
    _prepare_env(monkeypatch)
    gate, shared = _parts(torch.bfloat16)
    gmm = _gmm_prepared(E, H, I)
    target = _moe(gmm, gate, shared, count=2, layer_id=0)
    stages = [_draft_stage(gmm, gate, shared, layer_id=i) for i in range(3)]
    with op_mod.kernel_override(None), caplog.at_level("INFO", op_mod.logger.name):
        assert op_mod.prepare_model_for_dsv41_fused_ep(target) == 1
        target_key = getattr(target, op_mod._KEY_ATTR)
        assert op_mod.prepare_model_for_dsv41_fused_ep(_dspark_model(stages)) == 3
    assert target_key[1] == TOPK and not getattr(target, op_mod._DRAFT_ATTR)
    for stage in stages:
        key = getattr(stage, op_mod._KEY_ATTR)
        assert key == target_key[:1] + (3,) + target_key[2:]
        assert getattr(stage, op_mod._DRAFT_ATTR)
        assert stage.dp_local_forward.func is op_mod.forward_fused_ep_moe
        assert stage.experts.w13_weight.numel() == 0  # gmm_v2 tensors released
    lines = [
        r.getMessage() for r in caplog.records if "dsv41_draft_fused_ep" in r.message
    ]
    assert lines == [
        f"[moe] site=dsv41_draft_fused_ep layer={i} mode=prepare t_local=0 live=0 "
        "used=True reason=all_gather"
        for i in range(3)
    ]
    op_mod.check_draft_fused_ep_engaged(_dspark_model(stages))


def test_draft_expert_format_default_follows_the_target(monkeypatch):
    from sglang_tpu import dsv4_mxfp4_k32z as k32z

    monkeypatch.delenv("SGLANG_TPU_DSV41_DRAFT_EXPERT_FORMAT", raising=False)
    monkeypatch.delenv("SGLANG_TPU_DSV41_EXPERT_FORMAT", raising=False)
    layer = torch.nn.Module()
    assert not k32z.draft_k32z_only()
    assert not k32z.defer_to_fused_ep(layer)
    assert not k32z.is_deferred(layer)
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_EXPERT_FORMAT", "bogus")
    with pytest.raises(ValueError, match="DRAFT_EXPERT_FORMAT"):
        k32z.draft_k32z_only()


def test_draft_k32z_only_needs_the_draft_switch(monkeypatch):
    from sglang_tpu import dsv4_mxfp4_k32z as k32z

    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_EXPERT_FORMAT", "k32z")
    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP", "1")
    monkeypatch.delenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP", raising=False)
    assert k32z.draft_k32z_only()
    with pytest.raises(ValueError, match="DRAFT_FUSED_EP"):
        k32z.check_expert_format_env()
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP", "1")
    layer = torch.nn.Module()
    assert k32z.defer_to_fused_ep(layer) and k32z.is_deferred(layer)
    monkeypatch.setenv("SGLANG_TPU_DSV41_EXPERT_FORMAT", "k32z")
    assert not k32z.draft_k32z_only()  # the whole model is K32Z already


def test_draft_k32z_only_keeps_the_target_k512(monkeypatch):
    """Draft-only K32Z: the target's deferred experts take the K512 layout before
    its preparation; the draft's stay deferred into theirs (the K32Z operands)."""
    import sglang_tpu.dsv4_mxfp4_moe as mxfp4_moe
    from sglang_tpu import dsv4_mxfp4_k32z as k32z

    _prepare_env(monkeypatch)
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_EXPERT_FORMAT", "k32z")
    k512 = []
    monkeypatch.setattr(
        mxfp4_moe, "prepare_tpu_dsv4_mxfp4_moe_weights", lambda m: k512.append(m)
    )
    seen = []
    monkeypatch.setattr(
        op_mod,
        "prepare_moe_layer_for_fused_ep",
        lambda m, **kw: seen.append((m, k32z.is_deferred(m.experts))) or False,
    )
    gate, shared = _parts(torch.bfloat16)
    gmm = _gmm_prepared(E, H, I)
    target = _moe(gmm, gate, shared, count=2, layer_id=0)
    stages = [_draft_stage(gmm, gate, shared, layer_id=i) for i in range(2)]
    for m in [target, *stages]:
        assert k32z.defer_to_fused_ep(m.experts)
    op_mod.prepare_model_for_dsv41_fused_ep(target)
    assert seen == [(target, False)] and k512 == [target.experts]
    op_mod.prepare_model_for_dsv41_fused_ep(_dspark_model(stages))
    assert seen[1:] == [(stage, True) for stage in stages]


def test_draft_fused_ep_off_leaves_the_draft_experts_k512(monkeypatch):
    """K32Z for the model with the draft switch off: the drafter's MoE stages keep
    gmm_v2, so their deferred experts take the K512 layout (and a draft-only K32Z
    is refused without the draft switch)."""
    import sglang_tpu.dsv4_mxfp4_moe as mxfp4_moe
    from sglang_tpu import dsv4_mxfp4_k32z as k32z

    _prepare_env(monkeypatch)
    monkeypatch.setenv("SGLANG_TPU_DSV41_EXPERT_FORMAT", "k32z")
    monkeypatch.delenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP")
    k512 = []
    monkeypatch.setattr(
        mxfp4_moe, "prepare_tpu_dsv4_mxfp4_moe_weights", lambda m: k512.append(m)
    )
    monkeypatch.setattr(op_mod, "_build_op", lambda *key: pytest.fail("op built"))
    gate, shared = _parts(torch.bfloat16)
    gmm = _gmm_prepared(E, H, I)
    stages = [_draft_stage(gmm, gate, shared, layer_id=i) for i in range(2)]
    for stage in stages:
        assert k32z.defer_to_fused_ep(stage.experts)
    assert op_mod.prepare_model_for_dsv41_fused_ep(_dspark_model(stages)) == 0
    assert k512 == [stage.experts for stage in stages]
    assert not any(k32z.is_deferred(stage.experts) for stage in stages)
    # A draft K32Z request without the draft switch is refused whatever the
    # target's format (with a K32Z target it would otherwise be ignored).
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_EXPERT_FORMAT", "k32z")
    for target in ("k32z", "k512"):
        monkeypatch.setenv("SGLANG_TPU_DSV41_EXPERT_FORMAT", target)
        with pytest.raises(ValueError, match="DRAFT_FUSED_EP"):
            k32z.check_expert_format_env()
    # An explicit K512 draft under a K32Z target has no path: refused too.
    monkeypatch.setenv("SGLANG_TPU_DSV41_EXPERT_FORMAT", "k32z")
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_EXPERT_FORMAT", "k512")
    with pytest.raises(ValueError, match="not supported"):
        k32z.check_expert_format_env()


@pytest.mark.parametrize(
    "breakage, unmet",
    [
        (lambda m: setattr(m, "_shared_expert_tp1", False), "SHARED_EXPERT_TP1"),
        (
            lambda m: setattr(m.experts.quant_method, "is_fp4_expert", False),
            "FP4 experts",
        ),
        (lambda m: setattr(m.config, "scoring_func", "sigmoid"), "sqrtsoftplus"),
        (
            lambda m: setattr(
                m.gate,
                "e_score_correction_bias",
                torch.nn.Parameter(torch.zeros(E, dtype=torch.bfloat16)),
            ),
            "fp32 correction bias",
        ),
        (lambda m: setattr(m.experts, "num_local_experts", 3), "split evenly"),
    ],
    ids=["shared_tp1", "fp4", "scoring", "bias", "ep_split"],
)
def test_draft_stage_layer_requirements(monkeypatch, breakage, unmet):
    """Switch on, a draft stage is held to every per-layer requirement (its own
    config, loaded experts and shared expert): a refused one fails the load."""
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP", "1")
    monkeypatch.setattr(op_mod, "_build_op", lambda *key: pytest.fail("op built"))
    gate, shared = _parts(torch.bfloat16)
    stage = _draft_stage(
        _gmm_prepared(E, H, I), copy.deepcopy(gate), shared, layer_id=0
    )
    stage.config = copy.copy(stage.config)
    breakage(stage)
    with pytest.raises(ValueError, match=unmet):
        op_mod.prepare_moe_layer_for_fused_ep(
            stage, ep=2, ep_rank=0, multimodal_enabled=False, dspark_draft=True
        )
    assert stage.dp_local_forward is None


def test_placed_draft_stage_is_refused(monkeypatch):
    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP", "1")
    gate, shared = _parts(torch.bfloat16)
    stage = _draft_stage(_gmm_prepared(E, H, I), gate, shared, layer_id=0)
    setattr(stage.experts, el.LAYOUT_RANK_ATTR, 0)
    setattr(
        stage.experts,
        el.FILLED_ATTR,
        {"w13_weight": {0: 1, 1: 1}, "w2_weight": {0: 1, 1: 1}},
    )
    with pytest.raises(ValueError, match="logical order"):
        op_mod.prepare_moe_layer_for_fused_ep(
            stage, ep=2, ep_rank=0, multimodal_enabled=False, dspark_draft=True
        )
    assert stage.experts.w13_weight.numel() > 0


def test_draft_shared_expert_outside_op_when_not_inop_fp8(monkeypatch, caplog):
    """With the in-op shared expert selected, a draft stage whose loaded shared
    expert is not the per-channel FP8 SwiGLU adds it outside the push op (the
    target refuses such a layer)."""
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP", "1")
    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP_DISPATCH", "push")
    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP_PUSH_SHARED_INOP", "1")
    monkeypatch.setattr(op_mod, "_build_op", lambda *key: "op")
    gate, _ = _parts(torch.bfloat16)
    bf16_linear = SimpleNamespace(
        weight=torch.zeros(H, 2 * SHARED_I, dtype=torch.bfloat16),
        weight_scale=None,
        weight_block_size=None,
    )
    mlp = SimpleNamespace(
        swiglu_limit=10.0, gate_up_proj=bf16_linear, down_proj=bf16_linear
    )
    gmm = _gmm_prepared(E, H, I)
    target = _moe(gmm, gate, mlp, count=2, layer_id=0)
    with op_mod.kernel_override(None):
        with pytest.raises(ValueError, match="not a 2-D float8_e4m3fn"):
            op_mod.prepare_moe_layer_for_fused_ep(
                target, ep=2, ep_rank=0, multimodal_enabled=False
            )
        stage = _draft_stage(gmm, gate, mlp, layer_id=0)
        with caplog.at_level("INFO", op_mod.logger.name):
            assert op_mod.prepare_moe_layer_for_fused_ep(
                stage, ep=2, ep_rank=0, multimodal_enabled=False, dspark_draft=True
            )
    key = getattr(stage, op_mod._KEY_ATTR)
    assert key[8] == fe.DISPATCH_PUSH and not op_mod.key_has_shared(key)
    assert getattr(stage, op_mod._LARGE_KEY_ATTR) == op_mod._all_gather_key(key)
    (line,) = [r.getMessage() for r in caplog.records if "draft_fused_ep" in r.message]
    assert "used=True reason=push; shared expert outside the op: gate_up weight" in line


def test_draft_forward_compiles_once_without_graph_breaks(monkeypatch):
    """Under torch.compile (fullgraph, no graph break allowed on TPU) the draft
    forward must trace once per shape: an engagement log or a module-level
    logged-set inside it would break the graph or guard on the set, so the
    first served forward after warmup would recompile."""
    from torch._dynamo.testing import CompileCounter

    from sglang.srt.model_executor.forward_mode import ForwardMode

    torch._dynamo.reset()
    t = 8
    key = op_mod._op_key(
        2, 3, True, SCALE, I, "ep", dispatch=fe.DISPATCH_PUSH, shared_limit=10.0
    )
    gate = torch.nn.Linear(H, E, bias=False)
    moe = SimpleNamespace(
        **{
            op_mod._KEY_ATTR: key,
            op_mod._DRAFT_ATTR: True,
            op_mod._LARGE_KEY_ATTR: op_mod._all_gather_key(key),
        },
        layer_id=0,
        gate=gate,
        _forward_shared_experts=lambda h: h,
    )
    monkeypatch.setattr(op_mod, "_DRAFT_LOGGED", set())
    monkeypatch.setattr(op_mod, "_PAD_LOGGED", set())
    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP_PUSH_PAD_ROWS", "16")
    monkeypatch.setattr(op_mod, "apply_fused_ep", lambda m, h, g, *, key: h * 2)

    def batch(live):
        return SimpleNamespace(
            dp_padding_mode=MaxLen(),
            global_num_tokens_cpu=[t, t],
            num_token_non_padded=torch.tensor(live),
            forward_mode=ForwardMode.TARGET_VERIFY,
        )

    counter = CompileCounter()
    compiled = torch.compile(
        lambda h, fb: op_mod.forward_fused_ep_moe(moe, h, fb),
        backend=counter,
        fullgraph=True,
    )
    with torch.no_grad():
        for live in (5, 3):
            h = torch.randn(t, H)
            out = compiled(h, batch(live))
            assert torch.equal(out, h * 2)
    assert counter.frame_count == 1
    torch._dynamo.reset()
