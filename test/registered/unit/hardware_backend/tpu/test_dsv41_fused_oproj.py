"""DeepSeek-V4.1 fused output projection (wo_a + wo_b): CPU checks.

The kernel itself needs a v7 TPU; here its arithmetic (``reference_output_projection``)
is checked against the default path, the weight layout round trip, the hook routing,
and that the kernel lowers for TPU.
"""

from types import SimpleNamespace

import pytest
import torch

from sglang_tpu.models.deepseek_v41 import output_projection as oproj

try:
    from sglang.test.ci.ci_register import register_tpu_ci
except ImportError:  # minimal env without SGLang's runtime dependencies

    def register_tpu_ci(*_args, **_kwargs):
        return None


register_tpu_ci(est_time=45, suite="stage-a-test-tpu-unit", chips=1)

G, R, D, H, HD, N = 8, 1024, 4096, 64, 512, 5120
# Env fields are set with monkeypatch.setenv(field.name, ...), never by patching a
# field's ``get``: monkeypatch's undo re-sets the bound method as an instance
# attribute, which test_dsv41_env_freeze.py later sees as a leftover wrapper.


def _wo_b_fp8(seed=1):
    """A wo_b in the TPU FP8 linear's post-load layout: FP8 [K, N], FP32 [N] scale."""
    g = torch.Generator().manual_seed(seed)
    w = torch.randn(G * R, N, generator=g) * 0.02
    scale = torch.clamp(w.abs().amax(dim=0) / 448.0, min=1e-12)
    return (w / scale).to(torch.float8_e4m3fn), scale


def _default_wo_b(y, wb, sb):
    """apply_tpu_fp8_linear's math: per-row FP32 amax/448 scale, FP8 dot, scales."""
    x_scale = torch.clamp(y.abs().amax(dim=1, keepdim=True).float() / 448.0, min=1e-12)
    x_q = (y.float() / x_scale).to(torch.float8_e4m3fn)
    out = (x_q.float() @ wb.float()) * x_scale * sb.reshape(1, -1).float()
    return out.to(y.dtype)


def _default_path(x, wo_a_bf16, wb, sb):
    """BF16 grouped wo_a einsum, then the default FP8 wo_b."""
    t = x.shape[0]
    y = torch.einsum("tgd,grd->tgr", x.reshape(t, G, D), wo_a_bf16.view(G, R, D))
    return _default_wo_b(y.flatten(1), wb, sb)


def _close(a, b):
    a, b = a.float().flatten(), b.float().flatten()
    rel = (a - b).norm() / b.norm()
    cos = torch.nn.functional.cosine_similarity(a, b, dim=0)
    return rel.item(), cos.item()


def test_quantize_wo_a_layout_round_trip_is_exact():
    # Small integers with one 448 per output channel quantize to FP8 exactly
    # (scale 1), so any layout slip shows as a mismatch.
    g = torch.Generator().manual_seed(0)
    w = torch.randint(-8, 9, (G * R, D), generator=g).float()
    w[:, 0] = 448.0
    w = w.to(torch.bfloat16)
    wa, sa = oproj.quantize_wo_a(w)
    assert wa.shape == (D, G * R) and wa.dtype == torch.float8_e4m3fn
    assert sa.shape == (G * R,) and torch.all(sa == 1.0)
    back = oproj.dequantize_wo_a(wa, sa)
    assert back.shape == (G, R, D)
    assert torch.equal(back, w.view(G, R, D))
    # Group g's output channel r is column g * R + r.
    assert torch.equal(wa[:, 3 * R + 5].float(), w.view(G, R, D)[3, 5].float())


@pytest.mark.parametrize("tokens", [6, 48])
def test_reference_is_close_to_default_path(tokens):
    g = torch.Generator().manual_seed(3)
    x = (torch.randn(tokens, H, HD, generator=g)).to(torch.bfloat16)
    wo_a = (torch.randn(G * R, D, generator=g) * 0.02).to(torch.bfloat16)
    wb, sb = _wo_b_fp8()
    wa, sa = oproj.quantize_wo_a(wo_a)
    fused = oproj.reference_output_projection(x, wa, sa, wb, sb)
    assert fused.shape == (tokens, N) and fused.dtype == torch.bfloat16
    rel, cos = _close(fused, _default_path(x, wo_a, wb, sb))
    # FP8 activations + per-channel FP8 wo_a vs a BF16 einsum.
    assert rel < 0.06 and cos > 0.998, (rel, cos)


def test_token_envelope():
    # Every positive count runs the kernel, incl. the vendored-excluded 321..415
    # (e.g. the 384-row bs64 verify), as two tiles.
    for t in (1, 6, 48, 96, 192, 288, 320, 321, 384, 415, 416, 1024, 2048):
        assert oproj.token_count_supported(t), t
    assert not oproj.token_count_supported(0)
    from sglang_tpu.kernels import dsv41_output_projection as kernel

    assert kernel.token_tiles(384) == (2, 192, 0)


class _FakeWoB(torch.nn.Module):
    def __init__(self, wb, sb):
        super().__init__()
        self.weight = torch.nn.Parameter(wb, requires_grad=False)
        self.weight_scale = torch.nn.Parameter(sb.reshape(-1, 1), requires_grad=False)
        self.bias = None
        self.calls = 0

    def forward(self, y, skip_all_reduce=False):
        self.calls += 1
        return _default_wo_b(y, self.weight, self.weight_scale.reshape(-1)), None


def _fake_layer(layer_id=3, seed=4):
    g = torch.Generator().manual_seed(seed)
    attn = torch.nn.Module()
    attn.is_dsv41 = True
    attn.attn_tp_size = 1
    attn.n_local_heads, attn.n_local_groups, attn.o_lora_rank = H, G, R
    attn.layer_id = layer_id
    attn.wo_a = torch.nn.Module()
    attn.wo_a.weight = torch.nn.Parameter(
        (torch.randn(G * R, D, generator=g) * 0.02).to(torch.bfloat16),
        requires_grad=False,
    )
    attn.wo_b = _FakeWoB(*_wo_b_fp8())
    return attn


def test_unmet_requirements_and_prepare_layer():
    attn = _fake_layer()
    assert oproj.unmet_layer_requirements(attn) == []
    bad = _fake_layer()
    bad.attn_tp_size = 2
    assert any("attn_tp_size" in m for m in oproj.unmet_layer_requirements(bad))
    mega = _fake_layer()
    mega.use_mega_attention = True
    assert any("mega" in m for m in oproj.unmet_layer_requirements(mega))

    wo_a_bf16 = attn.wo_a.weight.data.clone()
    oproj.prepare_layer(attn)
    assert getattr(attn, oproj._ENABLED_ATTR)
    assert attn.wo_a.weight.numel() == 0  # BF16 copy released
    assert attn.dsv41_oproj_wa.shape == (D, G * R)
    assert attn.dsv41_oproj_sb.shape == (N,)
    wa, sa = oproj.quantize_wo_a(wo_a_bf16)
    assert torch.equal(attn.dsv41_oproj_wa.data.float(), wa.float())
    assert torch.equal(attn.dsv41_oproj_sa.data, sa)


@pytest.fixture
def routed(monkeypatch):
    """Kernel op -> the torch reference; backend inverse RoPE -> identity (CSA2)."""
    calls = []

    def fake_op(x, wa, sa, wb, sb):
        calls.append(x.shape[0])
        return oproj.reference_output_projection(x, wa, sa, wb, sb)

    monkeypatch.setattr(oproj, "register_op", lambda: fake_op)
    backend = SimpleNamespace(apply_mqa_inv_rope=lambda layer, o, positions: o)
    import sglang.srt.model_executor.forward_context as fc

    monkeypatch.setattr(fc, "get_attn_backend", lambda: backend)
    return calls


def _project(attn, x, forward_batch=None):
    def original_a(*args, **kwargs):
        raise AssertionError("prepared layer must not run the default wo_a")

    def original_b(*args, **kwargs):
        raise AssertionError("prepared layer must not run the default wo_b")

    pre = oproj.project_wo_a(
        original_a,
        attn,
        x,
        positions=None,
        forward_batch=forward_batch,
        inv_rope=None,
        wo_a_quant_freqs=None,
    )
    assert isinstance(pre, oproj.PreWoA)
    return oproj.project_wo_b(original_b, attn, pre, False)


def test_prepared_layer_runs_kernel(routed):
    attn = _fake_layer()
    oproj.prepare_layer(attn)
    x = torch.randn(48, H, HD).to(torch.bfloat16)
    out = _project(attn, x)
    assert routed == [48] and attn.wo_b.calls == 0
    ref = oproj.reference_output_projection(
        x,
        attn.dsv41_oproj_wa,
        attn.dsv41_oproj_sa,
        attn.wo_b.weight,
        attn.dsv41_oproj_sb,
    )
    assert torch.equal(out, ref)


def test_bs64_verify_rows_run_the_kernel(routed):
    """384 rows (bs64 x 6) used to fall back to a per-call FP8 dequantization."""
    attn = _fake_layer()
    oproj.prepare_layer(attn)
    x = torch.randn(384, H, HD).to(torch.bfloat16)
    out = _project(attn, x)
    assert routed == [384] and attn.wo_b.calls == 0 and out.shape == (384, N)


def test_non_bf16_input_is_cast(routed):
    attn = _fake_layer()
    oproj.prepare_layer(attn)
    out = _project(attn, torch.randn(12, H, HD, dtype=torch.float32))
    assert routed == [12] and out.dtype == torch.bfloat16


def test_empty_batch(routed):
    attn = _fake_layer()
    oproj.prepare_layer(attn)
    out = _project(attn, torch.empty(0, H, HD, dtype=torch.bfloat16))
    assert out.shape == (0, N) and routed == []


def test_unprepared_layer_uses_default():
    attn = _fake_layer()
    seen = []
    out = oproj.project_wo_a(
        lambda *a, **k: seen.append("a") or "A",
        attn,
        None,
        positions=None,
        forward_batch=None,
        inv_rope=None,
        wo_a_quant_freqs=None,
    )
    assert out == "A"
    assert oproj.project_wo_b(lambda *a: seen.append("b") or "B", attn, "y") == "B"
    assert seen == ["a", "b"]


def test_kernel_lowers_for_tpu(monkeypatch):
    jax = pytest.importorskip("jax")
    from jax.experimental.pallas import tpu as pltpu

    try:
        from jax._src import tpu_info  # noqa: F401
    except ImportError:
        tpu_info = None
    if not hasattr(pltpu, "matmul_push_rhs") or tpu_info is None:
        pytest.skip(f"jax {jax.__version__}: the kernel targets jax 0.11.2")
    import jax.numpy as jnp
    from jax._src import tpu_info as core_tpu_info  # noqa: F401  (JAX >= 0.11)

    import sglang_tpu.pallas_export as pallas_export
    from sglang_tpu.kernels import dsv41_output_projection as kernel
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    monkeypatch.setattr(kernel, "get_tpu_version", lambda: 7)
    # No torch_tpu on a CPU host: report the TPU7x device the kernel targets.
    monkeypatch.setattr(pallas_export, "get_torch_tpu_device_kind", lambda: "TPU7x")
    # 321 / 385 / 415 run a full tile then an aliased shorter one.
    for tokens in (6, 288, 321, 384, 385, 415, 416, 1024):
        args = (
            jax.ShapeDtypeStruct((tokens, H, HD), jnp.bfloat16),
            jax.ShapeDtypeStruct((D, G * R), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((G * R,), jnp.float32),
            jax.ShapeDtypeStruct((G * R, N), jnp.float8_e4m3fn),
            jax.ShapeDtypeStruct((N,), jnp.float32),
        )
        with tpu_info_for_cpu_export():
            exported = jax.export.export(
                jax.jit(oproj.fused_any_tokens), platforms=("tpu",)
            )(*args)
        assert exported.out_avals[0].shape == (tokens, N)


def _oproj_args(jax, tokens):
    import jax.numpy as jnp

    return (
        jax.ShapeDtypeStruct((tokens, H, HD), jnp.bfloat16),
        jax.ShapeDtypeStruct((D, G * R), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((G * R,), jnp.float32),
        jax.ShapeDtypeStruct((G * R, N), jnp.float8_e4m3fn),
        jax.ShapeDtypeStruct((N,), jnp.float32),
    )


def test_decode_vmem_limit_predicate():
    from sglang_tpu.kernels import dsv41_output_projection as kernel

    mib = 1024**2
    for tokens in (1, 6, 24, 64):
        assert kernel.decode_vmem_limit(tokens, 1, True) == 48 * mib
        assert kernel.decode_vmem_limit(tokens, 1, False) == 64 * mib
    assert kernel.decode_vmem_limit(65, 1, True) == 64 * mib
    assert kernel.decode_vmem_limit(32, 2, True) == 64 * mib


def test_decode_vmem_seam_sets_the_oproj_vmem_limit(monkeypatch):
    """SGLANG_TPU_DSV41_DECODE_VMEM_SEAM: one tile of <= 64 rows claims 48 MiB;
    larger or multi-tile counts, and every count with the env off, keep 64 MiB."""
    import re

    jax = pytest.importorskip("jax")
    from jax.experimental.pallas import tpu as pltpu

    try:
        from jax._src import tpu_info  # noqa: F401
    except ImportError:
        tpu_info = None
    if not hasattr(pltpu, "matmul_push_rhs") or tpu_info is None:
        pytest.skip(f"jax {jax.__version__}: the kernel targets jax 0.11.2")
    import sglang_tpu.pallas_export as pallas_export
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kernels import dsv41_output_projection as kernel
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    monkeypatch.setattr(kernel, "get_tpu_version", lambda: 7)
    monkeypatch.setattr(pallas_export, "get_torch_tpu_device_kind", lambda: "TPU7x")

    def limits(tokens, on):
        # A fresh callable per trace: JAX caches traces by function identity.
        with (
            tpu_envs.SGLANG_TPU_DSV41_DECODE_VMEM_SEAM.override(on),
            tpu_info_for_cpu_export(),
        ):
            jaxpr = jax.make_jaxpr(lambda *a: oproj.fused_any_tokens(*a))(
                *_oproj_args(jax, tokens)
            )
        return [int(v) >> 20 for v in re.findall(r"vmem_limit_bytes=(\d+)", str(jaxpr))]

    for tokens in (6, 24, 64):
        assert limits(tokens, True) == [48], tokens
        assert limits(tokens, False) == [64], tokens
    for tokens, calls in ((65, 1), (288, 1), (321, 2)):
        assert limits(tokens, True) == [64] * calls, tokens
        assert limits(tokens, False) == [64] * calls, tokens
    with (
        tpu_envs.SGLANG_TPU_DSV41_DECODE_VMEM_SEAM.override(True),
        tpu_info_for_cpu_export(),
    ):
        exported = jax.export.export(
            jax.jit(lambda *a: oproj.fused_any_tokens(*a)), platforms=("tpu",)
        )(*_oproj_args(jax, 64))
    assert exported.out_avals[0].shape == (64, N)


def test_decode_vmem_seam_oproj_engagement_logged_once(monkeypatch):
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setattr(oproj, "_LOGGED", set())
    with tpu_envs.SGLANG_TPU_DSV41_DECODE_VMEM_SEAM.override(True):
        assert oproj._decode_vmem_headroom(count=0, tokens=0, rest=24)
        assert oproj._decode_vmem_headroom(count=0, tokens=0, rest=24)
        assert oproj._decode_vmem_headroom(count=0, tokens=0, rest=96)
    with tpu_envs.SGLANG_TPU_DSV41_DECODE_VMEM_SEAM.override(False):
        assert not oproj._decode_vmem_headroom(count=0, tokens=0, rest=24)
    assert oproj._LOGGED == {("decode_vmem_seam", 24)}


def _jax_tpu7x():
    jax = pytest.importorskip("jax")
    if jax.default_backend() != "tpu" or "7" not in jax.devices()[0].device_kind:
        pytest.skip("TPU7x JAX backend (TPU CI)")
    return jax


def test_decode_vmem_seam_t64_compiles_and_is_bitwise():
    """TPU7x: the T64 tile fits the 48 MiB claim (Mosaic would fail the compile
    otherwise) and returns the same bits as the 64 MiB build."""
    jax = _jax_tpu7x()
    import jax.numpy as jnp
    import numpy as np

    from sglang_tpu.envs import envs as tpu_envs

    keys = jax.random.split(jax.random.key(0), 5)
    x = (jax.random.normal(keys[0], (64, H, HD), jnp.float32) * 0.5).astype(
        jnp.bfloat16
    )
    wa = (jax.random.normal(keys[1], (D, G * R)) * 8).astype(jnp.float8_e4m3fn)
    sa = jax.random.uniform(keys[2], (G * R,), minval=1e-4, maxval=1e-3)
    wb = (jax.random.normal(keys[3], (G * R, N)) * 8).astype(jnp.float8_e4m3fn)
    sb = jax.random.uniform(keys[4], (N,), minval=1e-4, maxval=1e-3)
    outs = []
    for on in (False, True):
        with tpu_envs.SGLANG_TPU_DSV41_DECODE_VMEM_SEAM.override(on):
            fn = jax.jit(lambda *a: oproj.fused_any_tokens(*a))
            outs.append(np.asarray(fn(x, wa, sa, wb, sb)))
    assert np.isfinite(outs[0].astype(np.float32)).all()
    np.testing.assert_array_equal(outs[0].view(np.uint8), outs[1].view(np.uint8))


@pytest.mark.parametrize("total", [1024, 2048])
def test_extend_tile_352_with_row_mask_compiles_and_is_bitwise(total):
    """TPU7x: 352-row extend tiles (SGLANG_TPU_DSV41_OPROJ_EXTEND_TILE_352) with
    the in-kernel row mask (one more VMEM input) fit the 64 MiB claim and return
    the same bits as the 320-row tiling, masked rows zero."""
    jax = _jax_tpu7x()
    import jax.numpy as jnp
    import numpy as np

    from sglang_tpu.envs import envs as tpu_envs

    keys = jax.random.split(jax.random.key(1), 5)
    x = (jax.random.normal(keys[0], (total, H, HD), jnp.float32) * 0.5).astype(
        jnp.bfloat16
    )
    wa = (jax.random.normal(keys[1], (D, G * R)) * 8).astype(jnp.float8_e4m3fn)
    sa = jax.random.uniform(keys[2], (G * R,), minval=1e-4, maxval=1e-3)
    wb = (jax.random.normal(keys[3], (G * R, N)) * 8).astype(jnp.float8_e4m3fn)
    sb = jax.random.uniform(keys[4], (N,), minval=1e-4, maxval=1e-3)
    valid = (jnp.arange(total) % 7 != 3).astype(jnp.int32)
    outs = []
    for on in (False, True):
        with tpu_envs.SGLANG_TPU_DSV41_OPROJ_EXTEND_TILE_352.override(on):
            fn = jax.jit(lambda *a: oproj.fused_any_tokens(*a))
            outs.append(np.asarray(fn(x, wa, sa, wb, sb, valid)))
    assert np.isfinite(outs[0].astype(np.float32)).all()
    assert not outs[1][np.asarray(valid) == 0].view(np.uint16).any()
    assert outs[1][np.asarray(valid) != 0].view(np.uint16).any()
    np.testing.assert_array_equal(outs[0].view(np.uint8), outs[1].view(np.uint8))


@pytest.mark.parametrize("total", [2176, 4096])
@pytest.mark.parametrize("masked", [False, True])
def test_tile_384_output_windows_in_y_compile_and_are_bitwise(total, masked):
    """TPU7x: 384-row extend tiles with the wo_b output windows in y's dead
    columns (SGLANG_TPU_DSV41_OPROJ_TILE_384) fit the unchanged 64 MiB claim
    and return the same bits as the 352-row tiling with its own output buffer,
    masked rows zero."""
    jax = _jax_tpu7x()
    import jax.numpy as jnp
    import numpy as np

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kernels import dsv41_output_projection as kernel

    keys = jax.random.split(jax.random.key(2), 5)
    x = (jax.random.normal(keys[0], (total, H, HD), jnp.float32) * 0.5).astype(
        jnp.bfloat16
    )
    wa = (jax.random.normal(keys[1], (D, G * R)) * 8).astype(jnp.float8_e4m3fn)
    sa = jax.random.uniform(keys[2], (G * R,), minval=1e-4, maxval=1e-3)
    wb = (jax.random.normal(keys[3], (G * R, N)) * 8).astype(jnp.float8_e4m3fn)
    sb = jax.random.uniform(keys[4], (N,), minval=1e-4, maxval=1e-3)
    valid = (jnp.arange(total) % 7 != 3).astype(jnp.int32)
    args = (x, wa, sa, wb, sb) + ((valid,) if masked else ())
    outs = []
    with tpu_envs.SGLANG_TPU_DSV41_OPROJ_EXTEND_TILE_352.override(True):
        for on in (False, True):
            with tpu_envs.SGLANG_TPU_DSV41_OPROJ_TILE_384.override(on):
                assert kernel._tile_384(total) is on
                fn = jax.jit(lambda *a: oproj.fused_any_tokens(*a))
                outs.append(np.asarray(fn(*args)))
    assert np.isfinite(outs[0].astype(np.float32)).all()
    if masked:
        assert not outs[1][np.asarray(valid) == 0].view(np.uint16).any()
    np.testing.assert_array_equal(outs[0].view(np.uint8), outs[1].view(np.uint8))


def test_hook_specs_only_with_env(monkeypatch):
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.models.deepseek_v41 import hooks as dsv41_hooks

    monkeypatch.delenv("SGLANG_TPU_DSV41_FUSED_OPROJ", raising=False)
    assert dsv41_hooks.fused_oproj_hook_specs() == []
    off = dsv41_hooks.hook_specs()
    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_OPROJ", "1")
    on = dsv41_hooks.hook_specs()
    assert on[: len(off)] == off, "the default hooks keep their order"
    mqa = "sglang.srt.models.deepseek_v4.MQALayer"
    assert on[len(off) :] == [
        (
            "sglang.srt.model_loader.loader.DefaultModelLoader.postprocess_weights",
            dsv41_hooks.prepare_tpu_dsv41_fused_oproj,
            HookType.AFTER,
        ),
        (
            f"{mqa}._project_wo_a",
            dsv41_hooks.tpu_dsv41_fused_oproj_wo_a,
            HookType.AROUND,
        ),
        (
            f"{mqa}._project_wo_b",
            dsv41_hooks.tpu_dsv41_fused_oproj_wo_b,
            HookType.AROUND,
        ),
    ]


def test_seam_in_core_source():
    """The attention forward hands _project_wo_a's result straight to _project_wo_b,
    which the PreWoA pass-through relies on (read from source: deepseek_v4 does not
    import in the minimal env)."""
    import os
    import re

    path = os.path.join(
        os.path.dirname(oproj.__file__),
        *[".."] * 3,
        "python/sglang/srt/models/deepseek_v4.py",
    )
    src = open(path).read()
    assert "class MQALayer(" in src
    assert (
        "def _project_wo_a(self, o, *, positions, forward_batch, inv_rope, wo_a_quant_freqs):"
        in src
    )
    assert "def _project_wo_b(self, o, defer_all_reduce: bool = False):" in src
    assert re.search(
        r"o = self\._project_wo_a\(\s*o,\s*positions=positions,\s*forward_batch=forward_batch,"
        r"\s*inv_rope=inv_rope,\s*wo_a_quant_freqs=wo_a_quant_freqs,\s*\)\s*"
        r"return self\._project_wo_b\(o, defer_all_reduce\)",
        src,
    ), "the wo_a -> wo_b hand-off changed"
    # The other _project_wo_b caller is the mega-attention path, which
    # unmet_layer_requirements excludes.
    assert (
        src.count("self._project_wo_a(") == 1 and src.count("self._project_wo_b(") == 2
    )
    mega = re.search(
        r"if self\.use_mega_attention:\s*o = self\._forward_mega\([^)]*\)\s*return self\._project_wo_b\(o, defer_all_reduce\)",
        src,
    )
    assert mega, "the mega-attention caller of _project_wo_b changed"


def test_register_op_passes_annotation_objects(monkeypatch):
    """torch_tpu's _verify_signature rejects string annotations, which this module's
    ``from __future__ import annotations`` would otherwise produce (server boot failed
    with "Invalid signature for JAX function")."""
    import inspect
    import sys
    import types

    jax = pytest.importorskip("jax")
    captured = {}

    class _Op:
        def register_fake(self, fn):
            captured["fake"] = fn

    def fake_export(name, function, **kwargs):
        captured["name"], captured["fn"] = name, function
        return _Op()

    stub = types.ModuleType("sglang_tpu.pallas_jax_op")
    stub.cpu_export_jax_op = fake_export
    monkeypatch.setitem(sys.modules, "sglang_tpu.pallas_jax_op", stub)
    monkeypatch.setattr(oproj, "_OP", None)
    oproj.register_op()
    sig = inspect.signature(captured["fn"], follow_wrapped=False)
    assert list(sig.parameters) == ["x", "wa", "sa", "wb", "sb"]
    assert all(p.annotation is jax.Array for p in sig.parameters.values())
    assert sig.return_annotation is jax.Array
    x = torch.empty(12, H, HD, dtype=torch.bfloat16)
    wb = torch.empty(G * R, N, dtype=torch.float8_e4m3fn)
    assert captured["fake"](x, None, None, wb, None).shape == (12, N)


def test_kernel_parameters_own_their_storage():
    """No view-shaped Parameters reach the compiled program (each is materialized
    per call on TPU): sb used to be a view of wo_b's [N, 1] weight_scale."""
    attn = _fake_layer()
    oproj.prepare_layer(attn)
    for name in ("dsv41_oproj_wa", "dsv41_oproj_sa", "dsv41_oproj_sb"):
        p = getattr(attn, name).data
        assert p._base is None and p.is_contiguous(), name
    assert (
        attn.dsv41_oproj_sb.data.untyped_storage().data_ptr()
        != attn.wo_b.weight_scale.data.untyped_storage().data_ptr()
    )


def test_wo_b_scale_reshaped_only_on_a_host_copy():
    """Nothing but a copy to the host touches wo_b's [N, 1] scale; the reshape runs
    on that copy. On TPU under DEFER_AND_FUSE a device-side reshape + clone stayed a
    deferred as_strided that re-ran as an eager program every step."""
    attn = _fake_layer()
    ptr = attn.wo_b.weight_scale.data.untyped_storage().data_ptr()
    seen = []

    class Record(torch.overrides.TorchFunctionMode):
        def __torch_function__(self, func, types, args=(), kwargs=None):
            if any(
                isinstance(a, torch.Tensor) and a.untyped_storage().data_ptr() == ptr
                for a in args
            ):
                seen.append(getattr(func, "__name__", str(func)))
            return func(*args, **(kwargs or {}))

    with Record():
        oproj.prepare_layer(attn)
    assert not {"reshape", "view", "flatten", "clone", "contiguous"} & set(seen), seen
    assert torch.equal(
        attn.dsv41_oproj_sb.data, attn.wo_b.weight_scale.data.reshape(-1).float()
    )


def test_engagement_logging_survives_dynamo_fullgraph(routed, monkeypatch):
    """A fresh bucket logs from Python; under Dynamo the logger call would break a
    fullgraph capture, so it is skipped there."""
    monkeypatch.setattr(oproj, "_LOGGED", set())
    attn = _fake_layer()
    oproj.prepare_layer(attn)
    x = torch.randn(48, H, HD).to(torch.bfloat16)

    def run(x):
        return oproj.project_wo_b(lambda *a: None, attn, oproj.PreWoA(x), False)

    out = torch.compile(run, backend="eager", fullgraph=True)(x)
    assert out.shape == (48, N)


def test_prepare_model_selection(monkeypatch):
    from sglang_tpu.attention.pallas import util as pallas_util
    from sglang_tpu.envs import envs as tpu_envs

    class MQALayer(torch.nn.Module):
        _project_wo_b = None

    class DeepseekV4ForCausalLM(torch.nn.Module):
        def __init__(self, layers):
            super().__init__()
            self.layers = torch.nn.ModuleList(layers)

    def layer(layer_id, **over):
        src = _fake_layer(layer_id=layer_id)
        m = MQALayer()
        for k, v in vars(src).items():
            if not k.startswith("_"):
                setattr(m, k, v)
        m.wo_a, m.wo_b = src.wo_a, src.wo_b
        for k, v in over.items():
            setattr(m, k, v)
        return m

    monkeypatch.setenv(tpu_envs.SGLANG_TPU_DSV41_FUSED_OPROJ.name, "1")
    monkeypatch.setattr(oproj, "register_op", lambda: None)

    monkeypatch.setattr(pallas_util, "get_tpu_version", lambda: 6)
    model = DeepseekV4ForCausalLM([layer(0)])
    assert oproj.prepare_model(model) == 0  # not v7: nothing touched
    assert model.layers[0].wo_a.weight.numel() == G * R * D

    monkeypatch.setattr(pallas_util, "get_tpu_version", lambda: 7)
    model = DeepseekV4ForCausalLM([layer(0), layer(1, attn_tp_size=2), layer(2)])
    assert oproj.prepare_model(model) == 2  # layer 1 ineligible
    l0, l1, l2 = model.layers
    for prepared in (l0, l2):
        assert (
            getattr(prepared, oproj._ENABLED_ATTR)
            and "Online weight updates" in prepared._derived_weight_cache_error
        )
    assert not hasattr(l1, "dsv41_oproj_wa")


def _row_mask_layer(monkeypatch, routed, valid):
    """A prepared layer whose backend metadata reports `valid` row validity."""
    attn = _fake_layer()
    attn.attn_mqa = torch.nn.Module()
    oproj.prepare_layer(attn)
    assert getattr(attn.attn_mqa, oproj.DEFER_ROW_MASK_ATTR)
    import sglang.srt.model_executor.forward_context as fc

    backend = fc.get_attn_backend()
    backend.get_or_create_metadata = lambda fb: SimpleNamespace(valid=valid)
    return attn


def _fb(idle=False):
    return SimpleNamespace(forward_mode=SimpleNamespace(is_idle=lambda: idle))


def test_row_mask_after_projection_is_bitwise(monkeypatch, routed):
    """Masking the projected rows equals masking the attention output first,
    including padded rows that hold NaN/inf garbage."""
    valid = torch.tensor([True] * 40 + [False] * 8)
    attn = _row_mask_layer(monkeypatch, routed, valid)
    x = torch.randn(48, H, HD).to(torch.bfloat16)
    x[40:] = float("nan")
    x[44, 3, 7] = float("inf")
    out = _project(attn, x, _fb())
    ref = oproj.reference_output_projection(
        x.masked_fill(~valid[:, None, None], 0),
        attn.dsv41_oproj_wa,
        attn.dsv41_oproj_sa,
        attn.wo_b.weight,
        attn.dsv41_oproj_sb,
    )
    assert torch.equal(out, ref)
    assert torch.equal(out[40:], torch.zeros_like(out[40:]))


def test_row_mask_default_path_gets_masked_input(monkeypatch, routed):
    """A layer that defers the row mask without the fused kernel (the TP8 FP8
    wo_a): the default wo_a receives the masked attention output."""
    valid = torch.tensor([True, True, False])
    attn = _row_mask_layer(monkeypatch, routed, valid)
    setattr(attn, oproj._ENABLED_ATTR, False)
    x = torch.randn(3, H, HD).to(torch.bfloat16)
    x[2] = float("nan")
    seen = []
    oproj.project_wo_a(
        lambda attn_, o, **k: seen.append(o) or "A",
        attn,
        x,
        positions=None,
        forward_batch=_fb(),
        inv_rope=None,
        wo_a_quant_freqs=None,
    )
    assert torch.equal(seen[0], x.masked_fill(~valid[:, None, None], 0))
    assert routed == []


def test_row_mask_not_deferred_keeps_backend_mask(routed):
    """prepare_layer(defer_row_mask=False) leaves the mask with the backend."""
    attn = _fake_layer()
    attn.attn_mqa = torch.nn.Module()
    oproj.prepare_layer(attn, defer_row_mask=False)
    assert not getattr(attn.attn_mqa, oproj.DEFER_ROW_MASK_ATTR, False)


def test_row_mask_idle_and_empty_forwards_read_no_metadata(monkeypatch, routed):
    """Idle/empty forwards skip the backend mask, so nothing is deferred."""
    attn = _row_mask_layer(monkeypatch, routed, None)
    import sglang.srt.model_executor.forward_context as fc

    def boom(fb):
        raise AssertionError("metadata read on an idle/empty forward")

    fc.get_attn_backend().get_or_create_metadata = boom
    out = _project(attn, torch.empty(0, H, HD, dtype=torch.bfloat16), _fb())
    assert out.shape == (0, N)
    x = torch.randn(8, H, HD).to(torch.bfloat16)
    out = _project(attn, x, _fb(idle=True))
    assert out.shape == (8, N)


def test_backend_reads_the_shared_attribute_name():
    import inspect

    from sglang_tpu.models.deepseek_v41 import attention_backend

    src = inspect.getsource(attention_backend.DSV41TPUAttnBackend._attention)
    assert "DEFER_ROW_MASK_ATTR" in src


# --------------------------------------------------------------------------- #
# SGLANG_TPU_DSV41_OPROJ_ROW_MASK_IN_KERNEL: the epilogue zeroes padded rows.
# --------------------------------------------------------------------------- #


def _masked_route(monkeypatch, routed):
    """With the env on, project_wo_b calls the masked op; this fake applies the
    validity the way the kernel's epilogue does (where valid, else +0)."""
    from sglang_tpu.envs import envs as tpu_envs

    monkeypatch.setenv(tpu_envs.SGLANG_TPU_DSV41_OPROJ_ROW_MASK_IN_KERNEL.name, "1")
    calls = []

    def fake_masked(x, wa, sa, wb, sb, valid):
        calls.append((x.shape[0], valid.dtype))
        out = oproj.reference_output_projection(x, wa, sa, wb, sb)
        return torch.where(valid[:, None] != 0, out, torch.zeros_like(out))

    monkeypatch.setattr(oproj, "register_masked_op", lambda: fake_masked)
    return calls


def test_row_mask_in_kernel_takes_the_masked_op(monkeypatch, routed):
    """Env on + deferred row mask: one masked-op call with int32 validity, no
    plain-op call, and the result equals the masked_fill path bit for bit
    (padded rows holding NaN / inf garbage come out +0)."""
    valid = torch.tensor([True] * 40 + [False] * 8)
    attn = _row_mask_layer(monkeypatch, routed, valid)
    x = torch.randn(48, H, HD).to(torch.bfloat16)
    x[40:] = float("nan")
    x[44, 3, 7] = float("inf")
    want = _project(attn, x, _fb())  # env off: plain op + masked_fill
    assert routed == [48]
    calls = _masked_route(monkeypatch, routed)
    got = _project(attn, x, _fb())
    assert calls == [(48, torch.int32)] and routed == [48]
    assert torch.equal(got.view(torch.int16), want.view(torch.int16))
    assert torch.equal(got[40:], torch.zeros_like(got[40:]))


def test_row_mask_in_kernel_without_validity_keeps_the_plain_op(monkeypatch, routed):
    """No deferred mask (no attn_mqa to defer from): the env changes nothing."""
    calls = _masked_route(monkeypatch, routed)
    attn = _fake_layer()
    oproj.prepare_layer(attn)
    _project(attn, torch.randn(16, H, HD).to(torch.bfloat16))
    assert calls == [] and routed == [16]


def test_row_mask_in_kernel_guards_single_token(monkeypatch, routed):
    """Guard 3(b): at T == 1, OPROJ_ROW_MASK_IN_KERNEL falls back cleanly to the
    unmasked op + masked_fill (avoiding the 4-byte [1, 1] HBM constraint failure
    on TPU7x) while preserving exact masked output for valid=[False] and [True]."""
    monkeypatch.setenv("SGLANG_TPU_DSV41_OPROJ_T1_ROW_MASK_GUARD", "1")
    calls = _masked_route(monkeypatch, routed)
    for keep in (False, True):
        valid = torch.tensor([keep])
        attn = _row_mask_layer(monkeypatch, routed, valid)
        x = torch.randn(1, H, HD).to(torch.bfloat16)
        if not keep:
            x[:] = float("nan")
        got = _project(attn, x, _fb())
        assert calls == [], "T == 1 must not invoke the in-kernel masked op"
        if keep:
            want = oproj.reference_output_projection(
                x,
                attn.dsv41_oproj_wa,
                attn.dsv41_oproj_sa,
                attn.wo_b.weight,
                attn.dsv41_oproj_sb,
            )
            assert torch.equal(got.view(torch.int16), want.view(torch.int16))
        else:
            assert torch.equal(got, torch.zeros_like(got))
    assert routed == [1, 1]


def test_row_mask_in_kernel_single_token_without_guard_masks_in_kernel(
    monkeypatch, routed
):
    """OPROJ_T1_ROW_MASK_GUARD off (default): a one-row projection takes the
    in-kernel masked op like any other row count."""
    monkeypatch.delenv("SGLANG_TPU_DSV41_OPROJ_T1_ROW_MASK_GUARD", raising=False)
    calls = _masked_route(monkeypatch, routed)
    attn = _row_mask_layer(monkeypatch, routed, torch.tensor([True]))
    _project(attn, torch.randn(1, H, HD).to(torch.bfloat16), _fb())
    assert len(calls) == 1


def test_row_mask_in_kernel_t1_lowers_unmasked_for_tpu(monkeypatch):
    """Guard 3(b): fused_any_tokens(..., valid) at T == 1 bypasses the [1, 1]
    HBM memory-space constraint and lowers cleanly for TPU with an unmasked
    pallas_call + outer row zero-mask, while T > 1 keeps the in-kernel mask."""
    jax = pytest.importorskip("jax")
    from jax.experimental.pallas import tpu as pltpu

    try:
        from jax._src import tpu_info  # noqa: F401
    except ImportError:
        tpu_info = None
    if not hasattr(pltpu, "matmul_push_rhs") or tpu_info is None:
        pytest.skip(f"jax {jax.__version__}: the kernel targets jax 0.11.2")
    import jax.numpy as jnp

    import sglang_tpu.pallas_export as pallas_export
    from sglang_tpu.kernels import dsv41_output_projection as kernel
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    monkeypatch.setattr(kernel, "get_tpu_version", lambda: 7)
    monkeypatch.setattr(pallas_export, "get_torch_tpu_device_kind", lambda: "TPU7x")
    monkeypatch.setenv("SGLANG_TPU_DSV41_OPROJ_T1_ROW_MASK_GUARD", "1")

    constrained_shapes = []
    orig_constraint = pltpu.with_memory_space_constraint

    def track_constraint(arr, space):
        constrained_shapes.append(tuple(arr.shape))
        return orig_constraint(arr, space)

    monkeypatch.setattr(pltpu, "with_memory_space_constraint", track_constraint)

    args_t1 = _oproj_args(jax, 1) + (jax.ShapeDtypeStruct((1,), jnp.int32),)
    with tpu_info_for_cpu_export():
        exported_t1 = jax.export.export(
            jax.jit(oproj.fused_any_tokens), platforms=("tpu",)
        )(*args_t1)
    assert exported_t1.out_avals[0].shape == (1, N)
    assert "fused_output_projection" in exported_t1.mlir_module()
    assert (1, 1) not in constrained_shapes, constrained_shapes

    constrained_shapes.clear()
    args_t6 = _oproj_args(jax, 6) + (jax.ShapeDtypeStruct((6,), jnp.int32),)
    with tpu_info_for_cpu_export():
        exported_t6 = jax.export.export(
            jax.jit(oproj.fused_any_tokens), platforms=("tpu",)
        )(*args_t6)
    assert exported_t6.out_avals[0].shape == (6, N)
    assert (6, 1) in constrained_shapes, constrained_shapes


def test_row_mask_in_kernel_lowers_for_tpu(monkeypatch):
    """The masked kernel lowers at single-tile, full + remainder, and grid token
    counts, with the validity input."""
    jax = pytest.importorskip("jax")
    from jax.experimental.pallas import tpu as pltpu

    try:
        from jax._src import tpu_info  # noqa: F401
    except ImportError:
        tpu_info = None
    if not hasattr(pltpu, "matmul_push_rhs") or tpu_info is None:
        pytest.skip(f"jax {jax.__version__}: the kernel targets jax 0.11.2")
    import jax.numpy as jnp

    import sglang_tpu.pallas_export as pallas_export
    from sglang_tpu.kernels import dsv41_output_projection as kernel
    from sglang_tpu.pallas_export import tpu_info_for_cpu_export

    monkeypatch.setattr(kernel, "get_tpu_version", lambda: 7)
    monkeypatch.setattr(pallas_export, "get_torch_tpu_device_kind", lambda: "TPU7x")
    for tokens in (6, 48, 321, 385, 1024):
        args = _oproj_args(jax, tokens) + (jax.ShapeDtypeStruct((tokens,), jnp.int32),)
        with tpu_info_for_cpu_export():
            exported = jax.export.export(
                jax.jit(oproj.fused_any_tokens), platforms=("tpu",)
            )(*args)
        assert exported.out_avals[0].shape == (tokens, N)
        assert "fused_output_projection" in exported.mlir_module()


def test_row_mask_in_kernel_is_bitwise_on_tpu7x():
    """TPU7x: the masked kernel equals the plain kernel + masked_fill bit for bit,
    with NaN garbage in the padded rows, at one tile and at full + remainder."""
    jax = _jax_tpu7x()
    import jax.numpy as jnp
    import numpy as np

    keys = jax.random.split(jax.random.key(0), 5)
    wa = (jax.random.normal(keys[1], (D, G * R)) * 8).astype(jnp.float8_e4m3fn)
    sa = jax.random.uniform(keys[2], (G * R,), minval=1e-4, maxval=1e-3)
    wb = (jax.random.normal(keys[3], (G * R, N)) * 8).astype(jnp.float8_e4m3fn)
    sb = jax.random.uniform(keys[4], (N,), minval=1e-4, maxval=1e-3)
    for tokens in (48, 385, 1024):
        x = (jax.random.normal(keys[0], (tokens, H, HD)) * 0.5).astype(jnp.bfloat16)
        valid = (jnp.arange(tokens) % 7 != 3).astype(jnp.int32)
        x = jnp.where(valid[:, None, None] != 0, x, jnp.nan).astype(jnp.bfloat16)
        plain = jax.jit(lambda *a: oproj.fused_any_tokens(*a))(x, wa, sa, wb, sb)
        want = jnp.where(valid[:, None] != 0, plain, jnp.zeros_like(plain))
        got = jax.jit(lambda *a: oproj.fused_any_tokens(*a))(x, wa, sa, wb, sb, valid)
        np.testing.assert_array_equal(
            np.asarray(got).view(np.uint16), np.asarray(want).view(np.uint16)
        )


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
