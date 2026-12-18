# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the precision-matched DSpark draft MoE on fused EP
(SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED, draft_fused_ep_matched):

- startup checks and the switch's gating: target layers and the switch off keep
  today's op keys; a draft layer takes the matched (k512_bq) push op, also under
  a K32Z target, and pushes every size;
- the shared expert's per-K-shard down weight is built at load from the
  dequantized block-FP8 checkpoint weight (fp8_linear), and its shard partials
  equal the reference's bitwise;
- the whole op over a 4-rank CPU EP mesh (uneven and idle ranks, padding rows,
  several of a row's experts on one rank) against the default path's reference
  (draft_moe_matched_ref: expert_ffn + combine + shared_expert_tp_equivalent).

What runs for real here: the layer preparation (K512 operands, the matched op
key, the shared operands), the op body's call into make_fused_ep_moe, the FP4_BQ
expert body (kernel.expert_ffn_blockquant), the push combine on a BF16 wire
(layer_k512._combine_arrivals_fs, its decode kernel in Pallas interpret mode)
with the folded shared add, and fp8_swiglu_mlp_k_shards. The push kernel's
dispatch and tile pipeline need a TPU: the stand-in kernel below routes with
the reference router, sends each routed BF16 row to its expert and lays the
expert outputs out as the arrival buffer the combine reads.

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
"""

import functools
import os
import sys
import types
from types import SimpleNamespace

if "jax" not in sys.modules:
    os.environ["JAX_PLATFORMS"] = "cpu"
    if "device_count" not in os.environ.get("XLA_FLAGS", ""):
        os.environ["XLA_FLAGS"] = (
            os.environ.get("XLA_FLAGS", "")
            + " --xla_force_host_platform_device_count=8"
        ).strip()

import numpy as np
import pytest

try:
    from sglang.test.ci.ci_register import register_tpu_ci
except ImportError:  # minimal env without SGLang's runtime dependencies

    def register_tpu_ci(*_args, **_kwargs):
        return None


register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

jax = pytest.importorskip("jax")
pytest.importorskip("ml_dtypes")
torch = pytest.importorskip("torch")


def _stub_torch_tpu():
    try:
        import torch_tpu._internal.pallas  # noqa: F401

        return
    except ImportError:
        pass
    for name in ("torch_tpu", "torch_tpu._internal", "torch_tpu._internal.pallas"):
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["torch_tpu._internal.pallas"].jax_op = None


_stub_torch_tpu()

import jax.numpy as jnp  # noqa: E402
import test_dsv41_fused_ep_op as base  # noqa: E402
from test_dsv41_fused_ep_op import cpu_op  # noqa: E402,F401 (fixture)

from sglang_tpu import fp8_linear  # noqa: E402
from sglang_tpu.fp8_swiglu_mlp import fp8_swiglu_mlp_k_shards  # noqa: E402
from sglang_tpu.models.deepseek_v41 import draft_default_paths as ddp  # noqa: E402
from sglang_tpu.models.deepseek_v41 import draft_fused_ep_matched as mm  # noqa: E402
from sglang_tpu.models.deepseek_v41 import draft_moe_matched_ref as mref  # noqa: E402
from sglang_tpu.models.deepseek_v41 import fused_ep as fe  # noqa: E402
from sglang_tpu.models.deepseek_v41 import fused_ep_op as op_mod  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2 import host  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2 import kernel as fkernel  # noqa: E402
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import (  # noqa: E402
    kernel as push_kernel,
)
from sglang_tpu.moe.pallas.fused_moe_v2.push_fused_moe import layer_k512  # noqa: E402

# Draft-like geometry, reduced: 8 routed experts over 4 ranks (2 local), top-3;
# hidden 1024 (two 512 blocks), logical intermediate 768 padded to 1024; a
# shared expert of 512 split 4 ways (128-wide K shards, block-FP8 128 x 128).
EP, E, TOPK, H, I, IP = 4, 8, 3, 1024, 768, 1024
SH_I, TP, BLOCK = 512, 4, 128
# gmm_v2's tiling at this geometry (GEMM2's K 1024 is one tile), as resolved.
TILES = (1024, 1024)
LIMIT = 10.0
MATCHED_ENV = {
    "SGLANG_TPU_DSV41_FUSED_EP": "1",
    "SGLANG_TPU_DSV41_DRAFT_FUSED_EP": "1",
    "SGLANG_TPU_DSV41_FUSED_EP_LIVE_ROWS": "1",
    "SGLANG_TPU_DSV41_FUSED_EP_DISPATCH": "push",
    "SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED": "1",
    "SGLANG_SHARED_EXPERT_TP1": "1",
}


def _set_env(monkeypatch, env):
    for name, value in env.items():
        monkeypatch.setenv(name, value)


@pytest.fixture(autouse=True)
def _export_targets_tpu7x(monkeypatch):
    """The k tiles resolve under pallas_export.tpu_info_for_cpu_export, whose
    device kind comes from torch_tpu: a v7x here."""
    from sglang_tpu import pallas_export

    monkeypatch.setattr(pallas_export, "get_pallas_tpu_device_kind", lambda: "TPU7x")


# --------------------------------------------------------------------------- #
# Startup checks and gating.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    "change,needle",
    [
        (
            {"SGLANG_TPU_DSV41_DRAFT_FUSED_EP": "0"},
            "needs SGLANG_TPU_DSV41_DRAFT_FUSED_EP=1",
        ),
        ({"SGLANG_TPU_DSV41_FUSED_EP_DISPATCH": "all_gather"}, "DISPATCH=push"),
        ({"SGLANG_TPU_DSV41_FUSED_EP_DISPATCH": "auto"}, "DISPATCH=push"),
        ({"SGLANG_TPU_DSV41_DRAFT_EXPERT_FORMAT": "k32z"}, "K512"),
        ({"SGLANG_TPU_FP8_MOE_FP32_SCALES": "1"}, "FP32_SCALES"),
        ({"SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_TILE_K": "5120"}, "k1,k2"),
        ({"SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_TILE_K": "5120,300"}, "multiples"),
    ],
)
def test_startup_refuses_unsupported_combinations(monkeypatch, change, needle):
    _set_env(monkeypatch, {**MATCHED_ENV, **change})
    with pytest.raises(ValueError, match=needle):
        mm.check_env()


def test_startup_accepts_the_matched_recipe(monkeypatch):
    _set_env(monkeypatch, MATCHED_ENV)
    mm.check_env()
    op_mod.check_dsv41_fused_ep_env()
    ddp.check_env()


def test_tile_k_resolves_without_the_override(monkeypatch):
    """gmm_v2's own tiling for the V4.1 draft's GEMMs (hidden 5120, padded
    intermediate 2560), resolved with no TPU context set up yet, as at load."""
    _set_env(monkeypatch, MATCHED_ENV)
    monkeypatch.delenv("SGLANG_TPU_FP4_GMM2_CALC_TILING", raising=False)
    for n_local in (16, 32):
        assert mm.tile_k(5120, 2560, n_local) == (5120, 512)
    assert mm.tile_k(H, IP, 2) == TILES


def test_tile_k_under_the_recipe_gmm2_tiling(monkeypatch):
    """The matched recipes set SGLANG_TPU_FP4_GMM2_CALC_TILING=1: gmm_v2's GEMM2
    then takes calculate_tiling, one 2560 k tile, and so does the matched op."""
    _set_env(monkeypatch, MATCHED_ENV)
    monkeypatch.setenv("SGLANG_TPU_FP4_GMM2_CALC_TILING", "1")
    for n_local in (16, 32):
        assert mm.tile_k(5120, 2560, n_local) == (5120, 2560)


def test_tile_k_override_must_be_the_resolved_tiling(monkeypatch):
    _set_env(monkeypatch, MATCHED_ENV)
    monkeypatch.delenv("SGLANG_TPU_FP4_GMM2_CALC_TILING", raising=False)
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_TILE_K", "5120,512")
    assert mm.tile_k_override() == (5120, 512)
    assert mm.tile_k(5120, 2560, 16) == (5120, 512)
    # Valid tiles of the shapes, but not the default path's grouping.
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED_TILE_K", "1024,512")
    with pytest.raises(ValueError, match="not the default path's tiling"):
        mm.tile_k(5120, 2560, 16)


def test_matched_refuses_draft_shared_expert_tp(monkeypatch):
    _set_env(monkeypatch, MATCHED_ENV)
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_SHARED_EXPERT_TP", "1")
    with pytest.raises(ValueError, match="DRAFT_FUSED_EP_MATCHED"):
        ddp.check_env()


def test_switch_off_keeps_every_op_key_and_name(monkeypatch):
    """The keys and names of the ops the switch does not touch, as before it."""
    push = op_mod._op_key(
        8, 6, True, 1.5, 2304, dispatch=fe.DISPATCH_PUSH, shared_limit=10.0
    )
    assert push == (
        8,
        6,
        True,
        1.5,
        2304,
        "ep",
        "k512",
        0,
        "push",
        0,
        False,
        False,
        10.0,
    )
    assert op_mod.key_has_shared(push) and not op_mod.key_matched(push)
    assert op_mod._op_name(*push) == (
        "sglang_tpu_pallas::dsv41_fused_ep_ep8_k6_r1_s1_5_i2304_c128_q512_push_ep_sh10"
    )
    assert op_mod._op_key(8, 6, True, 1.5, 2304) == (8, 6, True, 1.5, 2304, "ep")
    k32z = op_mod._op_key(
        8, 6, True, 1.5, 2304, expert_format=fe.EXPERT_FORMAT_K32Z, gate_up_bits=4
    )
    assert k32z == (8, 6, True, 1.5, 2304, "ep", "k32z", 4)
    assert op_mod._route_reason(push) == "push+shared_inop"


def test_matched_key_and_name():
    key = op_mod._op_key(
        8,
        3,
        True,
        1.5,
        2304,
        expert_format=fe.EXPERT_FORMAT_K512_BQ,
        dispatch=fe.DISPATCH_PUSH,
        shared_limit=10.0,
        matched=(5120, 512, 8),
    )
    assert len(key) == 14 and key[6] == "k512_bq" and key[13] == (5120, 512, 8)
    assert op_mod.key_matched(key) and op_mod.key_has_shared(key)
    assert op_mod._op_name(*key).endswith("_push_ep_sh10_mt5120x512_tp8")
    assert op_mod._route_reason(key) == (
        "matched act=block512 wire=bf16 weights=k512 shared=tp8eq tile_k=5120,512"
    )
    for bad in (
        dict(expert_format=fe.EXPERT_FORMAT_K512_BQ, dispatch=fe.DISPATCH_PUSH),
        dict(dispatch=fe.DISPATCH_PUSH, shared_limit=10.0, matched=(5120, 512, 8)),
        dict(
            expert_format=fe.EXPERT_FORMAT_K512_BQ, shared_limit=10.0, matched=(1, 2, 3)
        ),
    ):
        with pytest.raises(ValueError, match="matched op"):
            op_mod._op_key(8, 3, True, 1.5, 2304, **bad)


def test_kernel_refuses_fp4_bq_off_push():
    """FP4_BQ is a push format: fused_ep_moe_v2's all-gather refuses it, and
    make_fused_ep_moe needs push + the k tiles."""
    from sglang_tpu.moe.pallas.fused_moe_v2 import fused_ep_moe_v2

    with pytest.raises(ValueError, match="need dispatch"):
        fused_ep_moe_v2(
            None, None, None, None, None, None,
            topk=3, renormalize=True, mesh=None, capacity=128,
            weight_format=host.WeightFormat.FP4_BQ,
        )  # fmt: skip
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:1]), ("ep",))
    with pytest.raises(ValueError, match="k512_bq"):
        fe.make_fused_ep_moe(mesh, expert_format=fe.EXPERT_FORMAT_K512_BQ)
    with pytest.raises(ValueError, match="bq_tile_k"):
        fe.make_fused_ep_moe(mesh, bq_tile_k=(512, 512))
    assert host.weight_format_of_dtype(jnp.float4_e2m1fn) == host.WeightFormat.FP4
    form = host.weight_form(host.WeightFormat.FP4_BQ)
    assert (form.act_dtype, form.wire_dtype, form.act_max) == (
        host.BF16,
        host.BF16,
        None,
    )


def test_push_kernel_build_checks_fp4_bq_settings():
    kw = dict(
        g_local=2, capacity=128, hidden=H, inter=IP, ep=EP, push_tokens=16,
        sc_prepush=1, act_fn="silu_and_mul_with_clamp", rhs_qb=512,
    )  # fmt: skip
    with pytest.raises(ValueError, match="bq_tile_k"):
        push_kernel._build_push_moe_kernel(weight_format=host.WeightFormat.FP4_BQ, **kw)
    with pytest.raises(ValueError, match="bq_tile_k"):
        push_kernel._build_push_moe_kernel(
            weight_format=host.WeightFormat.FP4, bq_tile_k=TILES, **kw
        )
    with pytest.raises(ValueError, match="clamped SwiGLU"):
        push_kernel._build_push_moe_kernel(
            weight_format=host.WeightFormat.FP4_BQ,
            bq_tile_k=TILES,
            **{**kw, "act_fn": "silu"},
        )


def test_vmem_accounts_bf16_rows_and_wire():
    """FP4_BQ stages BF16 rows and a BF16 wire tile (twice FP4's bytes there),
    the same weight slabs and scale tables, and no activation scale window."""

    def arrays(fmt):
        return {
            name: (shape, jnp.dtype(dtype))
            for name, shape, dtype in host.vmem_scratch_arrays(
                16, 128, 5120, 2560, nbuf=2, weight_format=fmt
            )
        }

    fp4, bq = arrays(host.WeightFormat.FP4), arrays(host.WeightFormat.FP4_BQ)
    assert bq["lhs_vm"] == (fp4["lhs_vm"][0], jnp.dtype(host.BF16))
    assert bq["out_vm"] == (fp4["out_vm"][0], jnp.dtype(host.BF16))
    assert "ls_vm" in fp4 and "ls_vm" not in bq
    for name in ("w1_vm", "w2_vm", "w1s_vm", "w2s_vm"):
        assert bq[name] == fp4[name]


# --------------------------------------------------------------------------- #
# Shared expert: per-K-shard down weight from the block-FP8 checkpoint.
# --------------------------------------------------------------------------- #
def _block_fp8(rng, n, k):
    """A block-FP8 checkpoint weight [n, k] fp8 and its [n/128, k/128] scales,
    one hot K block so the shard scales differ from the whole-K one."""
    w = torch.from_numpy(rng.normal(0, 1, (n, k)).astype(np.float32))
    w[:, :BLOCK] *= 40
    codes = (w / w.abs().max() * 448).to(torch.float8_e4m3fn)
    scale = torch.from_numpy(
        rng.uniform(0.0005, 0.002, (n // BLOCK, k // BLOCK)).astype(np.float32)
    )
    return codes, scale


def _dequant(codes, scale):
    s = scale.repeat_interleave(BLOCK, 0).repeat_interleave(BLOCK, 1)
    return codes.to(torch.float32) * s


def _linear(codes, scale, k_shards=0):
    layer = torch.nn.Module()
    layer.weight = torch.nn.Parameter(codes.clone(), requires_grad=False)
    layer.weight_scale_inv = torch.nn.Parameter(scale.clone(), requires_grad=False)
    if k_shards:
        setattr(layer, fp8_linear.K_SHARDS_ATTR, k_shards)
    fp8_linear._requantize_tpu_block_fp8_to_channelwise(layer, [BLOCK, BLOCK])
    return layer


def _jx(t):
    if t.dtype == torch.float8_e4m3fn:
        return jnp.asarray(t.view(torch.uint8).numpy()).view(jnp.float8_e4m3fn)
    if t.dtype == torch.bfloat16:
        return jnp.asarray(t.float().numpy()).astype(jnp.bfloat16)
    return jnp.asarray(t.numpy())


def test_k_shard_down_weight_from_block_fp8():
    rng = np.random.default_rng(5)
    codes, scale = _block_fp8(rng, H, SH_I)
    plain, sharded = _linear(codes, scale), _linear(codes, scale, TP)
    # The replicated weight is unchanged by the extra copy.
    assert torch.equal(plain.weight.view(torch.uint8), sharded.weight.view(torch.uint8))
    assert torch.equal(plain.weight_scale, sharded.weight_scale)
    assert sharded.weight_k_shards.shape == (SH_I, H)
    assert sharded.weight_k_shard_scale.shape == (TP, H)
    # Each shard as a TP-sharded rank quantizes its own K shard: the
    # sub-block TP shard path (_requantize_tpu_block_fp8_to_channelwise with
    # the rank's input offset), on the same checkpoint weight.
    shard = SH_I // TP
    for r in range(TP):
        rank = torch.nn.Module()
        rank.weight = torch.nn.Parameter(
            codes[:, r * shard : (r + 1) * shard].clone(), requires_grad=False
        )
        k0, k1 = (r * shard) // BLOCK, -(-((r + 1) * shard) // BLOCK)
        rank.weight_scale_inv = torch.nn.Parameter(
            scale[:, k0:k1].clone(), requires_grad=False
        )
        rank.input_size = SH_I
        rank.tpu_fp8_input_offset = r * shard
        fp8_linear._requantize_tpu_block_fp8_to_channelwise(rank, [BLOCK, BLOCK])
        got_q = sharded.weight_k_shards[r * shard : (r + 1) * shard]
        assert torch.equal(got_q.view(torch.uint8), rank.weight.view(torch.uint8))
        assert torch.equal(
            sharded.weight_k_shard_scale[r], rank.weight_scale.reshape(-1)
        )
    # Per-shard scales are not the whole-K scale (the hot first block).
    assert not torch.equal(
        sharded.weight_k_shard_scale[1], plain.weight_scale.reshape(-1)
    )


def _shared_mlp(rng, k_shards=TP):
    gu_codes, gu_scale = _block_fp8(rng, 2 * SH_I, H)
    d_codes, d_scale = _block_fp8(rng, H, SH_I)
    mlp = torch.nn.Module()
    mlp.gate_up_proj = _linear(gu_codes, gu_scale)
    mlp.down_proj = _linear(d_codes, d_scale, k_shards)
    mlp.swiglu_limit = LIMIT
    deq = (_dequant(gu_codes, gu_scale), _dequant(d_codes, d_scale))
    return mlp, deq


def test_shared_shard_partials_match_the_reference():
    """Given the same BF16 intermediate, each down shard's BF16 partial is the
    reference fp8_linear's bit for bit, and the f32 sum of the partials (shard
    order) is the reference's reduce."""
    rng = np.random.default_rng(6)
    mlp, _ = _shared_mlp(rng)
    h = jnp.asarray(rng.normal(0, 2, (24, SH_I)), jnp.bfloat16)
    h = h.at[3].set(0)
    shard = SH_I // TP
    w2, s2 = _jx(mlp.down_proj.weight_k_shards), _jx(mlp.down_proj.weight_k_shard_scale)
    partials = []
    for r in range(TP):
        # The shard's codes and scales are fp8_linear's (checked above).
        q, s = w2[r * shard : (r + 1) * shard], s2[r]
        want = mref.fp8_linear(h[:, r * shard : (r + 1) * shard], q, s).astype(
            jnp.bfloat16
        )
        from sglang_tpu.fp8_swiglu_mlp import xla_quantized_matmul

        got = xla_quantized_matmul(
            h[:, r * shard : (r + 1) * shard],
            w2[r * shard : (r + 1) * shard],
            s2[r],
            scale_floor=1e-12,
        )
        np.testing.assert_array_equal(
            np.asarray(got, np.float32), np.asarray(want, np.float32)
        )
        partials.append(want)
    total = mref.fallback_reduce(jnp.stack(partials))
    seq = partials[0].astype(jnp.float32)
    for p in partials[1:]:
        seq = seq + p.astype(jnp.float32)
    np.testing.assert_array_equal(
        np.asarray(seq.astype(jnp.bfloat16), np.float32), np.asarray(total, np.float32)
    )


def test_shared_expert_against_the_reference():
    """fp8_swiglu_mlp_k_shards equals the reference's TP ranks (gate/up column
    shards, the TPU module's activation, per-shard down) summed in f32, bitwise,
    on the loaded codes. From the dequantized checkpoint weights the reference
    requantizes itself, and on CPU XLA divides w / scale by a reciprocal multiply
    (torch's load-time quantizer does not), so a few FP8 codes differ by a step:
    close, not bitwise. A whole-K down scale is clearly worse (one hot K block)."""
    rng = np.random.default_rng(7)
    mlp, (wgu, wd) = _shared_mlp(rng)
    x = jnp.asarray(rng.normal(0, 1, (16, H)), jnp.bfloat16)
    ops = [_jx(t) for t in mm.shared_operands(SimpleNamespace(shared_experts=mlp))]
    got = fp8_swiglu_mlp_k_shards(x, *ops, limit=LIMIT, scale_floor=1e-12)
    partials = mref.shared_partials_from_codes(x, *ops, tp=TP, limit=LIMIT)
    np.testing.assert_array_equal(
        np.asarray(got, np.float32),
        np.asarray(mref.fallback_reduce(jnp.stack(partials)), np.float32),
    )
    want = mref.shared_expert_tp_equivalent(
        x, jnp.asarray(wgu.numpy()), jnp.asarray(wd.numpy()), tp=TP
    )
    whole_k = mref.shared_expert_tp_equivalent(
        x, jnp.asarray(wgu.numpy()), jnp.asarray(wd.numpy()), tp=1
    )
    got, want, whole_k = (np.asarray(a, np.float32) for a in (got, want, whole_k))
    err = np.abs(got - want) / np.abs(want).max(axis=1, keepdims=True)
    print(
        f"shared vs dequantized reference: max {err.max():.4f}, mean {err.mean():.5f}"
    )
    assert err.mean() < 1e-3
    assert np.abs(whole_k - want).mean() > 4 * np.abs(got - want).mean()


def test_shared_activation_rounds_after_the_silu():
    """The matched shared expert's activation is the TPU shared MLP's: gate
    1.3125, up 1.5 gives 1.546875 (the target's in-op helper gives 1.5625 and is
    unchanged)."""
    from sglang_tpu import fp8_swiglu_mlp as f

    g = jnp.asarray([[1.3125]], jnp.bfloat16)
    u = jnp.asarray([[1.5]], jnp.bfloat16)
    assert float(f.silu_and_mul_with_clamp_torch_tpu(g, u, LIMIT)[0, 0]) == 1.546875
    assert float(f.silu_and_mul_with_clamp(g, u, LIMIT)[0, 0]) == 1.5625
    assert float(mref.shared_swiglu(g, u)[0, 0]) == 1.546875


def _bf16(a):
    """Round f32 numpy values to BF16 and back (ml_dtypes, round to nearest even)."""
    import ml_dtypes

    return np.asarray(a, np.float32).astype(ml_dtypes.bfloat16).astype(np.float32)


def _router_oracle(logits, bias, topk):
    """The default path's router (topk.biased_topk_impl on BF16 logits as the
    torch_tpu lowering runs it), written step by step in numpy, each BF16 op
    computed in f32 and rounded: exp, log1p (x > 20 passes through), sqrt; then
    the f32 bias added, top-k selected (lowest index first among exact ties),
    the unbiased scores gathered and renormalized by sum + 1e-20 in f32."""
    x = _bf16(logits)
    with np.errstate(over="ignore"):
        e = _bf16(np.exp(x))
        sp = np.where(x > 20.0, x, _bf16(np.log1p(e)))
    scores = _bf16(np.sqrt(sp))
    choice = scores + np.asarray(bias, np.float32)[None, :]
    ids = np.argsort(-choice, axis=-1, kind="stable")[:, :topk]
    w = np.take_along_axis(scores, ids, axis=-1)
    w = w / (w.sum(axis=-1, keepdims=True, dtype=np.float32) + np.float32(1e-20))
    return scores, w.astype(np.float32), ids


def _select(scores, bias, topk):
    """The production selector (router_ops.pallas_select, interpret mode) on
    bias-added scores, reading the unbiased weights."""
    from sglang_tpu.moe.pallas.fused_moe_v2.router_ops import pallas_select

    w, ids = pallas_select(
        scores + bias[None, :],
        topk=topk,
        block_rows=scores.shape[0],
        weight_scores=scores,
        interpret=True,
    )
    return np.asarray(w), np.asarray(ids)


def test_router_matches_the_bf16_oracle():
    """layer_k512.bq_router_scores and the reference's fallback_route equal the
    independent numpy oracle bitwise (scores, ids, renormalized weights), over
    random logits with a > 20 passthrough and padding (-inf) rows; selection runs
    through the production pallas_select."""
    rng = np.random.default_rng(4)
    logits = _bf16(rng.normal(0, 3, (64, E)))
    logits[0, 0] = 25.0
    logits[1] = -np.inf
    bias = rng.normal(0, 0.05, E).astype(np.float32)
    o_scores, o_w, o_ids = _router_oracle(logits, bias, TOPK)
    scores = layer_k512.bq_router_scores(jnp.asarray(logits), "sqrtsoftplus")
    np.testing.assert_array_equal(np.asarray(scores), o_scores)
    w, ids = _select(scores, jnp.asarray(bias), TOPK)
    live = np.isfinite(logits).any(axis=-1)
    np.testing.assert_array_equal(np.sort(ids[live], -1), np.sort(o_ids[live], -1))
    np.testing.assert_array_equal(ids[live], o_ids[live])
    w = w / (w.sum(axis=-1, keepdims=True) + np.float32(1e-20))
    np.testing.assert_array_equal(w[live], o_w[live])
    r_w, r_ids = mref.fallback_route(jnp.asarray(logits), jnp.asarray(bias), topk=TOPK)
    np.testing.assert_array_equal(np.asarray(r_ids)[live], o_ids[live])
    # XLA on CPU divides by a broadcast denominator as a reciprocal multiply (one
    # f32 ULP off IEEE here); the BF16 weights the combine reads agree.
    np.testing.assert_allclose(np.asarray(r_w)[live], o_w[live], rtol=2.0**-22, atol=0)
    np.testing.assert_array_equal(_bf16(np.asarray(r_w)[live]), _bf16(o_w[live]))


@pytest.mark.parametrize(
    "a,bias_a,b,f32_pick",
    [
        # exp rounded to BF16 decides it: f32 exp until after log1p picks B.
        (0.7421875, 0.001, 0.75, [0, 1, 3]),
        # The first review's tie (decided by BF16 softplus and sqrt).
        (0.0, 0.0005, 0.00390625, None),
    ],
)
def test_router_near_tie_for_the_last_slot(a, bias_a, b, f32_pick):
    """Two higher experts, then A (logit a, bias bias_a) vs B (logit b, bias 0)
    for the last slot: the default path (oracle) and bq_router_scores +
    pallas_select pick A; where given, exp kept in f32 picks f32_pick."""
    logits = np.tile(np.asarray([[4.0, 3.0, a, b]], np.float32), (8, 1))
    bias = np.asarray([0.0, 0.0, bias_a, 0.0], np.float32)
    _, _, o_ids = _router_oracle(logits, bias, 3)
    assert sorted(o_ids[0].tolist()) == [0, 1, 2]
    scores = layer_k512.bq_router_scores(jnp.asarray(logits), "sqrtsoftplus")
    _, ids = _select(scores, jnp.asarray(bias), 3)
    assert sorted(ids[0].tolist()) == [0, 1, 2]
    if f32_pick is not None:
        f32 = _bf16(np.sqrt(_bf16(np.log1p(np.exp(logits)))))
        _, f32_ids = _select(jnp.asarray(f32), jnp.asarray(bias), 3)
        assert sorted(f32_ids[0].tolist()) == f32_pick


def test_routed_scale_is_a_bf16_multiply_of_the_combined_output(
    _interpret_decode_combine,
):
    """The op's combine with the routed scale folded (shared_output_scale 1.5,
    router scale 1.0): weight 0.3 on a unit expert output gives 0.451171875, as
    the default path's BF16 multiply of the combined output; scaling the weight
    first would give 0.44921875."""
    t, k = 16, TOPK
    arrivals = jnp.ones((t * k, H // 128, 128), jnp.bfloat16)
    pos = jnp.arange(t * k, dtype=jnp.int32).reshape(t, k)
    weights = (
        jnp.zeros((t, k), jnp.float32)
        .at[:, 0]
        .set(jnp.asarray(0.3, jnp.bfloat16).astype(jnp.float32))
    )
    zeros = jnp.zeros((t, H), jnp.bfloat16)
    routes = jnp.ones((t,), bool)
    out = layer_k512._combine_arrivals_fs(
        arrivals, jnp.ones((8, 128), jnp.float32), pos, jnp.zeros_like(pos), weights,
        jnp.bfloat16, fold=(routes, zeros, 1.5), strict_bf16=True,)  # fmt: skip
    assert np.all(np.asarray(out, np.float32) == 0.451171875)


# --------------------------------------------------------------------------- #
# The whole op over a 4-rank CPU EP mesh.
# --------------------------------------------------------------------------- #
def _ulp(a):
    """One BF16 ULP at |a| (normal range)."""
    a = np.maximum(np.abs(np.asarray(a, np.float32)), np.float32(2.0**-126))
    return np.exp2(np.floor(np.log2(a)) - 7).astype(np.float32)


def _max_ulp(got, want, scale_of):
    got, want = np.asarray(got, np.float32), np.asarray(want, np.float32)
    return float(
        np.max(
            np.abs(got - want)
            / _ulp(np.abs(np.asarray(scale_of, np.float32)) + np.abs(want))
        )
    )


@functools.partial(jax.jit, static_argnames=("tiles", "limit", "logical"))
def _body(x, w1, w2, s1, s2, *, tiles, limit, logical):
    """kernel.expert_ffn_blockquant over the kernel's block-reader contract."""

    def w1_block(b, n0, n1):
        return w1[b * 512 : (b + 1) * 512, n0:n1]

    def w2_block(b, n0, n1, *, block_rows=None):
        return w2[b * 512 : b * 512 + (block_rows or 512), n0:n1]

    out, _ = fkernel.expert_ffn_blockquant(
        x, w1_block, w2_block, s1, s2, qb=512, tile_k1=tiles[0], tile_k2=tiles[1],
        act_limit=limit, logical_intermediate_size=logical,
    )  # fmt: skip
    return out


_ref_expert_ffn = jax.jit(
    mref.expert_ffn, static_argnames=("inter_padded", "tile_k1", "tile_k2")
)


def _one_device(a):
    return jax.device_put(a, jax.devices()[0])


class MatchedStandIn:
    """fused_ep_moe_v2's push contract for FP4_BQ on global arrays, with the
    kernel's arithmetic pieces:
    - route as layer_k512.select_local does for FP4_BQ (bq_router_scores, the
      f32 bias added for selection, unbiased scores renormalized by
      sum + 1e-20, rounded to BF16; the router scale must arrive as 1.0);
    - kernel.expert_ffn_blockquant per expert on the BF16 rows routed to it;
    - each rank's results laid out as the BF16 arrival buffer (scale mirror of
      ones, as kernel.wire_row_and_scale ships a BF16 wire) and combined with
      layer_k512._combine_arrivals_fs, folding shared + routed * scale with the
      shared_output_scale the op passes (the routed scale, 1.5).
    Records the routing, the expert outputs, the shared output and the scaled
    routed output alone (the fold with a zero addend) for stage checks."""

    def __init__(self):
        self.calls = []

    def __call__(self, x, w1, w2, w1_scale, w2_scale, gating, **kw):
        self.calls.append(kw)
        # One device: the stand-in is the computation, not its sharding.
        x, w1, w2, w1_scale, w2_scale, gating = (
            _one_device(a) for a in (x, w1, w2, w1_scale, w2_scale, gating)
        )
        kw = dict(kw, score_bias=_one_device(kw["score_bias"]))
        kw["shared_expert"] = tuple(_one_device(a) for a in kw["shared_expert"])
        assert kw["weight_format"] == host.WeightFormat.FP4_BQ
        assert kw["dispatch"] == "push"
        assert kw["routed_scaling_factor"] == 1.0
        scale = kw["shared_output_scale"]
        tk1, tk2 = kw["bq_tile_k"]
        shards = kw["shared_k_shards"]
        shared = kw["shared_expert"]
        assert shared[3].shape == (shards, x.shape[1])
        t, hidden = x.shape
        ep = len(kw["mesh_ep_ranks"])
        e_total, _, n1 = w1.shape
        ip = n1 // 2
        logical = kw["logical_intermediate_size"]
        scores = layer_k512.bq_router_scores(gating, kw["scoring_fn"])
        weights, ids = _select(scores, kw["score_bias"], kw["topk"])
        weights, ids = jnp.asarray(weights), jnp.asarray(ids)
        weights = weights / (weights.sum(axis=-1, keepdims=True) + jnp.float32(1e-20))
        weights = weights.astype(jnp.bfloat16).astype(jnp.float32)
        valid = jnp.isfinite(gating).any(axis=-1, keepdims=True)
        weights = jnp.where(valid, weights, 0.0)
        self.routing = (np.asarray(ids), np.asarray(weights), np.asarray(valid))
        nb1, nb2 = hidden // 512, ip // 512
        rows1, rows2 = (
            fe.fp4_scale_rows(hidden, padded=True),
            fe.fp4_scale_rows(ip, padded=True),
        )
        out_rows = np.zeros((t, kw["topk"], hidden), np.float32)
        for e in range(e_total):
            sel = np.argwhere((np.asarray(ids) == e) & np.asarray(valid))
            if not len(sel):
                continue  # an expert with no rows is never visited
            got = _body(
                x[sel[:, 0]].astype(jnp.bfloat16),
                w1[e].astype(jnp.float8_e4m3fn),
                w2[e].astype(jnp.float8_e4m3fn),
                w1_scale[e * rows1 : e * rows1 + nb1],
                w2_scale[e * rows2 : e * rows2 + nb2],
                tiles=(tk1, tk2),
                limit=kw["shared_limit"],
                logical=logical,
            )
            out_rows[sel[:, 0], sel[:, 1]] = np.asarray(got, np.float32)
        self.expert_out = out_rows
        t_local = t // ep
        outs, routed_only, shared_all = [], [], []
        owner = np.asarray(ids) // (e_total // ep)
        owner_scaled = [[] for _ in range(ep)]
        for r in range(ep):
            lo, hi = r * t_local, (r + 1) * t_local
            arrivals = jnp.asarray(
                out_rows[lo:hi].reshape(t_local * kw["topk"], hidden // 128, 128),
                jnp.bfloat16,
            )
            pos = jnp.arange(t_local * kw["topk"], dtype=jnp.int32).reshape(t_local, -1)
            mirror = jnp.ones((8, 128), jnp.float32)
            routes = jnp.asarray(np.asarray(valid)[lo:hi, 0])
            shared_out = fp8_swiglu_mlp_k_shards(
                x[lo:hi], *shared, limit=kw["shared_limit"], scale_floor=1e-12
            )
            args = (arrivals, mirror, pos, jnp.zeros_like(pos), weights[lo:hi])
            outs.append(
                layer_k512._combine_arrivals_fs(
                    *args,
                    jnp.bfloat16,
                    fold=(routes, shared_out, scale),
                    strict_bf16=True,
                )
            )
            routed_only.append(
                layer_k512._combine_arrivals_fs(
                    *args,
                    jnp.bfloat16,
                    fold=(routes, jnp.zeros_like(shared_out), scale),
                    strict_bf16=True,
                )
            )
            shared_all.append(shared_out)
            # Each owner's scaled routed partial: the same combine, the weights
            # of the row's experts on other owners masked to zero.
            for o in range(ep):
                w_o = jnp.where(jnp.asarray(owner[lo:hi] == o), weights[lo:hi], 0.0)
                owner_scaled[o].append(
                    layer_k512._combine_arrivals_fs(
                        *args[:4],
                        w_o,
                        jnp.bfloat16,
                        fold=(routes, jnp.zeros_like(shared_out), scale),
                        strict_bf16=True,
                    )
                )
        self.owner_scaled = np.stack(
            [np.asarray(jnp.concatenate(p), np.float32) for p in owner_scaled]
        )
        self.routed_scaled = np.asarray(jnp.concatenate(routed_only), np.float32)
        self.shared = np.asarray(jnp.concatenate(shared_all), np.float32)
        return jnp.concatenate(outs)


def _draft_moe(gmm, gate, mlp, first, count):
    config = base._config(
        n_routed_experts=E, num_experts_per_tok=TOPK, hidden_size=H,
        moe_intermediate_size=I,
    )  # fmt: skip
    moe = base.FakeMoE(
        config, gate, base.FakeExperts(gmm, first, count), mlp, layer_id=1
    )
    moe.is_nextn = True
    return moe


@pytest.fixture
def _interpret_decode_combine(monkeypatch):
    def build(**kw):
        return push_kernel._build_combine_decode_kernel(interpret=True, **kw)

    monkeypatch.setattr(layer_k512, "build_combine_decode_kernel", build)


def test_matched_op_against_the_default_path_reference(
    cpu_op,
    monkeypatch,
    caplog,
    _interpret_decode_combine,  # noqa: F811
):
    """EP4: rank 0 has 13 real rows of 16 (3 padding), rank 1 all 16, rank 2 none
    (idle), rank 3 5; the gate leans on ranks 0-1's experts, so the routed rows
    land unevenly and many rows send two or three of their experts to one rank.
    The k tiles are resolved (no override), as at load.

    Against the default path's reference (draft_moe_matched_ref), stage by stage
    and bitwise: routing (fallback_route on the BF16 gate logits: ids and BF16
    weights), each (row, expert) output (expert_ffn), each row's scaled routed
    output (routed_partial: combine, BF16, times 1.5 in BF16) and the shared
    expert (shared_partials_from_codes on the loaded codes, summed in f32).

    Each owner's scaled routed partial is checked too: the op's combine run with
    the weights of the row's experts on other owners masked to zero equals
    routed_partial on independently masked weights, bitwise, with rows whose
    experts span three owners and rows with two experts on one owner.

    The stage checks above are the guarantee. The final output is reduced in a
    different order (accepted): the default path adds each owner rank's scaled
    routed partial to its own shared shard partial in BF16 and all-reduces the
    per-owner sums in f32 (emulated below, shard r with owner r); the op sums a
    row's k outputs in f32 (one BF16 rounding), scales, and adds the summed
    shared output once. That difference has no useful analytic bound (under
    cancellation it is unbounded relative to the result:
    test_reduction_order_cancellation_example), so it is measured
    (_reduction_ulps) and held to an EMPIRICAL tolerance on this test's
    realistic rows (EMPIRICAL_TOL_ULPS). Padding and idle-rank rows return the shared expert alone on both."""
    _set_env(monkeypatch, MATCHED_ENV)
    to_jax = base._to_jax
    monkeypatch.setattr(
        base,
        "_to_jax",
        lambda t: _jx(t) if t.dtype == torch.float8_e4m3fn else to_jax(t),
    )
    rng = np.random.default_rng(9)
    gmm = base._gmm_prepared(E, H, I)
    g = torch.Generator().manual_seed(3)
    lean = torch.tensor([1.5, 1.5, 1.0, 1.0, 0.0, 0.0, -0.5, -0.5])
    gate = base.FakeGate(
        (torch.randn(E, H, generator=g) * 0.08).to(torch.bfloat16),
        lean * 0.3,
        torch.zeros(E),
    )
    mlp, _ = _shared_mlp(rng)
    t_local, real = 16, [13, 16, 0, 5]
    xs = [
        torch.from_numpy(rng.normal(0, 1, (t_local, H)).astype(np.float32)).to(
            torch.bfloat16
        )
        for _ in range(EP)
    ]
    kernel = MatchedStandIn()
    caplog.set_level("INFO", op_mod.logger.name)
    with op_mod.kernel_override(kernel):
        for rank in range(EP):
            moe = _draft_moe(gmm, gate, mlp, first=2 * rank, count=2)
            assert op_mod.prepare_moe_layer_for_fused_ep(
                moe, ep=EP, ep_rank=rank, multimodal_enabled=False, dspark_draft=True
            )
            key = getattr(moe, op_mod._KEY_ATTR)
            assert op_mod.key_matched(key) and key[13] == (*TILES, TP)
            assert getattr(moe, op_mod._LARGE_KEY_ATTR) is None  # pushes every size
            num = torch.tensor(real[rank], dtype=torch.int32)
            gating = op_mod.local_gating_logits(moe, xs[rank], num)
            op_mod.apply_fused_ep(moe, xs[rank], gating)
        (exported,) = cpu_op
        got = exported.fn(
            *base._global_args(exported.calls, exported.in_specs, exported.mesh)
        )
    (call,) = kernel.calls
    assert call["shared_output_scale"] == base.SCALE
    lines = [
        r.getMessage()
        for r in caplog.records
        if "site=dsv41_draft_fused_ep" in r.message
    ]
    assert lines and all(
        "used=True reason=matched act=block512 wire=bf16 weights=k512 shared=tp4eq "
        f"tile_k={TILES[0]},{TILES[1]}" in line
        for line in lines
    )
    x = jnp.concatenate([base._to_jax(t) for t in xs])
    live = np.concatenate([np.arange(t_local) < n for n in real])
    # Routing: the default path's router on the BF16 gate logits.
    logits = jnp.asarray(
        torch.nn.functional.linear(torch.cat(xs), gate.weight).float().numpy()
    )
    w_ref, ids_ref = mref.fallback_route(
        logits, jnp.asarray(gate.e_score_correction_bias.numpy()), topk=TOPK
    )
    ids, w_bf16, valid = kernel.routing
    assert np.array_equal(valid[:, 0], live)
    np.testing.assert_array_equal(ids[live], np.asarray(ids_ref)[live])
    np.testing.assert_array_equal(
        w_bf16[live], np.asarray(w_ref.astype(jnp.bfloat16), np.float32)[live]
    )
    # Per (row, expert): bitwise (unrouted slots stay zero on both sides).
    w1 = jnp.asarray(
        base._gmm_layout_dequant(
            gmm["w13_weight"], np.ones_like(gmm["w13_weight_scale"])
        )
    )
    w2 = jnp.asarray(
        base._gmm_layout_dequant(gmm["w2_weight"], np.ones_like(gmm["w2_weight_scale"]))
    )
    s1, s2 = gmm["w13_weight_scale"][:, :, 0], gmm["w2_weight_scale"][:, :, 0]
    ids_ref = np.asarray(ids_ref)
    expert_out = np.zeros((EP * t_local, TOPK, H), np.float32)
    for e in range(E):
        sel = np.argwhere((ids_ref == e) & live[:, None])
        if not len(sel):
            continue
        expert_out[sel[:, 0], sel[:, 1]] = np.asarray(
            _ref_expert_ffn(
                x[sel[:, 0]], w1[e].astype(mref.FP8), jnp.asarray(s1[e]),
                w2[e].astype(mref.FP8), jnp.asarray(s2[e]),
                inter_padded=IP, tile_k1=TILES[0], tile_k2=TILES[1],
            ),
            np.float32,
        )  # fmt: skip
    np.testing.assert_array_equal(kernel.expert_out, expert_out)
    # Each row's scaled routed output: bitwise.
    w_live = jnp.where(jnp.asarray(live)[:, None], w_ref, 0.0)
    routed = np.asarray(
        mref.routed_partial(jnp.asarray(expert_out, jnp.bfloat16), w_live, base.SCALE),
        np.float32,
    )
    np.testing.assert_array_equal(kernel.routed_scaled, routed)
    # Shared expert: the TP ranks' partials from the loaded codes, summed.
    down = mlp.down_proj
    codes = (
        _jx(mlp.gate_up_proj.weight),
        _jx(mlp.gate_up_proj.weight_scale).reshape(-1),
        _jx(down.weight_k_shards),
        _jx(down.weight_k_shard_scale),
    )
    shard_partials = []
    for r in range(EP):
        rows = slice(r * t_local, (r + 1) * t_local)
        shard_partials.append(
            mref.shared_partials_from_codes(x[rows], *codes, tp=TP, limit=LIMIT)
        )
    shared = np.concatenate(
        [
            np.asarray(mref.fallback_reduce(jnp.stack(p)), np.float32)
            for p in shard_partials
        ]
    )
    np.testing.assert_array_equal(kernel.shared, shared)
    # Each owner's scaled routed partial, from the op's combine with masked
    # weights, against routed_partial on independently masked weights: bitwise.
    owner = ids_ref // (E // EP)
    owner_partials = []
    for o in range(EP):
        w_o = jnp.where(jnp.asarray(owner == o), w_live, 0.0)
        r_o = mref.routed_partial(
            jnp.asarray(expert_out, jnp.bfloat16), w_o, base.SCALE
        )
        np.testing.assert_array_equal(
            kernel.owner_scaled[o], np.asarray(r_o, np.float32)
        )
        owner_partials.append(r_o)
    spans = [len(set(o)) for o in owner[live]]
    assert 3 in spans and any(n < TOPK for n in spans)
    # Final output: the default path's per-owner sums, all-reduced (reported).
    shared_by_owner = [
        jnp.concatenate([p[o] for p in shard_partials]) for o in range(EP)
    ]
    ulps, n_diff = _reduction_ulps(
        np.asarray(got, np.float32), routed, shared, owner_partials, shared_by_owner
    )
    print(
        f"matched op vs default-path reduction: max {ulps.max():.2f} BF16 ULP of "
        f"the largest intermediate, {n_diff:.4f} of elements differ, empirical "
        f"tolerance {EMPIRICAL_TOL_ULPS}"
    )
    assert ulps.max() <= EMPIRICAL_TOL_ULPS
    got32 = np.asarray(got, np.float32)
    # Masked rows: padding and the idle rank carry the shared expert only.
    for r in range(EP):
        rows = slice(r * t_local + real[r], (r + 1) * t_local)
        np.testing.assert_array_equal(got32[rows], shared[rows])


# The reduction-order difference allowed on realistic rows, in BF16 ULP of the
# largest intermediate: an empirical tolerance (the whole-op test measures 2.5,
# the review's 5-ULP example measures below it), not a bound.
EMPIRICAL_TOL_ULPS = 6.0


def _reduction_ulps(got, routed, shared, owner_partials, shared_by_owner):
    """|op - default path| in BF16 ULP of M, the largest magnitude of every
    intermediate the two orders round (the scaled routed sum, the shared sum,
    each owner's scaled partial, shared shard partial and BF16 owner sum, and
    both outputs), per element. Returns (ulps, fraction of elements differing)."""
    owner_sums = [r + s for r, s in zip(owner_partials, shared_by_owner)]
    want = np.asarray(mref.fallback_reduce(jnp.stack(owner_sums)), np.float32)
    mags = [np.abs(np.asarray(a, np.float32)) for a in [routed, shared, want, got]]
    for group in (owner_partials, shared_by_owner, owner_sums):
        mags += [np.abs(np.asarray(a, np.float32)) for a in group]
    m = np.maximum.reduce(mags)
    return np.abs(got - want) / _ulp(m), float(np.mean(got != want))


def _reduction_example(outs, owners, weight, shard):
    """One row pattern (repeated over 16 rows): expert slot j's output outs[j] on
    owner owners[j], equal router weights, shared shard partials shard[o]. The
    op's combine (interpreted) with the folded shared add, and the default
    path's per-owner sums all-reduced. Returns (op, default path, ulps)."""
    t, k = 16, len(outs)
    full = np.zeros((t, k, H), np.float32)
    full[..., :] = np.asarray(outs, np.float32)[None, :, None]
    w = jnp.full((t, k), weight, jnp.float32)
    w_bf16 = w.astype(jnp.bfloat16).astype(jnp.float32)
    shared_by_owner = [jnp.full((t, H), v, jnp.bfloat16) for v in shard]
    shared = mref.fallback_reduce(jnp.stack(shared_by_owner))
    arrivals = jnp.asarray(full.reshape(t * k, H // 128, 128), jnp.bfloat16)
    pos = jnp.arange(t * k, dtype=jnp.int32).reshape(t, k)
    args = (arrivals, jnp.ones((8, 128), jnp.float32), pos, jnp.zeros_like(pos))
    got = layer_k512._combine_arrivals_fs(
        *args,
        w_bf16,
        jnp.bfloat16,
        fold=(jnp.ones((t,), bool), shared, base.SCALE),
        strict_bf16=True,
    )
    expert_out = jnp.asarray(full, jnp.bfloat16)
    owners = np.asarray(owners)
    owner_partials = [
        mref.routed_partial(
            expert_out, jnp.where(jnp.asarray(owners == o)[None], w, 0.0), base.SCALE
        )
        for o in range(EP)
    ]
    routed = mref.routed_partial(expert_out, w, base.SCALE)
    got = np.asarray(got, np.float32)
    owner_sums = [r + s for r, s in zip(owner_partials, shared_by_owner)]
    want = np.asarray(mref.fallback_reduce(jnp.stack(owner_sums)), np.float32)
    ulps, _ = _reduction_ulps(got, routed, shared, owner_partials, shared_by_owner)
    return got, want, ulps


def test_reduction_order_example_within_the_tolerance(_interpret_decode_combine):
    """The second review's case: three equal weights, one expert on each of three
    owners (outputs 2.046875, 3.34375, -3.3125), shared shard partials
    1.703125, 1.8046875, -1.859375, -1.7265625: the op gives 0.96875 and the
    default path 0.9296875, 5 ULP of the output, within the empirical tolerance
    in ULP of the largest intermediate (an owner sum)."""
    got, want, ulps = _reduction_example(
        [2.046875, 3.34375, -3.3125],
        [0, 1, 2],
        1.0 / 3.0,
        [1.703125, 1.8046875, -1.859375, -1.7265625],
    )
    assert got[0, 0] == 0.96875 and want[0, 0] == 0.9296875
    assert 0 < ulps.max() <= EMPIRICAL_TOL_ULPS


def test_reduction_order_cancellation_example(_interpret_decode_combine):
    """The accepted reduction-order deviation is unbounded relative to the
    result under cancellation (third review): outputs 1, 2^-26, -1 on owners
    0, 1, 0, equal weights, no shared output. The op's f32 row sum absorbs the
    2^-26 term (0), the default path keeps it in owner 1's own partial. The
    difference is far above the empirical tolerance in ULP of the largest
    intermediate (128 here), and tiny in absolute terms."""
    got, want, ulps = _reduction_example(
        [1.0, 2.0**-26, -1.0], [0, 1, 0], 1.0 / 3.0, [0.0, 0.0, 0.0, 0.0]
    )
    print(
        f"cancellation: op {got[0, 0]!r}, default path {want[0, 0]!r}, "
        f"{ulps.max():.0f} ULP of the largest intermediate"
    )
    assert got[0, 0] == 0.0 and want[0, 0] != 0.0
    assert abs(want[0, 0]) < 2.0**-26
    assert ulps.max() > EMPIRICAL_TOL_ULPS


def _k_shard_shared(mlp, x):
    ops = [_jx(t) for t in mm.shared_operands(SimpleNamespace(shared_experts=mlp))]
    return fp8_swiglu_mlp_k_shards(x, *ops, limit=LIMIT, scale_floor=1e-12)


def test_target_layer_never_takes_the_matched_op(cpu_op, monkeypatch):  # noqa: F811
    """With the switch on, a target (non-NextN) push layer builds today's key."""
    _set_env(monkeypatch, MATCHED_ENV)
    monkeypatch.setenv("SGLANG_TPU_DSV41_FUSED_EP_PUSH_SHARED_INOP", "1")
    gmm = base._gmm_prepared(E, H, I)
    gate = base.FakeGate(
        torch.zeros(E, H, dtype=torch.bfloat16), torch.zeros(E), torch.zeros(E)
    )
    mlp, _ = _shared_mlp(np.random.default_rng(1))
    moe = _draft_moe(gmm, gate, mlp, first=0, count=2)
    moe.is_nextn = False
    with op_mod.kernel_override(MatchedStandIn()):
        assert op_mod.prepare_moe_layer_for_fused_ep(
            moe, ep=EP, ep_rank=0, multimodal_enabled=False
        )
    key = getattr(moe, op_mod._KEY_ATTR)
    assert not op_mod.key_matched(key)
    assert key == (
        EP,
        TOPK,
        True,
        base.SCALE,
        I,
        "ep",
        "k512",
        0,
        "push",
        0,
        False,
        False,
        10.0,
    )


def test_draft_layer_without_k_shards_is_refused(cpu_op, monkeypatch):  # noqa: F811
    _set_env(monkeypatch, MATCHED_ENV)
    gmm = base._gmm_prepared(E, H, I)
    gate = base.FakeGate(
        torch.zeros(E, H, dtype=torch.bfloat16), torch.zeros(E), torch.zeros(E)
    )
    mlp, _ = _shared_mlp(np.random.default_rng(1), k_shards=0)
    moe = _draft_moe(gmm, gate, mlp, first=0, count=2)
    with op_mod.kernel_override(MatchedStandIn()):
        with pytest.raises(ValueError, match="per-K-shard"):
            op_mod.prepare_moe_layer_for_fused_ep(
                moe, ep=EP, ep_rank=0, multimodal_enabled=False, dspark_draft=True
            )


def test_k32z_target_draft_takes_k512(cpu_op, monkeypatch):  # noqa: F811
    """A deferred (K32Z-target) draft layer is finished as K512 before the
    matched op converts it."""
    _set_env(monkeypatch, MATCHED_ENV)
    gmm = base._gmm_prepared(E, H, I)
    gate = base.FakeGate(
        torch.zeros(E, H, dtype=torch.bfloat16), torch.zeros(E), torch.zeros(E)
    )
    mlp, _ = _shared_mlp(np.random.default_rng(1))
    moe = _draft_moe(gmm, gate, mlp, first=0, count=2)
    finished = []
    from sglang_tpu import dsv4_mxfp4_k32z as k32z

    monkeypatch.setattr(k32z, "finish_deferred_as_k512", lambda m: finished.append(m))
    with op_mod.kernel_override(MatchedStandIn()):
        assert op_mod.prepare_moe_layer_for_fused_ep(
            moe, ep=EP, ep_rank=0, multimodal_enabled=False, dspark_draft=True
        )
    assert finished == [moe.experts]
    assert getattr(moe, op_mod._KEY_ATTR)[6] == "k512_bq"


# --------------------------------------------------------------------------- #
# draft_default_paths: the hook marks the shared down projection; check_engaged.
# --------------------------------------------------------------------------- #
def _core_init(moe, config=None, *, is_nextn=False, layer_id=0, **_):
    moe.layer_id = layer_id
    moe.is_nextn = is_nextn
    moe.tp_size = 8
    moe.experts = torch.nn.Module()
    moe.shared_experts = torch.nn.Module()
    moe.shared_experts.down_proj = torch.nn.Module()
    moe._shared_expert_tp1 = True


def test_hook_marks_the_draft_shared_down_projection(monkeypatch):
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED", "1")
    assert ddp.hook_specs()  # registered by the matched switch alone
    draft, target = torch.nn.Module(), torch.nn.Module()
    ddp.init_draft_moe(_core_init, draft, None, is_nextn=True, layer_id=7)
    ddp.init_draft_moe(_core_init, target, None, is_nextn=False, layer_id=3)
    assert getattr(draft.shared_experts.down_proj, fp8_linear.K_SHARDS_ATTR) == 8
    assert not hasattr(target.shared_experts.down_proj, fp8_linear.K_SHARDS_ATTR)
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED", "0")
    assert ddp.hook_specs() == []


def test_check_engaged_requires_the_matched_op(monkeypatch):
    monkeypatch.setenv("SGLANG_TPU_DSV41_DRAFT_FUSED_EP_MATCHED", "1")
    matched_key = (
        8,
        3,
        True,
        1.5,
        2304,
        "ep",
        "k512_bq",
        0,
        "push",
        0,
        False,
        False,
        10.0,
        (5120, 512, 8),
    )

    def draft(key, ready=True):
        moe = torch.nn.Module()
        moe.is_nextn, moe.layer_id = True, 1
        moe.experts = torch.nn.Module()
        setattr(moe.experts, ddp.DRAFT_EXPERTS_ATTR, True)
        moe.shared_experts = None
        setattr(moe, op_mod.READY_ATTR, ready)
        setattr(moe, op_mod._KEY_ATTR, key)
        model = torch.nn.Module()
        model.moe = moe
        return model

    ddp.check_engaged(draft(matched_key))
    with pytest.raises(RuntimeError, match="without the matched op"):
        ddp.check_engaged(draft(matched_key[:13]))
    with pytest.raises(RuntimeError, match="does not run fused EP"):
        ddp.check_engaged(draft(None, ready=False))


# --------------------------------------------------------------------------- #
# The real push op at the drafter's geometry, traced (not run) as on a v7x.
# --------------------------------------------------------------------------- #
def test_real_push_op_traces_fp4_bq_with_k_shard_shared(monkeypatch):
    """make_fused_ep_moe("k512_bq", push, in-op shared expert with 8 K shards)
    traced at V4.1 drafter geometry (16 local experts, top-3, hidden 5120,
    intermediate 2560 / 2304) with the push recipe's envs, as on a v7x: the
    push kernel builds the FP4_BQ body (its name carries the k tiles), BF16
    staging and wire fit the VMEM budget (the build would refuse otherwise),
    and the layer key carries both options."""
    import test_push_w1_trim as w1t

    ep, g, hid, ip, sh_i, rows = 8, 16, 5120, 2560, 2304, 16
    if len(jax.devices()) < ep:
        pytest.skip(f"needs {ep} host devices (XLA_FLAGS set before jax import)")
    builds = []
    real = layer_k512.build_push_moe_kernel
    monkeypatch.setattr(
        layer_k512,
        "build_push_moe_kernel",
        lambda **kw: builds.append(kw) or real(**kw),
    )
    mesh = jax.sharding.Mesh(np.asarray(jax.devices()[:ep]), ("ep",))
    shard = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec("ep"))
    rep = jax.sharding.NamedSharding(mesh, jax.sharding.PartitionSpec())
    e, t = ep * g, ep * rows
    r1, r2 = fe.fp4_scale_rows(hid, padded=True), fe.fp4_scale_rows(ip, padded=True)
    sds = jax.ShapeDtypeStruct
    args = (
        sds((t, hid), jnp.bfloat16, sharding=shard),
        sds((t, e), jnp.float32, sharding=shard),
        sds((e, hid, 2 * ip), jnp.float4_e2m1fn, sharding=shard),
        sds((e, ip, hid), jnp.float4_e2m1fn, sharding=shard),
        sds((e * r1, 2 * ip), jnp.float32, sharding=shard),
        sds((e * r2, hid), jnp.float32, sharding=shard),
        sds((e,), jnp.float32, sharding=rep),
    )
    shared = (
        sds((hid, 2 * sh_i), jnp.float8_e4m3fn, sharding=rep),
        sds((2 * sh_i,), jnp.float32, sharding=rep),
        sds((sh_i, hid), jnp.float8_e4m3fn, sharding=rep),
        sds((8, hid), jnp.float32, sharding=rep),
    )
    import contextlib

    from sglang_tpu.envs import envs as tpu_envs

    with contextlib.ExitStack() as stack:
        for name, value in w1t.RECIPE.items():
            stack.enter_context(getattr(tpu_envs, name).override(value))
        stack.enter_context(w1t._tpu7x())
        layer_k512._LAYER_SM_CACHE.clear()
        op = fe.make_fused_ep_moe(
            mesh,
            topk=3,
            expert_format=fe.EXPERT_FORMAT_K512_BQ,
            dispatch=fe.DISPATCH_PUSH,
            jit=False,
            shared_limit=10.0,
            bq_tile_k=(5120, 512),
            shared_k_shards=8,
        )
        closed = jax.make_jaxpr(lambda *a, w: op(*a, shared=w))(*args, w=shared)
        jx = str(closed)
        keys = list(layer_k512._LAYER_SM_CACHE)
        layer_k512._LAYER_SM_CACHE.clear()
        # The router check (draft_router_check) adds the routing outputs; off,
        # the op has its one output and no key entry.
        checked = fe.make_fused_ep_moe(
            mesh,
            topk=3,
            expert_format=fe.EXPERT_FORMAT_K512_BQ,
            dispatch=fe.DISPATCH_PUSH,
            jit=False,
            shared_limit=10.0,
            bq_tile_k=(5120, 512),
            shared_k_shards=8,
            return_routing=True,
        )
        rc_closed = jax.make_jaxpr(lambda *a, w: checked(*a, shared=w))(*args, w=shared)
        rc_keys = list(layer_k512._LAYER_SM_CACHE)
        layer_k512._LAYER_SM_CACHE.clear()
        # The routing-metadata prologue would replace FP4_BQ's routing: refused.
        with tpu_envs.SGLANG_TPU_DSV41_MOE_ROUTING_META_PALLAS.override(True):
            with pytest.raises(ValueError, match="FP4_BQ"):
                jax.make_jaxpr(lambda *a, w: op(*a, shared=w))(*args, w=shared)
        layer_k512._LAYER_SM_CACHE.clear()
    assert len(closed.out_avals) == 1 and not any(
        "return_routing" in str(k) for k in keys
    )
    out_aval, ids_aval, w_aval = rc_closed.out_avals
    assert out_aval == closed.out_avals[0]
    assert ids_aval.shape == w_aval.shape == (8 * rows, 3)
    assert (ids_aval.dtype, w_aval.dtype) == (jnp.int32, jnp.float32)
    assert all(("return_routing", True) in k for k in rc_keys)
    assert builds and all(
        kw["weight_format"] == host.WeightFormat.FP4_BQ for kw in builds
    )
    assert all(kw["bq_tile_k"] == (5120, 512) for kw in builds)
    assert "push_fused_moe_fp4bqw_k5120_512" in jx
    assert keys and all(
        ("bq_tile_k", (5120, 512)) in k and ("shared_k_shards", 8) in k for k in keys
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
