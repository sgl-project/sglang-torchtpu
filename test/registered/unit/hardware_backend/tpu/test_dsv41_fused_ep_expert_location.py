# SPDX-License-Identifier: Apache-2.0
"""CPU checks for a DeepSeek-V4.1 fused EP layer placed by SGLang's expert location
metadata (``--init-expert-location`` / ``--ep-num-redundant-experts``).

A layer whose experts the stock loader stored in physical slot order runs the
``_placed`` op of ``sglang_tpu/models/deepseek_v41/fused_ep_op.py``, which takes
the logical -> physical ``expert_slot`` table cut from the same metadata. The
tests build such layers, run both EP ranks through the real op body and compare
with the layer in logical order bit for bit; they also cover the slot table
buffer and the refusals of preparation.
Nothing here needs a TPU: torch_tpu's mesh and op export are replaced by a CPU
JAX mesh and an eager runner that hands the op body the global arrays
torch_tpu would, and the kernel by dsv41_fused_ep_reference.reference_moe
(fused_ep_op.kernel_override).

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
"""

import functools
import os
import pickle
import sys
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
register_tpu_ci(
    est_time=30,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "dpa"],
)

jax = pytest.importorskip("jax")
pytest.importorskip("ml_dtypes")
torch = pytest.importorskip("torch")

import dsv41_fused_ep_reference as ref  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from jax.sharding import Mesh, NamedSharding  # noqa: E402
from jax.sharding import PartitionSpec as P  # noqa: E402

from sglang.srt.eplb.expert_location import (  # noqa: E402
    get_global_expert_location_metadata,
    set_global_expert_location_metadata,
)
from sglang.srt.model_executor.forward_mode import ForwardMode  # noqa: E402
from sglang_tpu.models.deepseek_v41 import fused_ep_op as op_mod  # noqa: E402
from sglang_tpu.moe import fused_ep as core  # noqa: E402

FP4_X2 = torch.float4_e2m1fn_x2
# The resolved all-gather selection the core hands the provider.
IMPL_V2 = core.FusedEpImpl(name="v2", dispatch="all_gather")

# The buffers of a prepared layer that is not placed.
UNPLACED_BUFFERS = {
    "_fused_ep_w1",
    "_fused_ep_w2",
    "_fused_ep_w1_scale",
    "_fused_ep_w2_scale",
    "_fused_ep_rank",
}


@pytest.fixture(autouse=True)
def no_expert_location():
    """No expert location unless a test publishes one."""
    previous = get_global_expert_location_metadata()
    set_global_expert_location_metadata(None, allow_overwrite=True)
    yield
    set_global_expert_location_metadata(previous, allow_overwrite=True)


def publish(layout):
    return ref.expert_location_metadata(layout, publish=True)


def prepare_layer(moe, *, impl=IMPL_V2, **kwargs):
    """The provider's per-layer preparation under the all-gather selection."""
    return op_mod.prepare_moe_layer_for_fused_ep(moe, impl=impl, **kwargs)


IMAGE_TOKEN_ID = 7
# Tiny served structure: H and the padded intermediate are one 512 block each,
# the logical intermediate is padded inside each gate/up half like V4.1's.
E, H, I, IP, TOPK, SCALE = 4, 512, 384, 512, 2, 1.5
SHARED_I = 64


# --------------------------------------------------------------------------- #
# gmm-layout experts.
# --------------------------------------------------------------------------- #
@functools.cache
def _gmm_prepared(num_experts, hidden, padded_inter):
    """Random experts in the layout gmm_v2 serves (what the gmm preparation
    leaves): FP4 packed along K in uint8 and block-512 f32 scales."""
    rng = np.random.default_rng(num_experts)

    def scale(*shape):
        return (2.0 ** rng.integers(-6, -2, shape)).astype(np.float32)

    def packed(*shape):
        return rng.integers(0, 256, shape, dtype=np.uint8)

    qb, ip = ref.RHS_QB, padded_inter
    return {
        "w13_weight": packed(num_experts, hidden // 2, 2 * ip),
        "w13_weight_scale": scale(num_experts, hidden // qb, 1, 2 * ip),
        "w2_weight": packed(num_experts, ip // 2, hidden),
        "w2_weight_scale": scale(num_experts, ip // qb, 1, hidden),
    }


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
    def __init__(self, gmm, first, count, ids=None):
        """Experts ``[first, first + count)``, or the logical experts ``ids`` in
        that order (a layer stored in physical slot order, which loads by the
        expert location)."""
        super().__init__()
        if ids is not None:
            count = len(ids)
        for name, value in gmm.items():
            rows = value[first : first + count] if ids is None else value[list(ids)]
            local = torch.from_numpy(np.ascontiguousarray(rows))
            self.register_parameter(
                name, torch.nn.Parameter(local.clone(), requires_grad=False)
            )
        self.num_local_experts = count
        self.uses_expert_location = ids is not None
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

    def __init__(self, config, gate, experts, shared, *, layer_id=0, tp1=True):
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


def _placed_moe(gmm, gate, shared, order, **kwargs):
    """A layer whose local slots hold the logical experts ``order``."""
    return FakeMoE(_config(), gate, FakeExperts(gmm, 0, 0, ids=order), shared, **kwargs)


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
            out = torch.zeros_like(args[0])
            if len(self.out_specs) == 1:
                return out
            # A load op also returns rows per slot (w1 is one rank's shard).
            slots = int(args[2].shape[0]) * self.mesh.shape["ep"]
            return out, torch.zeros(slots, dtype=torch.int32)
        (out,) = [self.fn(*_global_args([args], self.in_specs, self.mesh))]
        return _to_torch(out)


@pytest.fixture
def cpu_op(monkeypatch):
    """Patch torch_tpu's mesh and export; returns the exports made."""
    ref.import_fused_moe_v2(isolated=True)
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


@pytest.fixture
def no_op_build(monkeypatch):
    """Preparation without building the torch_tpu op (nothing calls it)."""
    monkeypatch.setattr(op_mod, "_build_op", lambda *key: "op")


class ReferenceKernel:
    """fused_ep_moe_v2's contract on global arrays, computed by reference_moe."""

    def __init__(self):
        self.calls = []

    def __call__(self, x, w1, w2, w1_scale, w2_scale, gating, **kw):
        self.calls.append(
            dict(
                kw,
                w1=w1,
                w2=w2,
                w1_scale=w1_scale,
                w2_scale=w2_scale,
                gating=gating,
            )
        )
        w1_logical = ref.dequantize_kernel_layout(w1, w1_scale)
        w2_logical = ref.dequantize_kernel_layout(w2, w2_scale)
        expert_slot = kw.get("expert_slot")
        if expert_slot is not None:
            # Weights are in slot order. The kernel sends a row to any listed
            # copy of its expert, so every listed copy must hold the first
            # column's weights; the reference then reads the first column.
            table = np.asarray(expert_slot)
            first = table[:, 0]
            for column in table[:, 1:].T:
                listed = column >= 0
                for w in (w1_logical, w2_logical):
                    np.testing.assert_array_equal(
                        _bits(w[column[listed]]), _bits(w[first[listed]])
                    )
            w1_logical, w2_logical = w1_logical[first], w2_logical[first]
        out = ref.reference_moe(
            x,
            gating,
            w1_logical,
            w2_logical,
            kw["score_bias"],
            topk=kw["topk"],
            renormalize=kw["renormalize"],
            routed_scaling_factor=kw["routed_scaling_factor"],
            logical_intermediate_size=kw["logical_intermediate_size"],
        )
        out = out.astype(x.dtype)
        if kw.get("expert_load") is None:
            return out
        return out, self._add_load(kw["expert_load"], gating, kw)

    @staticmethod
    def _add_load(expert_load, gating, kw):
        """``expert_load`` plus the rows each slot gets: a row of expert e goes
        to the (row mod copies)-th listed slot of e, padding rows to none."""
        _, ids, valid = ref.route(
            gating,
            kw["score_bias"],
            topk=kw["topk"],
            renormalize=kw["renormalize"],
            routed_scaling_factor=kw["routed_scaling_factor"],
        )
        table = np.asarray(kw["expert_slot"])
        load = np.array(expert_load)
        for row, (row_ids, real) in enumerate(zip(np.asarray(ids), np.asarray(valid))):
            if not real[0]:
                continue
            for expert in row_ids:
                slots = table[expert][table[expert] >= 0]
                load[slots[row % len(slots)]] += 1
        return jnp.asarray(load, jnp.int32)


class MaxLen:
    def is_max_len(self):
        return True


# --------------------------------------------------------------------------- #
# 4 experts, EP 2, one layer (id 0). ``layout`` is the layer's physical -> logical
# row: rank r holds the next half of it. ``table`` is expert_slot, copies of an
# expert in slot order.
# --------------------------------------------------------------------------- #
CASES = {
    # Slots == experts: no replica.
    "permutation": dict(layout=[[2, 0, 1, 3]], table=[[1], [2], [0], [3]]),
    # A replica in each rank's last slot.
    "replica-last-slot": dict(
        layout=[[0, 1, 2, 2, 3, 0]], table=[[0, 5], [1, -1], [2, 3], [4, -1]]
    ),
    # Replicas anywhere in a rank's list.
    "replica-any-slot": dict(
        layout=[[0, 1, 2, 3, 0, 1]], table=[[0, 4], [1, 5], [2, -1], [3, -1]]
    ),
}
NAME_EP2 = op_mod._op_name(2, TOPK, True, SCALE, I)  # unplaced, ep 2


def _rank_orders(spec):
    row = spec["layout"][0]
    half = len(row) // 2
    return [row[:half], row[half:]]


def _prepare(moe, rank=0, **kwargs):
    with op_mod.kernel_override(None):
        return prepare_layer(
            moe, ep=2, ep_rank=rank, multimodal_enabled=False, **kwargs
        )


def _two_rank_outputs(cpu_op, gmm, gate, shared, *, orders=None, record_load=False):
    """Both EP ranks' fused outputs for fixed inputs, emulated in one process.
    ``orders`` gives each rank's logical experts in slot order (a placed layer),
    None the logical halves. With ``record_load`` the layers run the ``_load``
    op and the result's ``load`` is its rows per slot."""
    kernel = ReferenceKernel()
    g = torch.Generator().manual_seed(21)
    t_local, real = 8, [6, 8]
    xs = [torch.randn(t_local, H, generator=g) for _ in range(2)]
    outs, moes = [], []
    with op_mod.kernel_override(kernel):
        for rank in range(2):
            if orders is None:
                moe = _moe(gmm, gate, shared, first=2 * rank, count=2)
            else:
                moe = _placed_moe(gmm, gate, shared, orders[rank])
            assert prepare_layer(
                moe,
                ep=2,
                ep_rank=rank,
                multimodal_enabled=False,
                record_load=record_load,
            )
            fb = SimpleNamespace(
                forward_mode=ForwardMode.DECODE,
                num_token_non_padded=torch.tensor(real[rank], dtype=torch.int32),
                global_num_tokens_cpu=[t_local, t_local],
                dp_padding_mode=MaxLen(),
            )
            forward = getattr(moe, core.DP_LOCAL_FORWARD_ATTR)
            outs.append(forward(xs[rank], fb, input_ids=None))
            moes.append(moe)
        exported = cpu_op[-1]
        result = exported.fn(
            *_global_args(exported.calls, exported.in_specs, exported.mesh)
        )
        load = None
        if record_load:
            result, load = result
            load = _to_torch(load)
        routed = _to_torch(result)
    fused = torch.cat(
        [routed[r * t_local : (r + 1) * t_local] + outs[r] for r in range(2)]
    )
    return fused, SimpleNamespace(
        kernel=kernel, exported=exported, moes=moes, load=load
    )


@pytest.mark.parametrize("case", list(CASES))
def test_placed_layer_equals_the_unplaced_one(cpu_op, case):
    """Weights in slot order plus the metadata's slot table give the output of
    the layer in logical order on the same inputs, with or without replicas, and
    every listed copy of an expert holds its weights (ReferenceKernel)."""
    spec = CASES[case]
    gmm = _gmm_prepared(E, H, IP)
    gate, shared = _parts(torch.float32, seed=4)
    publish(spec["layout"])
    want, plain = _two_rank_outputs(cpu_op, gmm, gate, shared)
    got, placed = _two_rank_outputs(
        cpu_op, gmm, gate, shared, orders=_rank_orders(spec)
    )
    np.testing.assert_array_equal(_bits(got.numpy()), _bits(want.numpy()))

    # The unplaced layer (it does not load by the metadata) is untouched.
    assert plain.exported.name == NAME_EP2
    (plain_call,) = plain.kernel.calls
    assert "expert_slot" not in plain_call
    # The placed layer runs the `_placed` op, whose key has a tenth field.
    key = (2, TOPK, True, SCALE, I, "ep", "all_gather", (), 0, True)
    assert placed.exported.name == NAME_EP2 + "_placed"
    assert placed.exported.name == op_mod._op_name(*key)
    for moe in placed.moes:
        assert getattr(moe, op_mod._KEY_ATTR) == key
        assert op_mod.is_placed(moe.experts)
    # The kernel gets the table with every copy of each expert.
    (call,) = placed.kernel.calls
    np.testing.assert_array_equal(np.asarray(call["expert_slot"]), spec["table"])
    assert call["w1"].shape[0] == len(spec["layout"][0])


@pytest.mark.parametrize("case", list(CASES))
def test_placed_layer_registers_the_slot_table(no_op_build, case):
    spec = CASES[case]
    publish(spec["layout"])
    gate, shared = _parts(torch.float32)
    moe = _placed_moe(_gmm_prepared(E, H, IP), gate, shared, _rank_orders(spec)[0])
    assert op_mod.unmet_layer_requirements(moe, ep=2, multimodal_enabled=False) == []
    assert _prepare(moe)
    buffers = dict(moe.experts.named_buffers())
    assert set(buffers) == UNPLACED_BUFFERS | {op_mod.EXPERT_SLOT}
    assert buffers[op_mod.EXPERT_SLOT].dtype == torch.int32
    np.testing.assert_array_equal(buffers[op_mod.EXPERT_SLOT].numpy(), spec["table"])
    assert op_mod.is_placed(moe.experts)


def test_replica_slots_without_metadata_are_refused():
    gate, shared = _parts(torch.float32)
    spec = CASES["replica-last-slot"]
    moe = _placed_moe(_gmm_prepared(E, H, IP), gate, shared, _rank_orders(spec)[0])
    (unmet,) = op_mod.unmet_layer_requirements(moe, ep=2, multimodal_enabled=False)
    assert "split evenly over EP" in unmet and "--init-expert-location" in unmet


def test_location_with_more_slots_than_the_layer_holds_is_refused():
    """A file with replica slots, served without --ep-num-redundant-experts."""
    publish(CASES["replica-last-slot"]["layout"])  # six slots per layer
    gate, shared = _parts(torch.float32)
    moe = _placed_moe(_gmm_prepared(E, H, IP), gate, shared, [0, 1])
    (unmet,) = op_mod.unmet_layer_requirements(moe, ep=2, multimodal_enabled=False)
    assert unmet.startswith("6 expert slots over EP")


@pytest.mark.parametrize("published", [False, True])
def test_layer_that_does_not_load_by_the_metadata_stays_unplaced(
    no_op_build, published
):
    """Draft layers (and every layer without metadata) keep the unplaced key,
    op name and buffers of a server without expert location, also with a
    layer id the expert location does not list."""
    if published:
        publish(CASES["replica-last-slot"]["layout"])  # one row: layer 0
    gate, shared = _parts(torch.float32)
    moe = _moe(_gmm_prepared(E, H, IP), gate, shared, count=2, layer_id=3)
    assert _prepare(moe)
    assert set(dict(moe.experts.named_buffers())) == UNPLACED_BUFFERS
    key = getattr(moe, op_mod._KEY_ATTR)
    assert key == (2, TOPK, True, SCALE, I, "ep", "all_gather", (), 0)
    assert not op_mod.is_placed(moe.experts)
    assert op_mod._op_name(*key) == NAME_EP2


def test_layer_without_a_row_in_the_location_is_refused():
    """A file that lists fewer layers than load by it: core would load the
    unlisted layer in logical order, and it would run unplaced."""
    spec = CASES["permutation"]
    publish(spec["layout"])  # one row: layer 0
    gate, shared = _parts(torch.float32)
    order = _rank_orders(spec)[0]
    moe = _placed_moe(_gmm_prepared(E, H, IP), gate, shared, order, layer_id=1)
    (unmet,) = op_mod.unmet_layer_requirements(moe, ep=2, multimodal_enabled=False)
    assert unmet == "a row for this layer in --init-expert-location"
    with pytest.raises(ValueError, match="MoE layer 1 cannot run fused EP"):
        _prepare(moe)
    assert not getattr(moe, op_mod.READY_ATTR, False)
    assert moe.experts.w13_weight.numel() > 0  # nothing was converted


def test_incomplete_table_is_refused_before_any_conversion(no_op_build):
    publish([[0, 0, 1, 3]])  # logical expert 2 has no slot
    gate, shared = _parts(torch.float32)
    moe = _placed_moe(_gmm_prepared(E, H, IP), gate, shared, [0, 0])
    with pytest.raises(ValueError, match="no slot"):
        _prepare(moe)
    assert not getattr(moe, op_mod.READY_ATTR, False)
    assert moe.experts.w13_weight.numel() > 0  # nothing was converted


# --------------------------------------------------------------------------- #
# The `_load` op: the rows each physical slot gets, for the expert distribution
# recorder.
# --------------------------------------------------------------------------- #
PLACED_KEY = (2, TOPK, True, SCALE, I, "ep", "all_gather", (), 0, True)
LOAD_KEY = PLACED_KEY + (True,)


def test_load_op_name():
    assert op_mod._op_name(*LOAD_KEY).endswith("_placed_load")
    assert op_mod._op_name(*LOAD_KEY) != op_mod._op_name(*PLACED_KEY)
    assert op_mod._op_name(*PLACED_KEY[:9]) == NAME_EP2


def test_load_op_without_slot_table_is_refused(cpu_op):
    with op_mod.kernel_override(None):
        with pytest.raises(ValueError, match="load op is a placed op"):
            op_mod._get_op(2, TOPK, True, SCALE, I, load=True)


@pytest.mark.parametrize("placed", [False, True])
def test_record_load_gives_only_a_placed_layer_the_load_key(no_op_build, placed):
    spec = CASES["replica-last-slot"]
    publish(spec["layout"])
    gate, shared = _parts(torch.float32)
    gmm = _gmm_prepared(E, H, IP)
    if placed:
        moe = _placed_moe(gmm, gate, shared, _rank_orders(spec)[0])
    else:
        moe = _moe(gmm, gate, shared, count=2)
    assert not op_mod.returns_load(moe)
    assert _prepare(moe, record_load=True)
    assert getattr(moe, op_mod._KEY_ATTR) == (LOAD_KEY if placed else PLACED_KEY[:9])
    assert op_mod.returns_load(moe) == placed


@pytest.mark.parametrize("case", list(CASES))
def test_load_op_keeps_the_output_and_counts_rows_per_slot(cpu_op, monkeypatch, case):
    """The `_load` op returns the placed op's output bit for bit, plus rows per
    slot: every real row once per top-k expert, none for padding rows, and the
    slots of a logical expert add up to the reference router's count for it."""
    spec = CASES[case]
    gmm = _gmm_prepared(E, H, IP)
    gate, shared = _parts(torch.float32, seed=4)
    publish(spec["layout"])
    orders = _rank_orders(spec)
    want, _ = _two_rank_outputs(cpu_op, gmm, gate, shared, orders=orders)
    recorded = []
    monkeypatch.setattr(
        op_mod, "record_expert_load", lambda load, layer_id: recorded.append(layer_id)
    )
    got, loaded = _two_rank_outputs(
        cpu_op, gmm, gate, shared, orders=orders, record_load=True
    )
    np.testing.assert_array_equal(_bits(got.numpy()), _bits(want.numpy()))
    assert loaded.exported.name == NAME_EP2 + "_placed_load"
    assert recorded == [0, 0]  # each rank hands its layer's load to the recorder

    (call,) = loaded.kernel.calls
    _, ids, valid = ref.route(
        call["gating"],
        call["score_bias"],
        topk=TOPK,
        renormalize=True,
        routed_scaling_factor=SCALE,
    )
    real_rows = np.asarray(valid)[:, 0]
    assert real_rows.sum() == 14 < len(real_rows)  # 6 + 8 real rows, two padding
    per_expert = np.bincount(np.asarray(ids)[real_rows].ravel(), minlength=E)
    load, table = loaded.load.numpy(), np.asarray(spec["table"])
    assert load.dtype == np.int32 and load.shape == (len(spec["layout"][0]),)
    assert load.sum() == real_rows.sum() * TOPK
    for expert in range(E):
        slots = table[expert][table[expert] >= 0]
        assert load[slots].sum() == per_expert[expert]


@pytest.mark.parametrize(
    "mode, count_live_requests, want",
    [
        (ForwardMode.TARGET_VERIFY, False, 12),  # the bucket's rows, as served
        (ForwardMode.TARGET_VERIFY, True, 6),  # 2 live requests x 3 rows
        (ForwardMode.DECODE, True, 12),  # only a verify batch is counted by request
    ],
)
def test_verify_rows_of_padded_requests_are_not_real(mode, count_live_requests, want):
    fb = SimpleNamespace(
        forward_mode=mode,
        # Bucket of 4 requests, pool row 0 marks the two padded ones.
        req_pool_indices=torch.tensor([5, 3, 0, 0]),
        spec_info=SimpleNamespace(draft_token_num=3),
        num_token_non_padded=torch.tensor(12, dtype=torch.int32),
    )
    got = op_mod.real_row_count(fb, count_live_requests=count_live_requests)
    assert int(got) == want


def test_recorder_refuses_a_layer_that_keeps_gmm_v2(no_op_build, monkeypatch):
    """The recorder is fed by the prepared layers' kernel counts: a layer that
    loads by the expert location and keeps gmm_v2 (hash-routed) is refused."""
    spec = CASES["replica-last-slot"]
    publish(spec["layout"])
    gate, shared = _parts(torch.float32)
    hashed = _placed_moe(_gmm_prepared(E, H, IP), gate, shared, _rank_orders(spec)[0])
    hashed.is_hash = True
    model = torch.nn.ModuleList([hashed])
    moe_args = SimpleNamespace(expert_distribution_recorder_mode="stat")
    context = "sglang.srt.runtime_context."
    monkeypatch.setattr(
        context + "get_parallel",
        lambda: SimpleNamespace(moe_ep_size=2, moe_ep_rank=0),
    )
    monkeypatch.setattr(context + "get_exec", lambda: SimpleNamespace(moe=moe_args))
    monkeypatch.setattr("sglang.srt.layers.moe.get_moe_a2a_backend", lambda: None)
    monkeypatch.setattr(op_mod, "unmet_global_requirements", lambda *a, **k: [])
    with pytest.raises(ValueError, match="keep gmm_v2, and the recorder is only"):
        op_mod.prepare_model_for_fused_ep(model, impl=IMPL_V2)
    moe_args.expert_distribution_recorder_mode = None
    assert op_mod.prepare_model_for_fused_ep(model, impl=IMPL_V2) == 0


def test_load_reaches_the_recorder_through_a_direct_compile_callback(monkeypatch):
    """``record_expert_load`` registers one callback for the tensor, with a
    factory that shared compilation can pickle and the lowered-graph store can
    keep; outside a direct-compile trace it refuses."""
    pytest.importorskip("torch_tpu")
    from sglang_tpu.compilation import direct_compile
    from sglang_tpu.compilation import lowered_graph_cache as cache

    monkeypatch.setattr(
        "sglang.srt.runtime_context.get_parallel",
        lambda: SimpleNamespace(moe_ep_size=2, moe_ep_rank=0),
    )
    load = torch.zeros(4, dtype=torch.int32)
    with pytest.raises(RuntimeError, match="no direct-compile trace"):
        core.record_expert_load(load, 3)
    with direct_compile._collect_callbacks() as inserted:
        core.record_expert_load(load, 3)
    (entry,) = inserted
    assert entry.tensor is load
    factory = entry.callback_factory
    stored = cache.decode_callback_factory(cache.encode_callback_factory(factory))
    # functools.partial has no __eq__: compare its parts.
    for copy in (factory, pickle.loads(pickle.dumps(factory)), stored):
        assert (copy.func, copy.args, copy.keywords) == (
            core.expert_load_recorder,
            (3,),
            {},
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
