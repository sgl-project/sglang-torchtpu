# SPDX-License-Identifier: Apache-2.0
"""CPU checks for the static fused EP expert layout (expert_layout.py): file
validation, the slot table, the checkpoint read plan and the weight-loader
placement.

    PYTHONPATH=<tree>/python:<tree> python -m pytest -q <this file>
"""

import json
from types import SimpleNamespace

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

LAYOUT = {3: [[5, 0, 7, 2], [1, 6, 3, 4]]}


def test_read_validate_and_slot_table(tmp_path, monkeypatch):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    path = tmp_path / "layout.json"
    path.write_text(
        json.dumps({"experts": 8, "shards": 2, "slots": 4, "layers": {"3": LAYOUT[3]}})
    )
    with (
        tpu_envs.SGLANG_TPU_DSV41_FUSED_EP.override(True),
        tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LAYOUT.override(str(path)),
    ):
        layout = el.active_layout()
    assert layout == LAYOUT
    el.validate(layout, 8, 2)
    assert el.expert_slot_table(layout, 3, 8)[:, 0].tolist() == [1, 4, 3, 6, 7, 0, 5, 2]
    with pytest.raises(ValueError, match="not a permutation"):
        el.validate({3: [[0, 0, 7, 2], [1, 6, 3, 4]]}, 8, 2)
    with pytest.raises(ValueError, match="2 shards of 4"):
        el.validate({3: [[0, 1, 2], [3, 4, 5, 6, 7]]}, 8, 2)


@pytest.mark.parametrize(
    "name, ep, slots",
    [
        ("dsv41_flash_dp8_c32_visit.json", 8, 48),
        ("dsv41_flash_dp8_c128_visit.json", 8, 48),
        ("dsv41_flash_dp8_c256_extend_decode.json", 8, 48),
    ],
)
def test_packaged_layouts_are_valid(name, ep, slots):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    with (
        tpu_envs.SGLANG_TPU_DSV41_FUSED_EP.override(True),
        tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LAYOUT.override(name),
    ):
        assert el.layout_path() == str(el.PACKAGED_DIR / name)
        layout = el.active_layout()
    assert sorted(layout) == list(range(40))
    el.validate(layout, 384, ep)
    assert all(el.slots_per_shard(layout, layer) == slots for layer in layout)


def test_layout_ignored_without_fused_ep(tmp_path):
    """Without fused EP nothing places experts by slot, so the loader must not
    fetch the layout's permuted experts either (it would load wrong weights)."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import expert_layout as el
    from sglang_tpu.models.deepseek_v41.hooks import fused_ep_hook_specs

    path = tmp_path / "layout.json"
    path.write_text(
        json.dumps({"experts": 8, "shards": 2, "slots": 4, "layers": {"3": LAYOUT[3]}})
    )
    with (
        tpu_envs.SGLANG_TPU_DSV41_FUSED_EP.override(False),
        tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LAYOUT.override(str(path)),
    ):
        assert el.active_layout() is None
        assert fused_ep_hook_specs() == []


def test_keep_expert_reads_the_layout_experts():
    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    keep = el.keep_expert
    # Listed layer: this rank's layout experts, whatever the contiguous range.
    assert keep("layers.3.ffn.experts.5.w1.weight", LAYOUT, 0, (0, 4)) is True
    assert keep("layers.3.ffn.experts.1.w1.weight", LAYOUT, 0, (0, 4)) is False
    assert keep("model.layers.3.mlp.experts.6.down_proj.weight", LAYOUT, 1, (4, 8))
    # Unlisted layer: the contiguous range.
    assert keep("layers.4.ffn.experts.1.w1.weight", LAYOUT, 0, (0, 4)) is True
    assert keep("layers.4.ffn.experts.5.w1.weight", LAYOUT, 0, (0, 4)) is False
    # MTP tensors and non-expert tensors.
    assert keep("mtp.layers.3.ffn.experts.5.w1.weight", LAYOUT, 1, (4, 8)) is True
    assert keep("layers.3.ffn.gate.weight", LAYOUT, 0, (0, 4)) is None


def test_loader_plan_uses_the_layout(monkeypatch):
    from sglang_tpu.models.deepseek_v41 import expert_layout as el
    from sglang_tpu.models.deepseek_v41.loader import DSV41RunaiModelStreamerLoader

    monkeypatch.setattr(el, "active_layout", lambda: LAYOUT)
    loader = object.__new__(DSV41RunaiModelStreamerLoader)
    loader._expert_range = (4, 8)
    names = [f"layers.3.ffn.experts.{e}.w1.weight" for e in range(8)] + [
        "layers.3.attn.wq.weight"
    ]
    loader._layout_rank = None
    stock = loader._plan_expert_fetch({n: "s" for n in names})
    assert sorted(stock.local_experts) == sorted(names[4:8])
    loader._layout_rank = 1
    plan = loader._plan_expert_fetch({n: "s" for n in names})
    assert sorted(plan.local_experts) == sorted(names[e] for e in (1, 6, 3, 4))
    assert "layers.3.attn.wq.weight" in plan.kept
    assert sorted(plan.skipped) == sorted(names[e] for e in (0, 2, 5, 7))


def test_place_expert_ids_maps_to_layout_slots(monkeypatch):
    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    monkeypatch.setattr(el, "active_layout", lambda: LAYOUT)
    calls = []

    def original(moe, param, expert_id):
        calls.append(expert_id)
        yield expert_id - 4

    moe = SimpleNamespace(layer_id=3)
    param = SimpleNamespace()
    # Untagged layer: the stock mapping.
    assert list(el.place_expert_ids(original, moe, param, 6)) == [2]
    setattr(moe, el.LAYOUT_RANK_ATTR, 1)
    setattr(moe, el.FILLED_ATTR, {})
    assert list(el.place_expert_ids(original, moe, param, 6)) == [1]
    assert list(el.place_expert_ids(original, moe, param, 4)) == [3]
    assert list(el.place_expert_ids(original, moe, param, 5)) == []
    assert set().union(*(w.keys() for w in getattr(moe, el.FILLED_ATTR).values())) == {
        1,
        3,
    }
    # A layer outside the layout and parameters that need every expert.
    moe.layer_id = 9
    assert list(el.place_expert_ids(original, moe, param, 6)) == [2]
    moe.layer_id = 3
    param._sglang_require_global_experts = True
    assert list(el.place_expert_ids(original, moe, param, 6)) == [2]
    assert calls == [6, 6, 6]


def test_solve_lpt_balances():
    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    counts = [100, 90, 10, 10, 50, 50, 5, 5]
    shards = el.solve_lpt(counts, 2)
    el.validate({0: shards}, 8, 2)
    loads = [sum(counts[e] for e in s) for s in shards]
    assert max(loads) - min(loads) <= 10


def test_hook_registered_only_with_layout(monkeypatch):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.hooks import fused_ep_hook_specs

    target = (
        "sglang.srt.layers.moe.fused_moe_triton.layer.FusedMoE."
        "_weight_loader_expert_ids"
    )
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP.override(True):
        assert target not in [s[0] for s in fused_ep_hook_specs()]
        with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LAYOUT.override("/x.json"):
            assert target in [s[0] for s in fused_ep_hook_specs()]


# A layout with a spare slot per shard (rank 0 also lists expert 6, rank 1 also
# expert 5): no longer accepted.
SPARES = {3: [[5, 0, 7, 2, 6], [1, 6, 3, 4, 5]]}


def test_layouts_must_be_permutations():
    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    with pytest.raises(ValueError, match="2 shards of 4"):
        el.validate(SPARES, 8, 2)
    with pytest.raises(ValueError, match="not a permutation"):
        el.validate({3: [[5, 0, 7, 0], [1, 6, 3, 4]]}, 8, 2)
    with pytest.raises(ValueError, match="2 shards of 4"):
        el.validate({3: [[5, 0, 7, 2, 6], [1, 6, 3, 4]]}, 8, 2)


def test_minus_one_slots_are_never_routed(monkeypatch):
    """_to_slots over a table with -1 pads returns only listed copies, and
    splits a replicated expert's rows evenly over them."""
    jax = pytest.importorskip("jax")
    import sys
    import types

    import numpy as np

    if "torch_tpu._internal.pallas" not in sys.modules:
        for name in ("torch_tpu", "torch_tpu._internal", "torch_tpu._internal.pallas"):
            monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        monkeypatch.setattr(
            sys.modules["torch_tpu._internal.pallas"], "jax_op", None, raising=False
        )
    from sglang_tpu.moe.pallas.fused_moe_v2.layer import _to_slots

    # Expert 5 has copies at slots 0 and 9, expert 6 at 6 and 4; -1 pads the rest.
    table = jax.numpy.asarray(
        np.array(
            [[1, -1], [5, -1], [3, -1], [7, -1], [8, -1], [0, 9], [6, 4], [2, -1]],
            dtype=np.int32,
        )
    )
    rows = 24
    picks = np.tile(np.arange(8, dtype=np.int32)[None, :2], (rows, 1))
    picks[:, 1] = np.arange(rows) % 8
    for onehot in (False, True):
        for base in (0, 5, 13):
            got = np.asarray(
                _to_slots(jax.numpy.asarray(picks), table, base, onehot=onehot)
            )
            listed = {
                e: {s for s in row if s >= 0} for e, row in enumerate(table.tolist())
            }
            assert all(
                got[r, k] in listed[picks[r, k]] for r in range(rows) for k in range(2)
            )
    col = np.asarray(
        _to_slots(jax.numpy.asarray(np.full((rows, 1), 5, np.int32)), table, 0)
    )
    assert sorted(set(col[:, 0].tolist())) == [0, 9]
    assert (col[:, 0] == 0).sum() == (col[:, 0] == 9).sum()


def test_unfilled_names_every_tensor_with_a_missing_slot():
    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    moe = SimpleNamespace()
    setattr(moe, el.FILLED_ATTR, {})
    assert set(el.unfilled(moe, 2)) == {"w13_weight", "w2_weight"}
    full = {0: 2, 1: 2}
    # A scale seen on one slot only.
    setattr(
        moe,
        el.FILLED_ATTR,
        {"w13_weight": full, "w2_weight": {0: 1, 1: 1}, "w2_weight_scale": {0: 1}},
    )
    assert set(el.unfilled(moe, 2)) == {"w2_weight_scale"}
    # One w13 half missing on slot 1: its write count differs from slot 0's.
    setattr(
        moe, el.FILLED_ATTR, {"w13_weight": {0: 2, 1: 1}, "w2_weight": {0: 1, 1: 1}}
    )
    assert set(el.unfilled(moe, 2)) == {"w13_weight"}


def _local_expert_model(moe_cls):
    """Two MoE blocks under a layout listing both layers: a router block (layer
    3) and a hash-routed block (layer 4)."""
    import torch

    class Block(torch.nn.Module):
        def __init__(self, layer_id, is_hash):
            super().__init__()
            self.is_hash, self.is_nextn = is_hash, False
            self.experts = moe_cls(layer_id)
            self.gate = torch.nn.Linear(2, 8, bias=False)
            self.gate.e_score_correction_bias = torch.nn.Parameter(
                torch.arange(8.0), requires_grad=False
            )

    return torch.nn.ModuleList([Block(3, False), Block(4, True)])


def _local_expert_moe_cls():
    import torch

    class Moe(torch.nn.Module):
        def __init__(self, layer_id):
            super().__init__()
            self.layer_id, self.moe_ep_size, self.moe_ep_rank = layer_id, 2, 1
            self.num_experts, self.num_fused_shared_experts = 8, 0
            self.num_local_experts = 4

    return Moe


LOCAL_EXPERT_LAYOUT = {3: LAYOUT[3], 4: [[0, 1, 2, 3], [4, 5, 6, 7]]}


def test_local_expert_placement_places_router_layers_and_permutes_each_router_once(
    tmp_path, monkeypatch
):
    """Layout 2 (LOCAL_EXPERT_MOE, fused EP off): the layout is active, hash-routed
    blocks keep the logical order (their ids come from the hash table, not a
    router column), and each placed block's router columns and score bias move
    to physical-slot order exactly once, after every slot loaded."""
    import torch

    import sglang.srt.layers.moe.fused_moe_triton.layer as layer_mod
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import expert_layout as el
    from sglang_tpu.models.deepseek_v41.hooks import local_expert_layout_hook_specs

    moe_cls = _local_expert_moe_cls()
    monkeypatch.setattr(layer_mod, "FusedMoE", moe_cls)
    path = tmp_path / "local_expert.json"
    path.write_text(
        json.dumps(
            {
                "experts": 8,
                "shards": 2,
                "slots": 4,
                "layers": {"3": LAYOUT[3], "4": LOCAL_EXPERT_LAYOUT[4]},
            }
        )
    )
    model = _local_expert_model(moe_cls)
    router, hashed = model[0], model[1]
    weight0, bias0 = router.gate.weight.detach().clone(), torch.arange(8.0)
    with (
        tpu_envs.SGLANG_TPU_DSV41_FUSED_EP.override(False),
        tpu_envs.SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE.override(True),
        tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LAYOUT.override(str(path)),
        tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING.override("gate"),
    ):
        assert el.active_layout() == LOCAL_EXPERT_LAYOUT and el.local_expert_placement()
        assert len(local_expert_layout_hook_specs()) == 2
        assert el.tag_target_layers(model, LOCAL_EXPERT_LAYOUT) == 1
        assert getattr(router.experts, el.LAYOUT_RANK_ATTR) == 1
        assert getattr(hashed.experts, el.LAYOUT_RANK_ATTR, None) is None
        with pytest.raises(ValueError, match="left layout slots unloaded"):
            el.permute_local_expert_routers(model)
        # The loader wrote every slot of both expert tensors once.
        filled = {n: {s: 1 for s in range(4)} for n in ("w13_weight", "w2_weight")}
        setattr(router.experts, el.FILLED_ATTR, filled)
        assert el.permute_local_expert_routers(model) == 1
        assert el.permute_local_expert_routers(model) == 0  # idempotent
    order = el.physical_order(LOCAL_EXPERT_LAYOUT, 3)
    assert torch.equal(router.gate.weight, weight0[order])
    assert torch.equal(router.gate.e_score_correction_bias, bias0[order])
    assert torch.equal(hashed.gate.e_score_correction_bias, bias0)


def test_local_expert_placement_refusals_and_hooks(tmp_path, monkeypatch):
    """Layout 2 places a permutation routed by the router columns only: slot
    routing and layouts with spare slots are refused before any layer is tagged; the
    hooks register only for layout 2 with a layout and fused EP off."""
    import sglang.srt.layers.moe.fused_moe_triton.layer as layer_mod
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import expert_layout as el
    from sglang_tpu.models.deepseek_v41.hooks import local_expert_layout_hook_specs

    moe_cls = _local_expert_moe_cls()
    monkeypatch.setattr(layer_mod, "FusedMoE", moe_cls)
    path = tmp_path / "local_expert.json"
    path.write_text(json.dumps({"experts": 8, "shards": 2, "slots": 4, "layers": {}}))
    with (
        tpu_envs.SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE.override(True),
        tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LAYOUT.override(str(path)),
    ):
        with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING.override("slot"):
            with pytest.raises(ValueError, match="ROUTING=gate"):
                el.tag_target_layers(_local_expert_model(moe_cls), LOCAL_EXPERT_LAYOUT)
        with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING.override("gate"):
            model = _local_expert_model(moe_cls)
            with pytest.raises(ValueError, match="2 shards of 4"):
                el.tag_target_layers(model, SPARES)
            assert getattr(model[0].experts, el.LAYOUT_RANK_ATTR, None) is None
        with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP.override(True):
            assert local_expert_layout_hook_specs() == []
    with tpu_envs.SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE.override(True):
        assert local_expert_layout_hook_specs() == []  # no layout


def test_packaged_ep4_layout_is_valid():
    """The EP4 co-visit layout for layout 2 (4 groups of 96 home experts)."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    with (
        tpu_envs.SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE.override(True),
        tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LAYOUT.override(
            "dsv41_flash_ep4_c4_covisit.json"
        ),
    ):
        layout = el.active_layout()
    assert sorted(layout) == list(range(40))
    el.validate(layout, 384, 4)
    assert all(el.slots_per_shard(layout, layer) == 96 for layer in layout)


def test_loader_fetches_contiguous_experts_for_listed_but_unplaced_layers(monkeypatch):
    """A layout layer tag_target_layers did not place (layout 2's hash-routed
    blocks) loads its experts contiguously, so the fetch plan must read the
    contiguous range for it, not the layout's experts (which would leave slots
    unloaded with no fill check to catch it)."""
    from sglang_tpu.models.deepseek_v41 import expert_layout as el
    from sglang_tpu.models.deepseek_v41.loader import DSV41RunaiModelStreamerLoader

    layout = {3: LAYOUT[3], 4: [[5, 0, 7, 2], [1, 6, 3, 4]]}
    monkeypatch.setattr(el, "active_layout", lambda: layout)
    loader = object.__new__(DSV41RunaiModelStreamerLoader)
    loader._expert_range = (4, 8)
    loader._layout_rank = 1
    loader._placed_layers = frozenset({3})  # layer 4 is listed but not placed
    names = [f"layers.{l}.ffn.experts.{e}.w1.weight" for l in (3, 4) for e in range(8)]
    plan = loader._plan_expert_fetch({n: "s" for n in names})
    assert sorted(plan.local_experts) == sorted(
        [f"layers.3.ffn.experts.{e}.w1.weight" for e in (1, 6, 3, 4)]
        + [f"layers.4.ffn.experts.{e}.w1.weight" for e in range(4, 8)]
    )


def test_local_expert_router_pass_refuses_placed_experts_without_a_router(
    tmp_path, monkeypatch
):
    """A placed FusedMoE the router pass cannot reach (no block.gate beside it)
    would route logical ids over physical slots: refused, not skipped. Off
    layout 2 the pass does nothing."""
    import torch

    import sglang.srt.layers.moe.fused_moe_triton.layer as layer_mod
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    moe_cls = _local_expert_moe_cls()
    monkeypatch.setattr(layer_mod, "FusedMoE", moe_cls)
    path = tmp_path / "local_expert.json"
    path.write_text(
        json.dumps({"experts": 8, "shards": 2, "slots": 4, "layers": {"3": LAYOUT[3]}})
    )
    orphan = moe_cls(3)
    setattr(orphan, el.LAYOUT_RANK_ATTR, 1)
    model = torch.nn.ModuleList([orphan])
    assert el.permute_local_expert_routers(model) == 0  # layout 2 off: nothing to do
    with (
        tpu_envs.SGLANG_TPU_DSV41_LOCAL_EXPERT_MOE.override(True),
        tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LAYOUT.override(str(path)),
    ):
        with pytest.raises(ValueError, match="have no router"):
            el.permute_local_expert_routers(model)


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
