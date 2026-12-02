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
    "name",
    ["dsv41_flash_dp8_agentx_c32_visit.json", "dsv41_flash_dp8_agentx_c128_visit.json"],
)
def test_packaged_layouts_are_valid(name):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    with (
        tpu_envs.SGLANG_TPU_DSV41_FUSED_EP.override(True),
        tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LAYOUT.override(name),
    ):
        assert el.layout_path() == str(el.PACKAGED_DIR / name)
        layout = el.active_layout()
    assert sorted(layout) == list(range(40))
    el.validate(layout, 384, 8)


def test_packaged_replica_layout_is_valid():
    """The c256 replica layout keeps the c128 visit file as its homes."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP.override(True):
        with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LAYOUT.override(
            "dsv41_flash_dp8_agentx_c256_r2.json"
        ):
            replica = el.active_layout()
        with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_LAYOUT.override(
            "dsv41_flash_dp8_agentx_c128_visit.json"
        ):
            homes = el.active_layout()
    el.validate(replica, 384, 8)
    assert all(el.slots_per_shard(replica, layer) == 50 for layer in replica)
    for layer, shards in replica.items():
        assert [s[:48] for s in shards] == homes[layer]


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


# Replica layout: 8 experts, 2 shards of 4 homes + 1 spare each. Rank 0 also
# holds expert 6, rank 1 also expert 5.
REPLICA = {3: [[5, 0, 7, 2, 6], [1, 6, 3, 4, 5]]}


def test_replica_layout_validates_and_its_tables():
    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    el.validate(REPLICA, 8, 2)
    assert el.slots_per_shard(REPLICA, 3) == 5 and el.max_copies(REPLICA) == 2
    table = el.expert_slot_table(REPLICA, 3, 8).tolist()
    # Physical slot r * 5 + j; home first, then the replica, -1 past the copies.
    assert table == [
        [1, -1],
        [5, -1],
        [3, -1],
        [7, -1],
        [8, -1],
        [0, 9],
        [6, 4],
        [2, -1],
    ]
    home = el.expert_slot_table(REPLICA, 3, 8, home_only=True).tolist()
    assert [row[0] for row in home] == [row[0] for row in table]
    assert all(row[1] == -1 for row in home)
    with pytest.raises(ValueError, match="lists an expert twice"):
        el.validate({3: [[5, 0, 7, 2, 0], [1, 6, 3, 4, 5]]}, 8, 2)
    with pytest.raises(ValueError, match="not a permutation"):
        el.validate({3: [[5, 0, 7, 6, 2], [1, 6, 3, 4, 5]]}, 8, 2)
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
    from sglang_tpu.models.deepseek_v41 import expert_layout as el
    from sglang_tpu.moe.pallas.fused_moe_v2.layer import _to_slots

    table = jax.numpy.asarray(el.expert_slot_table(REPLICA, 3, 8).numpy())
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


class _FakeMoE:
    """The FusedMoE surface grow_local_experts touches."""

    def __init__(self, n):
        import torch

        self.num_local_experts = n
        self._num_local_routed = n
        self.moe_runner_config = SimpleNamespace(num_local_experts=n)
        self.w13_weight = torch.nn.Parameter(torch.zeros(n, 6, 4), requires_grad=False)
        self.w2_weight = torch.nn.Parameter(torch.zeros(n, 4, 3), requires_grad=False)
        self.w13_weight_scale = torch.ones(n, 2)
        self.other = torch.ones(7)

    def named_per_expert_tensors(self, n):
        return [
            (k, v)
            for k, v in (
                ("w13_weight_scale", self.w13_weight_scale),
                ("other", self.other),
            )
            if v.shape[0] == n
        ]

    def replace_expert_tensor(self, name, tensor):
        cur = getattr(self, name)
        if hasattr(cur, "data") and isinstance(cur, __import__("torch").nn.Parameter):
            cur.data = tensor
        else:
            setattr(self, name, tensor)


def test_grow_keeps_created_rows_and_dispatcher_counts():
    """New slots start as copies of row 0 as the quant method created it (its
    padding pre-fills survive), and the dispatcher's counts follow."""
    import torch

    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    m = _FakeMoE(4)
    m.w13_weight_scale = torch.arange(8.0).reshape(4, 2)
    m.dispatcher = SimpleNamespace(num_local_experts=4, num_local_routed_experts=4)
    el.grow_local_experts(m, 6)
    assert m.w13_weight_scale[:4].tolist() == torch.arange(8.0).reshape(4, 2).tolist()
    assert m.w13_weight_scale[4:].tolist() == [[0.0, 1.0], [0.0, 1.0]]
    assert m.dispatcher.num_local_experts == m.dispatcher.num_local_routed_experts == 6


def test_unfilled_names_every_tensor_with_a_missing_slot():
    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    moe = SimpleNamespace()
    setattr(moe, el.FILLED_ATTR, {})
    assert set(el.unfilled(moe, 2)) == {"w13_weight", "w2_weight"}
    full = {0: 2, 1: 2}
    # A scale seen on one slot only, and a grown scale never written at all.
    setattr(
        moe,
        el.FILLED_ATTR,
        {"w13_weight": full, "w2_weight": {0: 1, 1: 1}, "w2_weight_scale": {0: 1}},
    )
    setattr(moe, el.EXPECTED_ATTR, frozenset({"w13_weight", "w13_weight_scale"}))
    assert set(el.unfilled(moe, 2)) == {"w2_weight_scale", "w13_weight_scale"}
    # One w13 half missing on slot 1: its write count differs from slot 0's.
    setattr(
        moe, el.FILLED_ATTR, {"w13_weight": {0: 2, 1: 1}, "w2_weight": {0: 1, 1: 1}}
    )
    setattr(moe, el.EXPECTED_ATTR, frozenset())
    assert set(el.unfilled(moe, 2)) == {"w13_weight"}


def test_replica_widths_must_agree_across_layers():
    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    mixed = {3: REPLICA[3], 4: [[5, 0, 7, 2], [1, 6, 3, 4]]}
    with pytest.raises(ValueError, match="differ in length across layers"):
        el.validate(mixed, 8, 2)


def test_only_grown_parameters_are_expected_writes(monkeypatch):
    """A grown buffer (not checkpoint-backed) must not be required as a load."""
    import torch

    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    class Moe(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.layer_id, self.moe_ep_size, self.moe_ep_rank = 3, 2, 0
            self.num_experts, self.num_fused_shared_experts = 8, 0
            self.num_local_experts = self._num_local_routed = 4
            self.moe_runner_config = SimpleNamespace(num_local_experts=4)
            self.w13_weight = torch.nn.Parameter(torch.zeros(4, 2), requires_grad=False)
            self.w2_weight = torch.nn.Parameter(torch.zeros(4, 2), requires_grad=False)
            self.w2_weight_scale = torch.nn.Parameter(
                torch.ones(4, 1), requires_grad=False
            )
            self.register_buffer("aux", torch.ones(4, 3))

        def named_per_expert_tensors(self, n):
            return [(k, getattr(self, k)) for k in ("w2_weight_scale", "aux")]

        def replace_expert_tensor(self, name, tensor):
            if name in self._parameters:
                self._parameters[name].data = tensor
            else:
                setattr(self, name, tensor)

    import sglang.srt.layers.moe.fused_moe_triton.layer as layer_mod

    monkeypatch.setattr(layer_mod, "FusedMoE", Moe)
    m = Moe()
    with __import__(
        "sglang_tpu.envs", fromlist=["envs"]
    ).envs.SGLANG_TPU_DSV41_FUSED_EP_LAYOUT_ROUTING.override("slot"):
        assert el.tag_target_layers(torch.nn.ModuleList([m]), REPLICA) == 1
    assert getattr(m, el.EXPECTED_ATTR) == {
        "w13_weight",
        "w2_weight",
        "w2_weight_scale",
    }
    assert tuple(m.aux.shape) == (5, 3)


def test_grow_local_experts_resizes_every_per_expert_tensor():
    from sglang_tpu.models.deepseek_v41 import expert_layout as el

    m = _FakeMoE(4)
    w13 = m.w13_weight
    el.grow_local_experts(m, 5)
    assert m.w13_weight is w13  # same Parameter, so its loader attributes stay
    assert tuple(m.w13_weight.shape) == (5, 6, 4)
    assert tuple(m.w2_weight.shape) == (5, 4, 3)
    assert tuple(m.w13_weight_scale.shape) == (5, 2)
    assert tuple(m.other.shape) == (7,)
    assert m.num_local_experts == m._num_local_routed == 5
    assert m.moe_runner_config.num_local_experts == 5
    with pytest.raises(ValueError, match="slots <"):
        el.grow_local_experts(_FakeMoE(4), 3)


def test_replica_table_by_rows(monkeypatch):
    """Push buckets at or above REPLICA_MIN_ROWS take the replica table, smaller
    ones the home table; a permutation layout has one table."""
    import torch

    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import expert_layout as el
    from sglang_tpu.models.deepseek_v41 import fused_ep_op as op

    experts = torch.nn.Module()
    experts.register_buffer(op.EXPERT_SLOT, el.expert_slot_table(REPLICA, 3, 8))
    experts.register_buffer(
        op.EXPERT_SLOT_HOME, el.expert_slot_table(REPLICA, 3, 8, home_only=True)
    )
    moe = SimpleNamespace(experts=experts)
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_REPLICA_MIN_ROWS.override(1024):
        assert op._slot_table_name(moe, 2048) == op.EXPERT_SLOT
        assert op._slot_table_name(moe, 1024) == op.EXPERT_SLOT
        assert op._slot_table_name(moe, 96) == op.EXPERT_SLOT_HOME
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_REPLICA_MIN_ROWS.override(0):
        assert op._slot_table_name(moe, 2048) == op.EXPERT_SLOT_HOME
    for rows in (16, 32, 64, 96):  # every served decode / verify bucket
        assert op._slot_table_name(moe, rows) == op.EXPERT_SLOT_HOME
    with tpu_envs.SGLANG_TPU_DSV41_FUSED_EP_REPLICA_MIN_ROWS.override(96):
        with pytest.raises(ValueError, match="decode buckets"):
            op._log_replica_layer(3, 4)
    perm = torch.nn.Module()
    perm.register_buffer(op.EXPERT_SLOT, el.expert_slot_table(LAYOUT, 3, 8))
    assert op._slot_table_name(SimpleNamespace(experts=perm), 16) == op.EXPERT_SLOT


if __name__ == "__main__":
    import sys

    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
