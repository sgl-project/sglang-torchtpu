"""Static EP placement without replicas folded into the router (the gate loads
its rows in physical order and emits physical ids) and routed-experts capture
of folded routers."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

import sglang.srt.models.deepseek_v2 as dv2
from sglang.srt.eplb.expert_location import (
    ExpertLocationMetadata,
    ModelConfigForExpertLocation,
    get_global_expert_location_metadata,
    set_global_expert_location_metadata,
)
from sglang.srt.eplb.expert_location_dispatch import (
    FrozenExpertLocationDispatch,
    router_foldable_placement,
    topk_ids_logical_to_physical,
)
from sglang.srt.layers.moe.topk import TopK, biased_grouped_topk_impl, biased_topk_impl
from sglang.srt.models.glm_loop import alias_module_parameters
from sglang.srt.runtime_context import get_context
from sglang.srt.state_capturer.routed_experts import (
    RoutedExpertsCapturer,
    folded_router_logical_map,
    physical_topk_to_logical,
)
from sglang.test.test_utils import CustomTestCase

E, H, TOP_K, EP_SIZE, TOKENS, LAYERS = 16, 32, 4, 4, 96, 2
NUM_GROUPS, TOPK_GROUPS = 4, 2


def _published(**server_args):
    fields = dict(ep_size=EP_SIZE, moe_a2a_backend="none")
    fields.setdefault("ep_dispatch_algorithm", "dynamic")
    fields.update(server_args)
    return get_context().override_server_args(**fields)


@contextlib.contextmanager
def _placement(rows: torch.Tensor, **server_args):
    """Publish ``rows`` the way --init-expert-location does (init_by_mapping)."""
    previous = get_global_expert_location_metadata()
    model = ModelConfigForExpertLocation(
        num_layers=rows.shape[0], num_logical_experts=E
    )
    with (
        _published(ep_num_redundant_experts=rows.shape[1] - E, **server_args),
        patch.object(
            ModelConfigForExpertLocation, "from_model_config", return_value=model
        ),
    ):
        metadata = ExpertLocationMetadata.init_by_mapping(
            None, physical_to_logical_map=rows, moe_ep_rank=0
        )
        set_global_expert_location_metadata(metadata, allow_overwrite=True)
        try:
            yield metadata
        finally:
            set_global_expert_location_metadata(previous, allow_overwrite=True)


def _random_rows(seed: int, *, redundant: int = 0, keep_groups: bool = False):
    """One random placement per layer; ``keep_groups`` moves whole expert groups
    (and permutes inside them), which grouped top-k tolerates."""
    g = torch.Generator().manual_seed(seed)
    group_size = E // NUM_GROUPS
    rows = []
    for _ in range(LAYERS):
        if keep_groups:
            perm = torch.cat(
                [
                    group * group_size + torch.randperm(group_size, generator=g)
                    for group in torch.randperm(NUM_GROUPS, generator=g).tolist()
                ]
            )
        else:
            perm = torch.randperm(E, generator=g)
        replicas = torch.randint(0, E, (redundant,), generator=g)
        rows.append(torch.cat([perm, replicas]))
    return torch.stack(rows)


def _gate() -> dv2.MoEGate:
    """A real fp32 MoEGate on its plain (non-CUDA, non-AMX) branch."""
    config = SimpleNamespace(
        n_routed_experts=E, hidden_size=H, topk_method="noaux_tc", router_fp32=True
    )
    with (
        patch.object(dv2, "_use_aiter", False),
        patch.object(dv2, "_is_cpu", False),
        patch.object(dv2, "_is_cuda", False),
    ):
        return dv2.MoEGate(config=config, quant_config=None)


def _topk(layer_id: int, num_expert_group: int = 1, topk_group: int = 1) -> TopK:
    ctx = (
        contextlib.nullcontext()
        if get_context().is_config_namespace_published("model")
        else _published()
    )
    with ctx:
        return TopK(
            top_k=TOP_K,
            layer_id=layer_id,
            use_grouped_topk=True,
            num_expert_group=num_expert_group,
            topk_group=topk_group,
            scoring_func="sigmoid",
            correction_bias=torch.zeros(E),
            renormalize=True,
        )


def _moe(layer_id: int, **topk_kwargs):
    return SimpleNamespace(
        is_nextn=False,
        layer_id=layer_id,
        gate=_gate(),
        topk=_topk(layer_id, **topk_kwargs),
        frozen_expert_location_dispatch=None,
    )


def _load(module: nn.Module, checkpoint: dict) -> None:
    """The model loader's generic path: one call per registered Parameter."""
    for name, param in module.named_parameters():
        loader = getattr(param, "weight_loader", dv2.default_weight_loader)
        loader(param, checkpoint[name.rsplit(".", 1)[-1]])


class _ToyMoE:
    """Logical gate, score bias and experts as a checkpoint holds them."""

    def __init__(self, seed: int):
        g = torch.Generator().manual_seed(seed)
        self.checkpoint = {
            "weight": torch.randn(E, H, generator=g) * 0.3,
            "e_score_correction_bias": torch.randn(E, generator=g) * 0.05,
        }
        self.experts = torch.randn(E, H, H, generator=g) * 0.1
        self.x = torch.randn(TOKENS, H, generator=g)

    def output(self, weights, physical_ids, physical_to_logical):
        experts = self.experts[physical_to_logical]  # what FusedMoE loads per slot
        out = torch.zeros_like(self.x)
        for k in range(physical_ids.shape[1]):
            w = experts[physical_ids[:, k].long()]
            out += weights[:, k : k + 1] * torch.einsum("th,thd->td", self.x, w)
        return out


ROUTERS = {
    "biased_topk": lambda x, logits, bias: biased_topk_impl(
        x, logits, bias, topk=TOP_K, renormalize=True
    ),
}


def _grouped_router(x, logits, bias):
    return biased_grouped_topk_impl(
        x,
        logits,
        bias,
        topk=TOP_K,
        renormalize=True,
        num_expert_group=NUM_GROUPS,
        topk_group=TOPK_GROUPS,
    )


def _by_id(weights, ids):
    order = ids.argsort(dim=1)
    return weights.gather(1, order), ids.gather(1, order)


class TestRouterFoldEligibility(CustomTestCase):
    def test_folds_a_permutation_without_replicas(self):
        rows = _random_rows(0)
        with _placement(rows):
            for layer in range(LAYERS):
                for groups in (None, 1):
                    got = router_foldable_placement(layer, num_expert_group=groups)
                    self.assertEqual(got.tolist(), rows[layer].tolist())

    def test_eligibility_check_ignores_the_default_device(self):
        """Models are built under an accelerator default device (TPU), while the
        placement map lives on the host; the check must not mix the two."""
        rows = _random_rows(0)
        with _placement(rows), torch.device("meta"):
            got = router_foldable_placement(0, num_expert_group=1)
        self.assertEqual(got.tolist(), rows[0].tolist())

    def test_no_fold_where_the_router_cannot_absorb_it(self):
        """Replicas need a per-token pick; EPLB rewrites the placement at
        runtime; a2a paths remap on their own; fake / lp pick at dispatch."""
        cases = [
            ("replicas", _random_rows(1, redundant=EP_SIZE), {}),
            ("eplb", _random_rows(1), dict(enable_eplb=True)),
            ("a2a", _random_rows(1), dict(moe_a2a_backend="deepep")),
            ("fake", _random_rows(1), dict(ep_dispatch_algorithm="fake")),
            ("lp", _random_rows(1), dict(ep_dispatch_algorithm="lp")),
            ("no algorithm", _random_rows(1), dict(ep_dispatch_algorithm=None)),
        ]
        for name, rows, server_args in cases:
            with self.subTest(name), _placement(rows, **server_args):
                self.assertIsNone(router_foldable_placement(0, num_expert_group=1))
        with _published():
            self.assertIsNone(router_foldable_placement(0, num_expert_group=1))
        with _placement(_random_rows(1)):
            # A layer past the map (e.g. a draft layer) keeps identity experts.
            self.assertIsNone(router_foldable_placement(LAYERS, num_expert_group=1))

    def test_grouped_router_folds_only_group_preserving_placements(self):
        with _placement(_random_rows(2, keep_groups=True)):
            self.assertIsNotNone(router_foldable_placement(0, num_expert_group=4))
        rows = torch.arange(E).roll(1).repeat(LAYERS, 1)  # expert 15 joins group 0
        with _placement(rows):
            self.assertIsNone(router_foldable_placement(0, num_expert_group=4))
            self.assertIsNotNone(router_foldable_placement(0, num_expert_group=1))


class TestDeepseekMoEPlacementChoice(CustomTestCase):
    def test_fold_loads_the_gate_in_physical_order_and_drops_the_remap(self):
        rows = _random_rows(3)
        moe = _moe(layer_id=1)
        with _placement(rows):
            self.assertIsNone(dv2.DeepseekV2MoE._init_static_expert_placement(moe))
            self.assertIsNone(dv2.DeepseekV2MoE._expert_location_dispatch_info(moe))
        self.assertEqual(
            moe.topk.topk_config.physical_to_logical_map.tolist(), rows[1].tolist()
        )
        toy = _ToyMoE(seed=3)
        _load(moe.gate, toy.checkpoint)
        for name, logical in toy.checkpoint.items():
            torch.testing.assert_close(
                getattr(moe.gate, name).data, logical[rows[1]], rtol=0, atol=0
            )

    def test_replicas_keep_the_frozen_remap(self):
        moe = _moe(layer_id=0)
        with _placement(_random_rows(4, redundant=EP_SIZE)):
            frozen = dv2.DeepseekV2MoE._init_static_expert_placement(moe)
        self.assertIsInstance(frozen, FrozenExpertLocationDispatch)
        self.assertIsNone(moe.topk.topk_config.physical_to_logical_map)
        self.assertFalse(hasattr(moe.gate.weight, "weight_loader"))

    def test_hash_routers_remap_and_nextn_stays_logical(self):
        moe = _moe(layer_id=0)
        moe.topk = SimpleNamespace()  # HashTopK: no TopK config to fold into
        with _placement(_random_rows(5)):
            frozen = dv2.DeepseekV2MoE._init_static_expert_placement(moe)
            self.assertIsInstance(frozen, FrozenExpertLocationDispatch)
            moe.is_nextn = True
            self.assertIsNone(dv2.DeepseekV2MoE._init_static_expert_placement(moe))
        self.assertFalse(hasattr(moe.gate.weight, "weight_loader"))

    def test_no_placement_changes_nothing(self):
        moe = _moe(layer_id=0)
        with _published():
            self.assertIsNone(dv2.DeepseekV2MoE._init_static_expert_placement(moe))
        self.assertIsNone(moe.topk.topk_config.physical_to_logical_map)
        for param in moe.gate.parameters():
            self.assertFalse(hasattr(param, "weight_loader"))


class TestRouterFoldMatchesTheRemap(CustomTestCase):
    """Folded gate + router == logical router + frozen-table remap, token for
    token (ids and weights by id), and the MoE output up to sum order."""

    def _check(self, router, rows, seed, **topk_kwargs):
        toy = _ToyMoE(seed)
        with _placement(rows):
            for layer in range(LAYERS):
                info = FrozenExpertLocationDispatch.for_layer(layer).info()
                moe = _moe(layer, **topk_kwargs)
                self.assertIsNone(dv2.DeepseekV2MoE._init_static_expert_placement(moe))
                _load(moe.gate, toy.checkpoint)

                logits = toy.x @ toy.checkpoint["weight"].t()
                weights, ids = router(
                    toy.x, logits, toy.checkpoint["e_score_correction_bias"]
                )
                remap_ids = topk_ids_logical_to_physical(ids, info)
                fold_weights, fold_ids = router(
                    toy.x, moe.gate(toy.x), moe.gate.e_score_correction_bias
                )

                w_remap, id_remap = _by_id(weights, remap_ids)
                w_fold, id_fold = _by_id(fold_weights, fold_ids)
                self.assertEqual(id_fold.tolist(), id_remap.tolist())
                torch.testing.assert_close(w_fold, w_remap)
                torch.testing.assert_close(
                    toy.output(fold_weights, fold_ids, rows[layer]),
                    toy.output(weights, remap_ids, rows[layer]),
                )

    def test_sigmoid_routers(self):
        for seed, (name, router) in enumerate(ROUTERS.items()):
            with self.subTest(name):
                self._check(router, _random_rows(10 + seed), seed=seed)

    def test_grouped_router_with_a_group_preserving_placement(self):
        self._check(
            _grouped_router,
            _random_rows(20, keep_groups=True),
            seed=20,
            num_expert_group=NUM_GROUPS,
            topk_group=TOPK_GROUPS,
        )

    def test_shared_gate_of_glm_loop_twins_is_permuted_once(self):
        """A later-cycle slot aliases its cycle-0 slot's gate Parameters; the
        loader fills each Parameter once, so the rows are permuted once."""
        rows = _random_rows(30)
        toy = _ToyMoE(seed=30)
        source, twin = _moe(layer_id=0), _moe(layer_id=1)
        rows[1] = rows[0]  # the glm_loop alias check enforces equal rows
        with _placement(rows):
            for moe in (source, twin):
                dv2.DeepseekV2MoE._init_static_expert_placement(moe)
        alias_module_parameters(twin.gate, source.gate)
        _load(nn.ModuleList([source.gate, twin.gate]), toy.checkpoint)
        self.assertIs(twin.gate.weight, source.gate.weight)
        torch.testing.assert_close(
            twin.gate.weight.data, toy.checkpoint["weight"][rows[0]], rtol=0, atol=0
        )


class TestRoutedExpertsCaptureOfFoldedRouters(CustomTestCase):
    def _model(self):
        topks = nn.ModuleList([_topk(layer_id) for layer_id in range(3)])
        topks[1].topk_config.physical_to_logical_map = torch.arange(E).flip(0)
        # Draft routers never capture, folded or not.
        topks[2].topk_config.physical_to_logical_map = torch.arange(E).roll(1)
        topks[2].topk_config.allow_routed_experts_capture = False
        return topks

    def test_capture_reports_logical_ids(self):
        table = folded_router_logical_map(self._model(), num_layers=3)
        self.assertEqual(table.tolist()[1], list(range(E))[::-1])
        self.assertEqual(table.tolist()[2], list(range(E)))

        topk = torch.tensor([[[1, 2], [0, 15], [4, -1]]], dtype=torch.int32)
        logical = physical_topk_to_logical(topk, table)
        self.assertEqual(logical.dtype, torch.int32)
        self.assertEqual(logical.tolist(), [[[1, 2], [15, 0], [4, -1]]])

        capturer = object.__new__(RoutedExpertsCapturer)
        capturer.host_cache = SimpleNamespace(buffer=topk.repeat(3, 1, 1))
        capturer.physical_to_logical = table
        pool = SimpleNamespace(req_to_token=torch.tensor([[0, 1, 2]]))
        got = capturer.get_topk(req_pool_idx=0, seqlen=3, req_to_token_pool=pool)
        self.assertEqual(got.tolist(), [logical[0].tolist()] * 2)

    def test_no_folded_router_no_table(self):
        topks = nn.ModuleList([_topk(0), _topk(1)])
        self.assertIsNone(folded_router_logical_map(topks, num_layers=2))


if __name__ == "__main__":
    unittest.main()
