# SPDX-License-Identifier: Apache-2.0
"""CPU checks for static expert placement under SGLang's expert location metadata.

The generic parts: the fused EP admission flag, the ``expert_slot`` table cut from
the metadata, the per-layer EP-local checkpoint reads and the V4.1 layer naming
rule they use. The op itself is covered by test_dsv41_fused_ep_expert_location.py.
"""

import contextlib
import inspect
import random
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from dsv41_fused_ep_reference import expert_location_metadata

from sglang.srt.layers.moe.fused_moe_triton.layer import FusedMoE
from sglang.srt.model_loader.loader import RunaiModelStreamerLoader
from sglang.test.ci.ci_register import register_cpu_ci
from sglang_tpu import ep_local_expert_reader as reader
from sglang_tpu import ep_weight_shard as shard
from sglang_tpu.hooks import expert_distribution as distribution_hook
from sglang_tpu.hooks import expert_location as location_hook
from sglang_tpu.models.deepseek_v41 import loader as dsv41_loader
from sglang_tpu.moe import fused_ep

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# EP 2, four logical experts: rank 0 holds slots 0-1, rank 1 slots 2-3.
PERMUTATION = [[2, 0, 1, 3]]
# EP 2, six slots per layer: three per rank, one replica each.
REPLICAS = [[0, 1, 2, 2, 3, 0], [0, 1, 2, 3, 0, 1]]
# EP 4 on 2 nodes: with a deepep backend, rank 1 narrows its candidates.
NARROWED = [[0, 0, 1, 2, 3, 0, 1, 3]]


_metadata = expert_location_metadata


# --------------------------------------------------------------------------- #
# Admission.
# --------------------------------------------------------------------------- #
def _admission_args(**moe_args):
    values = dict(
        enable_eplb=False,
        ep_dispatch_algorithm=None,
        ep_num_redundant_experts=0,
        expert_distribution_recorder_mode=None,
        expert_distribution_recorder_buffer_size=1000,
        init_expert_location="trivial",
    )
    values.update(moe_args)
    parallel = SimpleNamespace(
        world_group=SimpleNamespace(world_size=8),
        moe_ep_size=8,
        attn_tp_size=1,
        attn_dp_size=8,
        pp_size=1,
        attn_cp_size=1,
    )
    exec_ctx = SimpleNamespace(
        moe=SimpleNamespace(**values),
        features=SimpleNamespace(
            enable_return_routed_experts=False,
            enable_decoder_swa_bounded_replay=False,
        ),
    )
    return parallel, exec_ctx, SimpleNamespace(is_none=lambda: True)


def test_default_admission_is_unchanged():
    assert fused_ep.unmet_global_requirements(*_admission_args()) == []


@pytest.mark.parametrize("require_trivial", [True, False])
def test_runtime_eplb_is_always_refused(require_trivial):
    unmet = fused_ep.unmet_global_requirements(
        *_admission_args(enable_eplb=True),
        require_trivial_expert_location=require_trivial,
    )
    assert unmet == ["EPLB off"]


@pytest.mark.parametrize("require_trivial", [True, False])
def test_fake_dispatch_is_always_refused(require_trivial):
    """``fake`` randomizes the logits in the layer's TopK, which a fused layer
    never runs; ``dynamic`` (resolved for a static location) is served."""

    def unmet(algorithm):
        return fused_ep.unmet_global_requirements(
            *_admission_args(ep_dispatch_algorithm=algorithm),
            require_trivial_expert_location=require_trivial,
        )

    (refusal,) = unmet("fake")
    assert refusal.startswith("--ep-dispatch-algorithm other than fake")
    assert unmet("dynamic") == []


def test_static_location_needs_the_flag():
    args = _admission_args(ep_num_redundant_experts=2, init_expert_location="/x.json")
    assert fused_ep.unmet_global_requirements(*args) == [
        "no redundant experts",
        "--init-expert-location trivial (experts in logical order)",
    ]
    assert (
        fused_ep.unmet_global_requirements(*args, require_trivial_expert_location=False)
        == []
    )


def test_recorder_mode_needs_the_flag():
    args = _admission_args(expert_distribution_recorder_mode="stat")
    (unmet,) = fused_ep.unmet_global_requirements(*args)
    assert unmet.startswith("--expert-distribution-recorder-mode unset")
    assert fused_ep.unmet_global_requirements(*args, records_expert_load=True) == []


@pytest.mark.parametrize(
    "moe_args, prefix",
    [
        *[
            (
                {"expert_distribution_recorder_mode": mode},
                "--expert-distribution-recorder-mode stat or unset",
            )
            for mode in ("stat_approx", "per_pass", "per_token")
        ],
        (
            {
                "expert_distribution_recorder_mode": "stat",
                "expert_distribution_recorder_buffer_size": -1,
            },
            "--expert-distribution-recorder-buffer-size not negative",
        ),
    ],
)
def test_recording_load_refuses_other_modes_and_the_unbounded_buffer(moe_args, prefix):
    args = _admission_args(**moe_args)
    (unmet,) = fused_ep.unmet_global_requirements(*args, records_expert_load=True)
    assert unmet.startswith(prefix)


def test_routed_experts_capture_is_refused_even_when_recording_load():
    parallel, exec_ctx, a2a = _admission_args(expert_distribution_recorder_mode="stat")
    exec_ctx.features.enable_return_routed_experts = True
    (unmet,) = fused_ep.unmet_global_requirements(
        parallel, exec_ctx, a2a, records_expert_load=True
    )
    assert unmet.startswith("--enable-return-routed-experts off")


# --------------------------------------------------------------------------- #
# Expert distribution recorder callback.
# --------------------------------------------------------------------------- #
LOAD = torch.tensor([5, 0, 3, 7, 1, 2], dtype=torch.int32)  # EP 2: three slots each


def _recorder(recording):
    """SGLang's recorder over one ``stat`` gatherer with a ``[5 layers, 6
    slots]`` counter, built without a server as
    ``test_expert_distribution_disabled_pass.py`` builds it. Returns the
    recorder and the counter."""
    from sglang.srt.eplb import expert_distribution
    from sglang.srt.utils import Withable

    gatherer_cls = expert_distribution._SelectExpertsSinglePassGatherer
    recorder_cls = expert_distribution._ExpertDistributionRecorderReal
    gatherer = gatherer_cls.__new__(gatherer_cls)
    gatherer._data = torch.zeros(5, 6, dtype=torch.int32)
    recorder = recorder_cls.__new__(recorder_cls)
    recorder._recording = recording
    recorder._disable_all = False
    recorder._record_current_pass = True
    recorder._single_pass_gatherers = {
        expert_distribution._SINGLE_PASS_GATHERER_KEY_PRIMARY: gatherer
    }
    recorder._current_layer_idx = Withable()
    return recorder, gatherer._data


def _calls(recorder, ep_rank, times, disabled=False):
    """Build layer 3's callback on ``ep_rank`` and call it ``times`` times,
    inside a region the recorder disables when ``disabled``."""
    region = recorder.disable_this_region() if disabled else contextlib.nullcontext()
    with (
        patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(moe_ep_rank=ep_rank, moe_ep_size=2),
        ),
        patch(
            "sglang.srt.eplb.expert_distribution.get_global_expert_distribution_recorder",
            return_value=recorder,
        ),
        region,
    ):
        callback = fused_ep.expert_load_recorder(3)
        for _ in range(times):
            callback(LOAD)


@pytest.mark.parametrize("recording, disabled", [(False, False), (True, True)])
def test_recorder_callback_adds_nothing_unless_the_recorder_takes_counts(
    recording, disabled
):
    recorder, counts = _recorder(recording)
    _calls(recorder, 0, 1, disabled=disabled)
    assert not counts.any()


@pytest.mark.parametrize("ep_rank", [0, 1])
def test_recorder_callback_adds_this_ranks_slice_of_its_layer(ep_rank):
    recorder, counts = _recorder(recording=True)
    _calls(recorder, ep_rank, 2)
    want = torch.zeros(5, 6, dtype=torch.int32)
    want[3, ep_rank * 3 : (ep_rank + 1) * 3] = 2 * LOAD.reshape(2, -1)[ep_rank]
    assert torch.equal(counts, want)


# --------------------------------------------------------------------------- #
# expert_slot table.
# --------------------------------------------------------------------------- #
def test_permutation_table():
    metadata = _metadata(PERMUTATION)
    assert fused_ep.expert_slot_replicas(metadata) == 1
    table = fused_ep.expert_slot_table(metadata, 0, 1)
    assert table.dtype == torch.int32
    assert table.tolist() == [[1], [2], [0], [3]]


def test_replica_table_lists_every_slot_then_padding():
    metadata = _metadata(REPLICAS)
    assert fused_ep.expert_slot_replicas(metadata) == 2
    assert fused_ep.expert_slot_table(metadata, 0, 2).tolist() == [
        [0, 5],
        [1, -1],
        [2, 3],
        [4, -1],
    ]
    assert fused_ep.expert_slot_table(metadata, 1, 2).tolist() == [
        [0, 4],
        [1, 5],
        [2, -1],
        [3, -1],
    ]
    # A wider shared table only adds padding.
    assert fused_ep.expert_slot_table(metadata, 1, 3)[:, 2].tolist() == [-1] * 4


def test_table_slots_are_the_slots_the_loader_fills():
    rng = random.Random(0)
    layout = []
    for _ in range(3):
        row = list(range(8)) + [rng.randrange(8) for _ in range(8)]
        rng.shuffle(row)
        layout.append(row)
    metadata = _metadata(layout, ep_size=4)
    replicas = fused_ep.expert_slot_replicas(metadata)
    for layer in range(3):
        table = fused_ep.expert_slot_table(metadata, layer, replicas)
        for expert in range(8):
            assert [s for s in table[expert].tolist() if s >= 0] == (
                metadata.logical_to_all_physical(layer, expert)
            )


def test_table_refuses_an_expert_without_a_slot():
    metadata = _metadata([[0, 0, 1, 3]])
    with pytest.raises(ValueError, match=r"layer 0.*1 logical experts have no slot"):
        fused_ep.expert_slot_table(metadata, 0, 2)


def test_table_refuses_too_narrow_replicas():
    with pytest.raises(ValueError, match="more than 1"):
        fused_ep.expert_slot_table(_metadata(REPLICAS), 0, 1)


def test_table_refuses_a_per_rank_narrowed_table():
    metadata = _metadata(NARROWED, ep_size=4, nnodes=2, rank=1, a2a="deepep")
    with pytest.raises(ValueError, match="expected 8"):
        fused_ep.expert_slot_table(metadata, 0, 3)


def test_table_refuses_a_slot_after_the_padding():
    metadata = _metadata(REPLICAS)
    metadata.logical_to_all_physical_map_cpu[0, 0, 0] = -1
    with pytest.raises(ValueError, match="follows the -1 padding"):
        fused_ep.expert_slot_table(metadata, 0, 2)


def test_table_refuses_a_slot_the_loader_fills_with_another_expert():
    # A negative id in the file: the loader leaves slot 3 empty, but SGLang's
    # table lists it under the last expert.
    metadata = _metadata([[0, 1, 2, -1]])
    with pytest.raises(ValueError, match="holds another expert"):
        fused_ep.expert_slot_table(metadata, 0, 2)


# --------------------------------------------------------------------------- #
# Per-layer EP-local reads.
# --------------------------------------------------------------------------- #
def _fused_moe(layer_id, *, uses_location=True, ep_size=2, rank=1, local=3, total=6):
    layer = FusedMoE.__new__(FusedMoE)
    torch.nn.Module.__init__(layer)
    layer.moe_ep_size = ep_size
    layer._expert_storage_rank = rank
    layer._num_local_routed = local
    layer._num_global_routed = total
    layer._has_fused_shared = False
    layer.uses_expert_location = uses_location
    layer.layer_id = layer_id
    return layer


def _model(layers, opted_in=True):
    model = torch.nn.Module()
    model.layers = torch.nn.ModuleList(layers)
    model.supports_tpu_ep_local_expert_reads = opted_in
    return model


@contextlib.contextmanager
def _published(metadata):
    with (
        patch.object(reader, "_is_tpu", True),
        patch(
            "sglang.srt.eplb.expert_location.get_global_expert_location_metadata",
            return_value=metadata,
        ),
        patch(
            "sglang.srt.runtime_context.get_exec",
            return_value=SimpleNamespace(moe=SimpleNamespace(ep_join_mode="none")),
        ),
    ):
        yield


@pytest.mark.parametrize(
    ("rank", "want"),
    [
        (0, {0: {0, 1, 2}, 1: {0, 1, 2}}),
        (1, {0: {2, 3, 0}, 1: {3, 0, 1}}),
    ],
)
def test_experts_by_layer_are_the_ranks_slots(rank, want):
    layers = [_fused_moe(0, rank=rank), _fused_moe(1, rank=rank)]
    with _published(_metadata(REPLICAS)):
        got = reader.tpu_local_routed_experts_by_layer(_model(layers))
    assert got == {layer: frozenset(experts) for layer, experts in want.items()}


@pytest.mark.parametrize(
    "case", ["no_metadata", "not_opted_in", "layer_without_location", "layer_beyond"]
)
def test_experts_by_layer_falls_back_to_none(case):
    layers = {
        "layer_without_location": [_fused_moe(0), _fused_moe(1, uses_location=False)],
        "layer_beyond": [_fused_moe(0), _fused_moe(2)],
    }.get(case, [_fused_moe(0), _fused_moe(1)])
    metadata = None if case == "no_metadata" else _metadata(REPLICAS)
    with _published(metadata), patch.object(reader, "log_info_on_rank0"):
        assert (
            reader.tpu_local_routed_experts_by_layer(
                _model(layers, opted_in=case != "not_opted_in")
            )
            is None
        )


def test_range_is_still_refused_under_metadata():
    with (
        _published(_metadata(REPLICAS)),
        patch.object(reader, "log_info_on_rank0") as log,
    ):
        assert reader.tpu_local_routed_expert_range(_model([_fused_moe(0)])) is None
    assert "expert location metadata" in log.call_args.args[1]


# --------------------------------------------------------------------------- #
# V4.1 naming and the fetch plan.
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("prefix", "layer"),
    [
        ("layers.3.ffn", 3),
        ("model.layers.12.mlp", 12),
        ("mtp.0.ffn", None),
        ("mtp.layers.1.ffn", None),
        ("embed", None),
    ],
)
def test_v41_layer_naming_rule(prefix, layer):
    assert dsv41_loader.routed_expert_layer(prefix) == layer
    # A plain function stored on the class would bind to the loader instance.
    loader = dsv41_loader.DSV41RunaiModelStreamerLoader.__new__(
        dsv41_loader.DSV41RunaiModelStreamerLoader
    )
    assert loader._expert_layer_id(prefix) == layer


def _names():
    names = {
        "embed.weight",
        "layers.0.ffn.gate.weight",
        "mtp.0.ffn.experts.1.w1.weight",
    }
    for layer in (0, 1):
        for expert in range(4):
            for tensor in ("w1.weight", "w1.scale"):
                names.add(f"layers.{layer}.ffn.experts.{expert}.{tensor}")
    return names


LAYER_EXPERTS = {0: frozenset({2, 3, 0}), 1: frozenset({3, 0, 1})}


def _plan(names, layer_of=dsv41_loader.routed_expert_layer):
    return shard.plan_expert_fetch(
        names, None, layer_experts=LAYER_EXPERTS, layer_of=layer_of
    )


def test_plan_keeps_each_layers_own_experts():
    names = _names()
    plan = _plan(names)
    skipped = {
        f"layers.{layer}.ffn.experts.{expert}.{tensor}"
        for layer, expert in ((0, 1), (1, 2))
        for tensor in ("w1.weight", "w1.scale")
    }
    assert plan.skipped == skipped
    assert plan.kept == names - skipped
    # The MTP expert has no target layer: kept, not counted as local.
    assert "mtp.0.ffn.experts.1.w1.weight" in plan.kept - plan.local_experts
    assert len(plan.local_experts) == 2 * 3 * 2
    assert all(n.startswith("layers.") for n in plan.local_experts)


def test_plan_refuses_a_pair_without_a_tensor():
    names = {n for n in _names() if not n.startswith("layers.1.ffn.experts.3.")}
    with pytest.raises(ValueError, match=r"\(1, 3\).*SGLANG_TPU_DISABLE_EP_LOCAL"):
        _plan(names)


def test_plan_refuses_a_naming_rule_that_finds_no_layer():
    with pytest.raises(ValueError, match="no routed-expert tensor"):
        _plan(_names(), layer_of=lambda prefix: None)


def test_plan_without_layers_is_the_range_plan():
    plan = shard.plan_expert_fetch(_names(), (0, 2))
    assert "layers.0.ffn.experts.3.w1.weight" in plan.skipped
    assert "layers.1.ffn.experts.1.w1.scale" in plan.local_experts


# --------------------------------------------------------------------------- #
# The Run:AI loader picks the per-layer sets.
# --------------------------------------------------------------------------- #
def _loader(cls):
    with patch.object(
        RunaiModelStreamerLoader,
        "__init__",
        lambda self, load_config: setattr(self, "load_config", load_config),
    ):
        return cls(SimpleNamespace(draft_model_idx=None))


def _run_get_all_weights(loader, *, location):
    """``_get_all_weights`` with or without published expert location."""
    model_config = SimpleNamespace(is_draft_model=False)
    with (
        patch.object(shard, "_has_expert_location", return_value=location),
        patch.object(
            shard, "tpu_local_routed_experts_by_layer", return_value=LAYER_EXPERTS
        ),
        patch.object(shard, "tpu_local_routed_expert_range", return_value=(2, 4)),
        patch.object(
            RunaiModelStreamerLoader, "_get_all_weights", return_value=iter(())
        ),
    ):
        list(loader._get_all_weights(model_config, object()))


def test_loader_with_a_naming_rule_reads_by_layer_under_expert_location():
    loader = _loader(dsv41_loader.DSV41RunaiModelStreamerLoader)
    _run_get_all_weights(loader, location=True)
    assert loader._layer_experts == LAYER_EXPERTS
    assert loader._expert_range is None


def test_loader_without_expert_location_keeps_the_range():
    loader = _loader(dsv41_loader.DSV41RunaiModelStreamerLoader)
    _run_get_all_weights(loader, location=False)
    assert loader._layer_experts is None
    assert loader._expert_range == (2, 4)


def test_loader_without_a_naming_rule_keeps_the_range():
    loader = _loader(shard.EPLocalRunaiModelStreamerLoader)
    _run_get_all_weights(loader, location=True)
    assert loader._layer_experts is None
    assert loader._expert_range == (2, 4)


@pytest.mark.parametrize("by_layer", [False, True])
def test_log_plan_reads_in_both_modes(by_layer):
    loader = _loader(shard.EPLocalRunaiModelStreamerLoader)
    loader._expert_range = (2, 4)
    loader._layer_experts = LAYER_EXPERTS if by_layer else None
    plan = shard.plan_expert_fetch([], None)
    with patch.object(shard, "logger") as logger:
        loader._log_plan(plan=plan, streamed=frozenset(), num_files=1)
    scope = logger.info.call_args.args[-2]
    assert ("each layer" in scope) == by_layer
    assert ("(2, 4)" in scope) == (not by_layer)


# --------------------------------------------------------------------------- #
# The start-up hook builds the lookup table from a host copy of the placement.
# --------------------------------------------------------------------------- #
_TABLE_HOOK = location_hook.compute_logical_to_all_physical_map_on_host
_TABLE_TARGET = "sglang.srt.eplb.expert_location._compute_logical_to_all_physical_map"


class _OnDevice:
    """A placement on a device, as far as the hook looks at it."""

    device = torch.device("cpu")

    def __init__(self, host):
        self.host = host

    def cpu(self):
        return self.host


@pytest.mark.parametrize("as_keyword", [True, False])
def test_hook_hands_core_a_host_copy(as_keyword):
    host, calls = torch.tensor([[1, 0, 0, 1]]), []
    rest = dict(num_logical_experts=2, ep_size=2, moe_ep_rank=0)

    def original(physical_to_logical_map, **kwargs):
        calls.append((physical_to_logical_map, kwargs))
        return torch.tensor([[[1, 2], [0, 3]]])

    if as_keyword:
        table = _TABLE_HOOK(original, physical_to_logical_map=_OnDevice(host), **rest)
    else:
        table = _TABLE_HOOK(original, _OnDevice(host), **rest)
    assert len(calls) == 1 and calls[0][0] is host and calls[0][1] == rest
    assert table.tolist() == [[[1, 2], [0, 3]]]


def test_hook_returns_cores_table():
    from sglang.srt.eplb import expert_location
    from sglang.srt.runtime_context import get_context

    placement = torch.tensor(REPLICAS)
    rest = dict(num_logical_experts=4, ep_size=2, moe_ep_rank=0)
    core = expert_location._compute_logical_to_all_physical_map
    with get_context().override_server_args(
        ep_size=2,
        nnodes=1,
        moe_a2a_backend="none",
        ep_join_mode=None,
        ep_dispatch_algorithm="dynamic",
    ):
        want = core(physical_to_logical_map=placement, **rest)
        got = _TABLE_HOOK(core, physical_to_logical_map=_OnDevice(placement), **rest)
    assert torch.equal(got, want)


def test_hook_is_registered_around_the_core_function():
    from sglang.srt.eplb import expert_location
    from sglang.srt.plugins.hook_registry import HookType
    from sglang_tpu.hooks import HOOKS

    assert callable(getattr(expert_location, _TABLE_TARGET.rsplit(".", 1)[1]))
    entries = [(hook, kind) for target, hook, kind in HOOKS if target == _TABLE_TARGET]
    assert entries == [(_TABLE_HOOK, HookType.AROUND)]


# --------------------------------------------------------------------------- #
# The recorder hooks keep core off the two functions torch.tpu does not have,
# and off a write TorchTPU compiles once per index.
# --------------------------------------------------------------------------- #
_RECORDER = "sglang.srt.eplb.expert_distribution."


@pytest.mark.parametrize(
    "recording, disabled, want",
    [(False, False, False), (True, False, True), (True, True, False)],
)
def test_recorder_hook_is_off_unless_recording(recording, disabled, want):
    from sglang.srt.eplb.expert_distribution import _ExpertDistributionRecorderReal

    recorder = SimpleNamespace(
        recording=recording,
        _recording=recording,
        _disable_all=disabled,
        _record_current_pass=True,
    )
    core_hook_enabled = _ExpertDistributionRecorderReal._hook_enabled
    # Core must not get as far as asking the device module.
    with patch("torch.get_device_module", side_effect=AssertionError):
        got = distribution_hook.hook_enabled_only_while_recording(
            core_hook_enabled, recorder
        )
    assert got is want


def test_dump_hook_skips_the_device_cache_release():
    from sglang.srt.eplb.expert_distribution import _StatAccumulator

    # The flag the hook clears is the one core checks before empty_cache().
    assert "if self._first_dump:" in inspect.getsource(_StatAccumulator.dump)
    accumulator, seen = SimpleNamespace(_first_dump=True), []

    def original(self, output_mode):
        seen.append((self._first_dump, output_mode))
        return "dumped"

    hook = distribution_hook.dump_without_device_cache_release
    assert hook(original, accumulator, output_mode="file") == "dumped"
    assert seen == [(False, "file")]


@pytest.mark.parametrize("size", [1, 3])
def test_append_hook_writes_what_core_writes(size):
    from sglang.srt.eplb.expert_distribution import _CircularBuffer

    # The write the hook stands in for.
    assert "self._buffer[self._curr_index] = value" in inspect.getsource(
        _CircularBuffer.append
    )
    core = _CircularBuffer((2, 4), size, dtype=torch.int32, device="cpu")
    hooked = _CircularBuffer((2, 4), size, dtype=torch.int32, device="cpu")
    # More passes than rows, so the index wraps.
    for step in range(2 * size + 1):
        value = torch.arange(8, dtype=torch.int32).reshape(2, 4) + step
        core.append(value)
        distribution_hook.append_at_a_device_index(
            _CircularBuffer.append, hooked, value
        )
        assert hooked._curr_index == core._curr_index
        assert torch.equal(hooked.get_all(), core.get_all())


@pytest.mark.parametrize("requested", [False, True])
def test_recorder_hooks_are_registered_with_fused_ep_only(requested):
    from sglang.srt.eplb import expert_distribution
    from sglang.srt.plugins.hook_registry import HookType

    with patch.object(fused_ep, "is_fused_ep_requested", return_value=requested):
        specs = distribution_hook.hook_specs()
    want = [
        ("_ExpertDistributionRecorderReal", "_hook_enabled"),
        ("_StatAccumulator", "dump"),
        ("_CircularBuffer", "append"),
    ]
    assert [(target, kind) for target, _, kind in specs] == [
        (f"{_RECORDER}{owner}.{method}", HookType.AROUND)
        for owner, method in want
        if requested
    ]
    for owner, method in want:
        assert callable(getattr(getattr(expert_distribution, owner), method))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
