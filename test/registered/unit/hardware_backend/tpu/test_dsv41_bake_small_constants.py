# SPDX-License-Identifier: Apache-2.0
"""CPU checks for SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS (direct_compile constants).

Through the public entries (direct_compile, the DSV4.1 direct tracer's
prepare_direct_compile, the decoder policy's _direct_compile, the hooks and the
warmup-end freeze):
- flag off (or a policy selecting nothing) is inert: same inputs, request and
  binding digest;
- the allow-list bakes the census families and keeps rank / layout tensors,
  experts, empty placeholders, host-resident and large tensors as inputs;
- the trace reads constants whose values equal the inputs, and the launch binds
  only the remaining inputs;
- refresh / release, compiling while released or before the weights loaded,
  and every online weight update path refuse;
- the freeze check trips on an in-place write, a rebind and a `.data` copy;
- baked values key the lowered-graph store (A != B, B misses, a clone of A
  hits, one ulp changes the key) and the shared-compile binding digest (a rank
  holding other values raises at bind);
- arity census on the h6 input census shapes.

direct_compile imports torch_tpu, which CPU hosts lack: the direct_compile checks
run in a child interpreter that stubs it, so no stub leaks into other tests.
Needs TPU (not covered here): make_constant_tensor itself, Mosaic operands from
constants, and the real verify / draft input counts.
"""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

import functools
import json
import os
import subprocess
import sys
import unittest

import torch

from sglang.test.test_utils import CustomTestCase
from sglang_tpu.models.deepseek_v41 import bake_small_constants as bsc

_CHILD_FLAG = "--bake-child"

# --- the model the child compiles ----------------------------------------------
# (name, shape, dtype, bakes) per tensor of one layer. Shapes follow
# a census of the executables' inputs (per device, DP8/EP8).
_LAYER = (
    ("hc_attn_base", (24,), torch.float32, True),
    ("hc_attn_scale", (3,), torch.float32, True),
    ("hc_ffn_base", (24,), torch.float32, True),
    ("hc_ffn_scale", (3,), torch.float32, True),
    ("hc_attn_fn", (24, 1024), torch.float32, False),  # 96 KB: over the limit
    ("self_attn.attn_sink", (64,), torch.float32, True),
    ("self_attn.q_norm.weight", (1280,), torch.bfloat16, True),
    ("self_attn.kv_norm.weight", (512,), torch.bfloat16, True),
    ("self_attn.wqkv_a.weight_scale", (1792, 1), torch.float32, True),
    ("self_attn.dsv41_oproj_sa", (8192,), torch.float32, True),
    ("self_attn.dsv41_oproj_sb", (5120,), torch.float32, True),
    ("self_attn.wo_a.weight", (0,), torch.bfloat16, False),  # released placeholder
    ("mlp.gate.e_score_correction_bias", (384,), torch.float32, True),
    ("mlp.shared_experts.gate_up_proj.weight_scale", (4608, 1), torch.float32, True),
    ("mlp.shared_experts.down_proj.weight_scale", (5120, 1), torch.float32, True),
    ("mlp.shared_experts.down_proj.weight", (64, 64), torch.float32, False),
    ("mlp.experts._fused_ep_rank", (1, 1), torch.int32, False),
    ("mlp.experts._fused_ep_expert_slot", (48, 1), torch.int32, False),
    ("mlp.experts._fused_ep_w1_scale", (8,), torch.float32, False),
    ("mlp.experts.w13_weight_scale", (0,), torch.float32, False),
)
# Plain attributes (model_extra_tensor_attrs), as the tracer discovers them.
_LAYER_EXTRAS = (
    ("_input_layernorm_weight_bf16", (5120,), torch.bfloat16, True),
    ("_post_attention_layernorm_weight_bf16", (5120,), torch.bfloat16, True),
)


def _child_main() -> None:
    import functools
    import importlib.abc
    import importlib.machinery
    import logging
    import pathlib
    import tempfile
    from types import SimpleNamespace
    from unittest import mock

    class _StubFinder(importlib.abc.MetaPathFinder, importlib.abc.Loader):
        def find_spec(self, fullname, path, target=None):
            if fullname == "torch_tpu" or fullname.startswith("torch_tpu."):
                return importlib.machinery.ModuleSpec(fullname, self, is_package=True)
            return None

        def create_module(self, spec):
            module = mock.MagicMock(name=spec.name)
            module.__path__ = []
            module.__spec__ = spec
            return module

        def exec_module(self, module):
            pass

    # Always the stub, also on a TPU host: the checks replace torch_tpu's API.
    sys.meta_path.insert(0, _StubFinder())
    try:
        import zstandard  # noqa: F401
    except ImportError:
        sys.modules["zstandard"] = mock.MagicMock(name="zstandard")

    import torch
    from torch import nn
    from torch.utils._pytree import tree_leaves

    if "tpu" not in torch._dynamo.list_backends():
        torch._dynamo.register_backend(name="tpu")(lambda gm, ex: gm.forward)

    from sglang_tpu.compilation import baked_constants
    from sglang_tpu.compilation import direct_compile as dc
    from sglang_tpu.compilation import lowered_graph_cache, spmd_compiler
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import bake_small_constants as bsc

    lines = []

    class _Capture(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    for name in ("sglang_tpu.compilation.direct_compile", baked_constants.__name__):
        logging.getLogger(name).addHandler(_Capture())
        logging.getLogger(name).setLevel(logging.INFO)

    # CPU stands in for the TPU: placeholders record which inputs the trace
    # reads, so pruning sees exactly the inputs a real graph would use.
    bsc.DEVICE_TYPE = "cpu"
    bsc.tp_sizes = lambda: (1, 1)
    touched = set()

    class _Placeholder(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            for value in tree_leaves((args, kwargs)):
                if isinstance(value, _Placeholder):
                    touched.add(id(value))
            with torch._C.DisableTorchFunctionSubclass():
                return func(*args, **kwargs)

    constants = []

    class _Constant(torch.Tensor):
        pass

    def make_constant_tensor(host):
        constants.append(host)
        return host.clone().as_subclass(_Constant)

    class _Executable:
        def __init__(self, outputs):
            self.outputs = outputs

        def fingerprint_executable(self):
            return "fp"

        def subslice_origin(self):
            return None

    traced = []

    def traverse_and_compile(result_tensors, graph_inputs, **kwargs):
        traced.append([t.detach().clone() for t in result_tensors])
        return SimpleNamespace(executable=_Executable(len(result_tensors)))

    launches = []

    def execute(executable, inputs):
        launches.append(list(inputs))
        return [torch.zeros(1) for _ in range(executable.outputs)]

    ttc = dc.tpu_torch_compile
    ttc.placeholder_like = lambda t: t.detach().clone().as_subclass(_Placeholder)
    ttc.make_constant_tensor = make_constant_tensor
    ttc.traverse_and_compile = traverse_and_compile
    ttc.async_traverse_and_compile = mock.MagicMock(name="async_compile")
    ttc.execute = execute
    ttc.LoadedExecutableWithMetadata = type("Loaded", (), {})
    # On a TPU host this file's own `import torch` has already loaded the real
    # torch_tpu, so the stub finder above never runs and ttc is the real module.
    # Stand in for build_mlir as the stub does on a CPU host: the real one only
    # accepts TPU tensors, and these checks run on CPU tensors.
    ttc.build_mlir = mock.MagicMock(name="build_mlir")
    dc._is_tpu_tensor = lambda value: isinstance(value, torch.Tensor)

    def live_model_input_indices(result, inputs, count, device_resident=None):
        live = tuple(index for index in range(count) if id(inputs[index]) in touched)
        touched.clear()  # ids are reused by the next compile's placeholders
        return live

    dc._live_model_input_indices = live_model_input_indices
    dc.serialize_executable = lambda executable: b"exe"
    dc.load_serialized_executable = lambda data, origin: _Executable(1)
    dc.sync.synchronize = lambda *a, **k: None

    def build_model(seed=0, layers=2):
        generator = torch.Generator().manual_seed(seed)
        model = nn.Module()
        model.layers = nn.ModuleList()
        extras = []
        for index in range(layers):
            layer = nn.Module()
            for name, shape, dtype, _ in _LAYER:
                *path, leaf = name.split(".")
                owner = layer
                for part in path:
                    if not hasattr(owner, part):
                        owner.add_module(part, nn.Module())
                    owner = getattr(owner, part)
                value = torch.randn(shape, generator=generator).to(dtype)
                if leaf.startswith("_"):
                    owner.register_buffer(leaf, value, persistent=False)
                else:
                    owner.register_parameter(
                        leaf, nn.Parameter(value, requires_grad=False)
                    )
            for name, shape, dtype, _ in _LAYER_EXTRAS:
                setattr(layer, name, torch.randn(shape, generator=generator).to(dtype))
                extras.append(f"layers.{index}.{name}")
            # An alias path to a registered tensor (TopKConfig.correction_bias).
            layer.mlp.topk = SimpleNamespace(
                correction_bias=layer.mlp.gate.e_score_correction_bias
            )
            extras.append(f"layers.{index}.mlp.topk.correction_bias")
            model.layers.append(layer)
        # A host-resident table (the Engram tables) and a big weight.
        model.register_buffer("host_table", torch.ones(4, device="cpu"))
        model.embed = nn.Parameter(torch.randn(256, 128, generator=generator))
        return model, tuple(extras)

    def forward(model):
        # Read through attribute paths, as model code does, so the trace sees
        # the swapped-in placeholders and constants.
        names = [
            name
            for name, _ in (*model.named_parameters(), *model.named_buffers())
            if name != "host_table"
        ]

        def fn(x):
            total = x.float().sum()
            for name in names:
                tensor = functools.reduce(getattr, name.split("."), model)
                total = total + tensor.float().sum()
            for layer in model.layers:
                total = total + layer._input_layernorm_weight_bf16.float().sum()
                total = (
                    total + layer._post_attention_layernorm_weight_bf16.float().sum()
                )
                total = total + layer.mlp.topk.correction_bias.sum()
            return total.reshape(1)

        return fn

    def policy_for(model, *, loaded=True):
        if loaded:
            setattr(model, bsc.LOADED_ATTR, True)
        policy = SimpleNamespace(
            model_runner=SimpleNamespace(model=model, is_draft_worker=False)
        )
        bsc.enable(policy)
        return policy.direct_compile_bake_constants

    def compile_model(model, extras, bake, *, name=None, spmd_safe=False):
        return dc.direct_compile(
            forward(model),
            specialization_key=lambda x: tuple(x.shape),
            model=model,
            model_extra_tensor_attrs=extras,
            prune_unused_inputs=True,
            bake_constants=bake,
            name=name,
            spmd_safe=spmd_safe,
        )

    class _MemoryStore:
        def __init__(self):
            self.graphs, self.requests, self.hits = {}, [], []

        def lookup(self, request):
            self.requests.append(request)
            graph = self.graphs.get(request)
            self.hits.append(graph is not None)
            return graph

        def wants_record(self):
            return True

        def record(self, request, graph):
            self.graphs[request] = graph

    result = {}
    x = torch.zeros(3)

    # 1. Inert: no policy, and a policy that selects nothing, give the same
    # inputs, request and binding digest.
    runs = {}
    for arm, bake in (
        ("none", None),
        ("nothing", baked_constants.BakeConstants(select=lambda n, t: None, flag="F")),
    ):
        model, extras = build_model()
        store = _MemoryStore()
        with mock.patch.object(dc, "current_lowered_graph_store", return_value=store):
            compiled = compile_model(model, extras, bake, name="target/forward")
            launches.clear()
            compiled(x)
        (request,) = store.requests
        (graph,) = store.graphs.values()
        runs[arm] = dict(
            request=repr(request),
            digest=graph.interface.input_digest,
            bound=[tuple(t.shape) for t in launches[0]],
            baked=len(next(iter(compiled.cache.values())).baked_inputs),
        )
    result["inert"] = runs
    result["inert_lines"] = [l for l in lines if "bake_small_constants" in l]
    lines.clear()

    # 2. Bake through the public entry with the DSV4.1 allow-list.
    model, extras = build_model()
    reference = compile_model(model, extras, None)
    reference(x)
    reference_outputs = traced[-1]
    constants.clear()
    compiled = compile_model(model, extras, policy_for(model))
    launches.clear()
    compiled(x)
    compiled(x)
    artifact = next(iter(compiled.cache.values()))
    names = {item.name for item in artifact.baked_inputs}
    bound_ids = {id(t) for t in launches[0]}
    result["bake"] = dict(
        baked=sorted(names),
        rules=sorted({item.rule for item in artifact.baked_inputs}),
        constants=len(constants),
        same_outputs=all(
            torch.equal(a, b) for a, b in zip(reference_outputs, traced[-1])
        ),
        bound=len(launches[0]),
        reference_bound=len(reference.cache[(3,)].model_inputs) + 1,
        baked_not_bound=not any(
            id(item.tensor) in bound_ids for item in artifact.baked_inputs
        ),
        host_copies_distinct=all(
            item.host is not item.tensor for item in artifact.baked_inputs
        ),
        lines=[l for l in lines if "bake" in l],
    )
    lines.clear()

    # 3. Guards.
    guards = {}

    def error(fn):
        try:
            fn()
        except Exception as exc:  # noqa: BLE001 (the message is the result)
            return f"{type(exc).__name__}: {exc}"
        return None

    guards["refresh"] = error(compiled.refresh_model_inputs)
    guards["release"] = error(compiled.release_model_inputs)
    other_model, other_extras = build_model()
    released = compile_model(other_model, other_extras, policy_for(other_model))
    released.release_model_inputs()
    guards["compile_released"] = error(lambda: released(x))
    unloaded_model, unloaded_extras = build_model()
    unloaded = compile_model(
        unloaded_model, unloaded_extras, policy_for(unloaded_model, loaded=False)
    )
    guards["compile_unloaded"] = error(lambda: unloaded(x))
    guards["requires_prune"] = error(
        lambda: dc.direct_compile(
            forward(model),
            specialization_key=lambda x: 1,
            model=model,
            bake_constants=policy_for(model),
        )
    )
    # Freeze: unchanged passes; in-place write, rebind and a .data copy trip it.
    guards["frozen_ok"] = error(baked_constants.check_frozen)
    sink = model.layers[0].self_attn.attn_sink
    sink.add_(1.0)
    guards["frozen_inplace"] = error(baked_constants.check_frozen)
    sink.sub_(1.0)
    with torch.no_grad():
        model.layers[1].self_attn.attn_sink.data.copy_(torch.ones(64))
    guards["frozen_data_copy"] = error(baked_constants.check_frozen)
    baked_constants.reset()
    model3, extras3 = build_model(seed=4)
    compile_model(model3, extras3, policy_for(model3))(x)
    model3.layers[0].hc_attn_base = nn.Parameter(torch.zeros(24), requires_grad=False)
    guards["frozen_rebind"] = error(baked_constants.check_frozen)
    baked_constants.reset()
    result["guards"] = guards

    # 3b. Aliases: a registered alias with an excluded name keeps the
    # tensor an input; a rebind of an extra path whose registered alias is
    # unchanged trips the freeze check.
    aliases = {}
    alias_model, alias_extras = build_model(seed=5)
    layer = alias_model.layers[0]
    layer.register_buffer("slot_table", layer.self_attn.attn_sink, persistent=False)
    alias_compiled = compile_model(alias_model, alias_extras, policy_for(alias_model))
    alias_compiled(x)
    alias_names = {
        item.name for item in next(iter(alias_compiled.cache.values())).baked_inputs
    }
    aliases["excluded_alias_baked"] = "layers.0.self_attn.attn_sink" in alias_names
    aliases["frozen_before"] = error(baked_constants.check_frozen)
    layer.mlp.topk.correction_bias = torch.zeros(384)
    aliases["extra_path_rebind"] = error(baked_constants.check_frozen)
    baked_constants.reset()

    # 3c. Pruning's last resort (retain every input) keeps unused baked
    # placeholders: retried without them when lowering accepts that.
    fallback_model, fallback_extras = build_model(seed=6)
    every_input = lambda result, inputs, count, device_resident=None: tuple(  # noqa: E731
        range(count)
    )
    with mock.patch.object(dc, "_live_model_input_indices", every_input):
        fallback = compile_model(
            fallback_model, fallback_extras, policy_for(fallback_model)
        )
        launches.clear()
        aliases["fallback_ok"] = error(lambda: fallback(x))
        aliases["fallback_bound"] = len(launches[0]) if launches else None
        missing = RuntimeError("identified an argument that was not provided")
        with mock.patch.object(ttc, "build_mlir", side_effect=missing):
            rejected = compile_model(*build_model(seed=7), policy_for(fallback_model))
            aliases["fallback_rejected"] = error(lambda: rejected(x))
    touched.clear()
    aliases["reference_bound"] = result["bake"]["bound"]
    baked_constants.reset()
    # 3d. A forward reading a baked tensor through a SECONDARY registered alias
    # reads the constant.
    second_model, second_extras = build_model(seed=8)
    holder = nn.Module()
    holder.register_parameter(
        "attn_sink_alias", second_model.layers[0].self_attn.attn_sink
    )
    second_model.layers[0].add_module("alias_holder", holder)
    seen_types = []

    def read_alias(x):
        alias = second_model.layers[0].alias_holder.attn_sink_alias
        seen_types.append(type(alias).__name__)
        return (x.float().sum() + alias.sum()).reshape(1)

    second = dc.direct_compile(
        read_alias,
        specialization_key=lambda x: tuple(x.shape),
        model=second_model,
        model_extra_tensor_attrs=second_extras,
        prune_unused_inputs=True,
        bake_constants=policy_for(second_model),
    )
    aliases["secondary_alias_error"] = error(lambda: second(x))
    aliases["secondary_alias_types"] = seen_types
    aliases["secondary_alias_bound"] = len(
        next(iter(second.cache.values())).model_inputs
    )
    baked_constants.reset()

    # 3e. One tensor shared by two models (target and draft): the freeze check
    # resolves each model's path on its own model.
    target, target_extras = build_model(seed=9)
    shared_sink = target.layers[0].self_attn.attn_sink
    draft = nn.Module()
    draft.stages = nn.ModuleList([nn.Module()])
    draft.stages[0].add_module("self_attn", nn.Module())
    draft.stages[0].self_attn.register_parameter("attn_sink", shared_sink)
    compile_model(target, target_extras, policy_for(target))(x)

    def read_draft(x):
        return (x.float().sum() + draft.stages[0].self_attn.attn_sink.sum()).reshape(1)

    dc.direct_compile(
        read_draft,
        specialization_key=lambda x: tuple(x.shape),
        model=draft,
        prune_unused_inputs=True,
        bake_constants=policy_for(draft),
    )(x)
    aliases["shared_frozen_ok"] = error(baked_constants.check_frozen)
    draft.stages[0].self_attn.attn_sink = nn.Parameter(
        shared_sink.detach().clone(), requires_grad=False
    )
    aliases["shared_draft_rebind"] = error(baked_constants.check_frozen)
    baked_constants.reset()
    result["aliases"] = aliases

    # 4. Lowered-graph store keys on the baked values.
    store_result = {}
    with tempfile.TemporaryDirectory() as directory:
        components = {
            "sources": "s",
            "compiler": "c",
            "versions": {},
            "environment": {},
            "server_args": {},
        }

        def file_store(mode):
            return lowered_graph_cache.FileLoweredGraphStore(
                mode, pathlib.Path(directory), components=lambda: components
            )

        def run(model, extras, mode):
            store = file_store(mode)
            requests = []
            original = store.lookup

            def lookup(request):
                requests.append(request)
                return original(request)

            store.lookup = lookup
            traced_before = len(traced)
            with mock.patch.object(
                dc, "current_lowered_graph_store", return_value=store
            ):
                compiled = compile_model(
                    model, extras, policy_for(model), name="target/forward"
                )
                compiled(x)
            key = lowered_graph_cache.graph_key(store._process, requests[0])
            return key, len(traced) > traced_before, requests[0]

        a_model, a_extras = build_model(seed=1)
        key_a, traced_a, request_a = run(
            a_model, a_extras, lowered_graph_cache.Mode.SAVE
        )
        b_model, b_extras = build_model(seed=2)
        key_b, traced_b, _ = run(b_model, b_extras, lowered_graph_cache.Mode.LOAD)
        a2_model, a2_extras = build_model(seed=1)
        key_a2, traced_a2, _ = run(a2_model, a2_extras, lowered_graph_cache.Mode.LOAD)
        ulp_model, ulp_extras = build_model(seed=1)
        flat = ulp_model.layers[1].self_attn.attn_sink.data.view(-1)
        flat[5] = torch.nextafter(flat[5], torch.tensor(float("inf")))
        key_ulp, traced_ulp, _ = run(
            ulp_model, ulp_extras, lowered_graph_cache.Mode.LOAD
        )
        store_result = dict(
            a_traced=traced_a,
            a_neq_b=key_a != key_b,
            b_traced=traced_b,
            a_clone_same_key=key_a == key_a2,
            a_clone_traced=traced_a2,
            ulp_changes_key=key_ulp != key_a,
            ulp_traced=traced_ulp,
            baked_entries=[
                entry
                for entry in request_a.static_inputs
                if entry[0] == "<baked-constants>"
            ],
        )
    result["store"] = store_result
    baked_constants.reset()

    # 5. Shared compilation: the binding digest carries each rank's values.
    def shared_compiler(rank):
        compiler = object.__new__(spmd_compiler.SPMDCompiler)
        compiler.group = None
        compiler.rank = rank
        compiler.size = 2
        compiler.verify_spmd_safe = False
        compiler.submissions = {}
        compiler.mlirs = {}
        compiler.argument_layouts = {}
        compiler._estimate = None
        compiler._profile = None
        compiler._estimated_load = [0.0] * 2
        compiler.trace_seconds = {}
        compiler.directory = None
        compiler._serializer = None
        return compiler

    def shared(model, extras, rank):
        compiler = shared_compiler(rank)
        queue = SimpleNamespace(spmd_compiler=compiler, verify=False)
        with (
            mock.patch.object(dc, "current_warmup_queue", return_value=queue),
            mock.patch.object(dc, "current_lowered_graph_store", return_value=None),
        ):
            compile_model(
                model, extras, policy_for(model), name="target/forward", spmd_safe=True
            ).warmup_async(x)
        (submission,) = compiler.submissions.values()
        return submission

    owner = shared(*build_model(seed=1), rank=0)
    same = shared(*build_model(seed=1), rank=1)
    other = shared(*build_model(seed=2), rank=1)
    result["spmd"] = dict(
        owner_has_interface=owner.interface is not None,
        same=error(lambda: same.bind(owner.interface)),
        other=error(lambda: other.bind(owner.interface)),
    )
    baked_constants.reset()

    # 6. The decoder policy hands its bake policy to direct_compile.
    from sglang_tpu.compilation import decoder_compile_policy as dcp

    seen = {}

    def capture(fn, **kwargs):
        seen.update(kwargs)
        return mock.MagicMock()

    fake = SimpleNamespace(
        model_runner=SimpleNamespace(model=model, is_draft_worker=False),
        name="target/forward",
        spmd_safe=False,
        _direct_compile_specialization_key=lambda *a, **k: 0,
        get_model_extra_tensor_attrs=lambda: (),
        get_direct_compile_kv_pool=lambda: None,
        _ignored_argnames=lambda: (),
        direct_compile_prune_unused_inputs=True,
        direct_compile_bake_constants="the-policy",
    )
    with mock.patch.object(dc, "direct_compile", side_effect=capture):
        dcp.DecoderTpuCompilePolicy._direct_compile(fake, lambda *a: None)
    result["policy_passes"] = seen.get("bake_constants")
    result["policy_default"] = dcp.DecoderTpuCompilePolicy.direct_compile_bake_constants

    # 7. prepare_direct_compile enables baking only with the flag.
    from sglang_tpu.models.deepseek_v41 import direct_tracer

    prepared = {}
    for flag in (False, True):
        model, _ = build_model()
        policy = SimpleNamespace(
            model_runner=SimpleNamespace(model=model, is_draft_worker=False),
            name="target/forward",
            spmd_safe=False,
            get_model_extra_tensor_attrs=lambda: (),
            direct_compile_bake_constants=None,
        )
        with tpu_envs.SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS.override(flag):
            direct_tracer.prepare_direct_compile(policy)
            specs = [spec[0] for spec in bsc.hook_specs()]
        prepared[str(flag)] = dict(
            policy=policy.direct_compile_bake_constants is not None,
            refusal=getattr(model, "_derived_weight_cache_error", None),
            hooks=specs,
        )
    result["prepare"] = prepared

    # 8. The TP8 layout (attention TP 8, MoE TP 2; graphs compiled per rank, the
    # policy not spmd_safe): through prepare_direct_compile and direct_compile,
    # two ranks with different shard values over one lowered-graph store (one
    # host) each bake their own values; an spmd_safe policy under the same
    # layout, or a TP policy outside it, bakes nothing.
    from sglang_tpu import attn_tp_runtime

    def tp8_policy(model, *, spmd_safe):
        setattr(model, bsc.LOADED_ATTR, True)
        return SimpleNamespace(
            model_runner=SimpleNamespace(model=model, is_draft_worker=False),
            name="target/forward",
            spmd_safe=spmd_safe,
            get_model_extra_tensor_attrs=lambda: (),
            direct_compile_bake_constants=None,
        )

    tp8 = {}
    baked_constants.reset()
    bsc.reset_logged()
    logging.getLogger(bsc.__name__).addHandler(_Capture())
    logging.getLogger(bsc.__name__).setLevel(logging.INFO)
    lines.clear()
    store = _MemoryStore()
    bsc.tp_sizes = lambda: (8, 2)
    try:
        with (
            tpu_envs.SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS.override(True),
            mock.patch.object(
                attn_tp_runtime, "dsv41_tp8_layout_enabled", lambda: True
            ),
            mock.patch.object(dc, "current_lowered_graph_store", return_value=store),
        ):
            for rank, seed in (("rank0", 11), ("rank1", 12)):
                model, extras = build_model(seed=seed)
                policy = tp8_policy(model, spmd_safe=False)
                direct_tracer.prepare_direct_compile(policy)
                before = len(traced)
                constants.clear()
                launches.clear()
                compiled = compile_model(
                    model,
                    extras,
                    policy.direct_compile_bake_constants,
                    name="target/forward",
                )
                compiled(x)
                artifact = next(iter(compiled.cache.values()))
                baked_ids = {id(item.tensor) for item in artifact.baked_inputs}
                tp8[rank] = dict(
                    policy=policy.direct_compile_bake_constants is not None,
                    refusal=getattr(model, "_derived_weight_cache_error", "") or "",
                    baked=sorted(item.name for item in artifact.baked_inputs),
                    traced=len(traced) > before,
                    # Each constant is this rank's own tensor value.
                    own_values=all(
                        torch.equal(item.host, item.tensor.detach().cpu())
                        for item in artifact.baked_inputs
                    )
                    and len(constants) == len(artifact.baked_inputs)
                    # Every constant lowered into the graph equals, elementwise,
                    # one of this rank's own baked tensors.
                    and all(
                        any(
                            c.shape == item.tensor.shape
                            and torch.equal(c, item.tensor.detach().cpu())
                            for item in artifact.baked_inputs
                        )
                        for c in constants
                    ),
                    bound_baked=any(id(t) in baked_ids for t in launches[0]),
                    bound=len(launches[0]),
                    values=[c.float().sum().item() for c in constants],
                )
            # Rank 0 again (same shard values): a hit on its own stored graph,
            # no new trace, no new record.
            model, extras = build_model(seed=11)
            policy = tp8_policy(model, spmd_safe=False)
            direct_tracer.prepare_direct_compile(policy)
            before, stored_before = len(traced), len(store.graphs)
            compiled = compile_model(
                model,
                extras,
                policy.direct_compile_bake_constants,
                name="target/forward",
            )
            compiled(x)
            tp8["rank0_again"] = dict(
                hit=store.hits[-1] and store.requests[-1] == store.requests[0],
                first_hits=store.hits[:2],
                traced=len(traced) > before,
                stored_new=len(store.graphs) - stored_before,
            )
            for arm, spmd_safe, layout in (
                ("spmd_safe", True, True),
                ("missing_spmd_safe", None, True),
                ("not_tp8_layout", False, False),
            ):
                model, _ = build_model(seed=13)
                policy = tp8_policy(model, spmd_safe=spmd_safe)
                if spmd_safe is None:
                    del policy.spmd_safe
                with mock.patch.object(
                    attn_tp_runtime, "dsv41_tp8_layout_enabled", lambda: layout
                ):
                    if spmd_safe is None:
                        bsc.enable(policy)  # prepare_direct_compile logs spmd_safe
                    else:
                        direct_tracer.prepare_direct_compile(policy)
                tp8[arm] = dict(
                    policy=policy.direct_compile_bake_constants is not None,
                    refusal=getattr(model, "_derived_weight_cache_error", None),
                )
    finally:
        bsc.tp_sizes = lambda: (1, 1)
    tp8["requests"] = len(store.requests)
    tp8["requests_keys"] = [repr(r) for r in store.requests]
    tp8["stored"] = len(store.graphs)
    tp8["lines"] = [l for l in lines if "bake_small_constants" in l]
    result["tp8"] = tp8
    baked_constants.reset()
    print("RESULT " + json.dumps(result, default=str))


@functools.lru_cache(maxsize=1)
def _run_child():
    env = dict(os.environ)
    env["PYTHONPATH"] = os.pathsep.join(p for p in sys.path if p and os.path.isdir(p))
    proc = subprocess.run(
        [sys.executable, os.path.abspath(__file__), _CHILD_FLAG],
        capture_output=True,
        text=True,
        timeout=600,
        env=env,
        stdin=subprocess.DEVNULL,
    )
    for line in proc.stdout.splitlines():
        if proc.returncode == 0 and line.startswith("RESULT "):
            return json.loads(line[len("RESULT ") :])
    raise AssertionError(
        f"child failed rc={proc.returncode}\n"
        f"{proc.stdout[-2000:]}\n{proc.stderr[-6000:]}"
    )


_EXPECTED_BAKED = sorted(
    f"layers.{index}.{name}"
    for index in range(2)
    for name, _, _, bakes in (*_LAYER, *_LAYER_EXTRAS)
    if bakes
)


class TestBakeSmallConstantsCompile(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.result = _run_child()

    def test_flag_off_is_inert(self):
        none, nothing = self.result["inert"]["none"], self.result["inert"]["nothing"]
        self.assertEqual(none, nothing)
        self.assertEqual(none["baked"], 0)
        self.assertNotIn("<baked-constants>", none["request"])
        self.assertEqual(self.result["inert_lines"], [])
        self.assertIsNone(self.result["policy_default"])
        self.assertFalse(self.result["prepare"]["False"]["policy"])
        self.assertIsNone(self.result["prepare"]["False"]["refusal"])
        self.assertEqual(self.result["prepare"]["False"]["hooks"], [])

    def test_allow_list_bakes_the_census_families_only(self):
        bake = self.result["bake"]
        self.assertEqual(bake["baked"], _EXPECTED_BAKED)
        self.assertEqual(bake["constants"], len(_EXPECTED_BAKED))
        self.assertTrue(bake["baked_not_bound"])
        self.assertTrue(bake["host_copies_distinct"])
        self.assertEqual(bake["bound"], bake["reference_bound"] - len(_EXPECTED_BAKED))

    def test_trace_reads_the_same_values(self):
        self.assertTrue(self.result["bake"]["same_outputs"])

    def test_refresh_and_release_refuse(self):
        guards = self.result["guards"]
        for op in ("refresh", "release"):
            self.assertIsNotNone(guards[op], op)
            self.assertIn(f"{op}_model_inputs", guards[op])
            self.assertIn(bsc.FLAG, guards[op])

    def test_no_bake_while_released_or_before_load(self):
        guards = self.result["guards"]
        self.assertIn("release_model_inputs ran", guards["compile_released"])
        self.assertIn("not marked loaded", guards["compile_unloaded"])
        self.assertIn("prune_unused_inputs", guards["requires_prune"])

    def test_freeze_guard_trips_on_writes(self):
        guards = self.result["guards"]
        self.assertIsNone(guards["frozen_ok"])
        self.assertIn("written in place", guards["frozen_inplace"])
        self.assertIn("value changed", guards["frozen_data_copy"])
        self.assertIn("rebound", guards["frozen_rebind"])
        for key in ("frozen_inplace", "frozen_data_copy", "frozen_rebind"):
            self.assertIn(bsc.FLAG, guards[key])

    def test_store_key_carries_the_baked_values(self):
        store = self.result["store"]
        self.assertTrue(store["a_traced"])
        self.assertTrue(store["a_neq_b"])
        self.assertTrue(store["b_traced"])  # B misses: no cross-hit
        self.assertTrue(store["a_clone_same_key"])
        self.assertFalse(store["a_clone_traced"])  # A' hits
        self.assertTrue(store["ulp_changes_key"])
        self.assertTrue(store["ulp_traced"])
        ((path, kind, digest),) = store["baked_entries"]
        self.assertEqual((path, kind), ("<baked-constants>", "sha256"))
        self.assertRegex(digest, r"^[0-9a-f]{64}$")

    def test_spmd_rank_with_other_values_raises(self):
        spmd = self.result["spmd"]
        self.assertTrue(spmd["owner_has_interface"])
        self.assertIsNone(spmd["same"])
        self.assertIsNotNone(spmd["other"])
        self.assertIn("input binding changed", spmd["other"])
        self.assertIn(bsc.FLAG, spmd["other"])

    def test_tp8_layout_bakes_each_rank_its_own_values(self):
        """TP8 layout (per-rank compile, spmd_safe False): prepare_direct_compile
        bakes under attention TP 8 / MoE TP 2; each rank's graph holds its own
        shard's values as constants (not bound), and the second rank misses the
        first rank's stored graph (the store keys the values)."""
        tp8 = self.result["tp8"]
        r0, r1 = tp8["rank0"], tp8["rank1"]
        for rank in (r0, r1):
            self.assertTrue(rank["policy"])
            self.assertTrue(rank["refusal"].startswith(bsc.REFUSAL))
            self.assertTrue(rank["traced"])
            self.assertTrue(rank["own_values"])
            self.assertFalse(rank["bound_baked"])
        self.assertEqual(r0["baked"], r1["baked"])
        self.assertEqual(r0["baked"], self.result["bake"]["baked"])
        self.assertNotEqual(r0["values"], r1["values"])
        self.assertEqual(r0["bound"], r1["bound"])
        # Rank 1 missed rank 0's entry; rank 0 again hit its own.
        self.assertEqual((tp8["requests"], tp8["stored"]), (3, 2))
        self.assertNotEqual(tp8["requests_keys"][0], tp8["requests_keys"][1])
        again = tp8["rank0_again"]
        self.assertTrue(again["hit"])
        self.assertEqual(again["first_hits"], [False, False])
        self.assertEqual(again["stored_new"], 0)
        per_rank = [l for l in tp8["lines"] if "per_rank=True" in l]
        self.assertEqual(
            per_rank,
            [
                "[dsv41] site=bake_small_constants per_rank=True why=tp8_layout "
                "attn_tp=8 moe_tp=2 graph=target/forward"
            ],
        )

    def test_tp8_layout_shared_or_unknown_compile_does_not_bake(self):
        """Under TP, an spmd_safe policy, one without spmd_safe, or a per-rank
        policy outside the TP8 layout keeps every input (why=tp)."""
        tp8 = self.result["tp8"]
        for arm in ("spmd_safe", "missing_spmd_safe", "not_tp8_layout"):
            with self.subTest(arm=arm):
                self.assertFalse(tp8[arm]["policy"])
                self.assertIsNone(tp8[arm]["refusal"])
        tp_lines = [l for l in tp8["lines"] if "used=False why=tp " in l]
        self.assertEqual(len(tp_lines), 3)

    def test_policy_and_tracer_wiring(self):
        self.assertEqual(self.result["policy_passes"], "the-policy")
        on = self.result["prepare"]["True"]
        self.assertTrue(on["policy"])
        self.assertTrue(on["refusal"].startswith(bsc.REFUSAL))
        self.assertEqual(
            on["hooks"],
            [
                "sglang.srt.model_executor.model_runner.ModelRunner.load_model",
                "sglang.srt.model_executor.model_runner_components.weight_updater."
                "_model_load_weights_direct",
                "sglang.srt.model_executor.weight_checker.WeightChecker._reset_tensors",
            ],
        )


class TestBakeAliasesAndPruning(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.result = _run_child()

    def test_excluded_registered_alias_keeps_the_input(self):
        self.assertFalse(self.result["aliases"]["excluded_alias_baked"])

    def test_freeze_checks_every_path(self):
        aliases = self.result["aliases"]
        self.assertIsNone(aliases["frozen_before"])
        self.assertIn("rebound", aliases["extra_path_rebind"])

    def test_secondary_alias_reads_the_constant(self):
        aliases = self.result["aliases"]
        self.assertIsNone(aliases["secondary_alias_error"])
        self.assertEqual(aliases["secondary_alias_types"], ["_Constant"])
        self.assertEqual(aliases["secondary_alias_bound"], 0)

    def test_tensor_shared_by_two_models(self):
        aliases = self.result["aliases"]
        self.assertIsNone(aliases["shared_frozen_ok"])
        self.assertIn(
            "stages.0.self_attn.attn_sink: rebound", aliases["shared_draft_rebind"]
        )

    def test_pruning_last_resort_drops_baked_placeholders(self):
        aliases = self.result["aliases"]
        self.assertIsNone(aliases["fallback_ok"])
        # Every unbaked model input is retained, baked ones are not bound.
        self.assertGreaterEqual(aliases["fallback_bound"], aliases["reference_bound"])
        self.assertIn("still reads baked", aliases["fallback_rejected"])


class TestAllowList(CustomTestCase):
    def _rule(self, name, shape, dtype=torch.float32, device_type="cpu", **kw):
        tensor = torch.zeros(shape, dtype=dtype)
        if kw.get("view"):
            tensor = torch.zeros(shape[0] * 2, dtype=dtype)[::2]
        old = bsc.DEVICE_TYPE
        bsc.DEVICE_TYPE = device_type
        try:
            return bsc.explain((name,), tensor)
        finally:
            bsc.DEVICE_TYPE = old

    def test_includes(self):
        for name, shape, dtype in (
            ("model.layers.3.hc_attn_base", (24,), torch.float32),
            ("model.layers.3.hc_ffn_scale", (3,), torch.float32),
            ("model.hc_head_base", (4,), torch.float32),
            ("model.layers.3._input_layernorm_weight_bf16", (5120,), torch.bfloat16),
            ("model.layers.3.self_attn.q_norm.weight", (1280,), torch.bfloat16),
            ("model.layers.3.self_attn.kv_norm.weight", (512,), torch.bfloat16),
            ("model.layers.3.self_attn.indexer.k_norm.weight", (128,), torch.bfloat16),
            ("model.norm.weight", (5120,), torch.bfloat16),
            ("model.layers.3.self_attn.attn_sink", (64,), torch.float32),
            ("model.layers.3.self_attn.wqkv_a.weight_scale", (1792, 1), torch.float32),
            ("model.layers.3.self_attn.dsv41_oproj_sa", (8192,), torch.float32),
            ("model.layers.3.self_attn.dsv41_oproj_sb", (5120,), torch.float32),
            ("model.layers.3.mlp.gate.e_score_correction_bias", (384,), torch.float32),
            (
                "model.layers.3.mlp.topk.topk_config.correction_bias",
                (384,),
                torch.float32,
            ),
            (
                "model.layers.3.mlp.shared_experts.gate_up_proj.weight_scale",
                (4608, 1),
                torch.float32,
            ),
            (
                "model.layers.3.self_attn.indexer.wq_b.weight_scale",
                (4096, 1),
                torch.float32,
            ),
            ("stages.0.self_attn.attn_sink", (64,), torch.float32),
        ):
            with self.subTest(name):
                rule, reason = self._rule(name, shape, dtype)
                self.assertIsNotNone(rule, reason)

    def test_excludes(self):
        for name, shape, dtype, kw, why in (
            (
                "model.layers.3.mlp.experts._fused_ep_rank",
                (1, 1),
                torch.int32,
                {},
                "excluded",
            ),
            (
                "model.layers.3.mlp.experts._fused_ep_expert_slot",
                (48, 1),
                torch.int32,
                {},
                "excluded",
            ),
            (
                "model.layers.3.mlp.experts._fused_ep_w1_scale",
                (8,),
                torch.float32,
                {},
                "excluded",
            ),
            (
                "stages.0.mlp.experts.w13_weight_scale",
                (0,),
                torch.float32,
                {},
                "excluded",
            ),
            (
                "model.layers.3.self_attn._attn_sink_local",
                (64,),
                torch.float32,
                {},
                "excluded",
            ),
            (
                "model.layers.3.self_attn.freqs_cis",
                (64,),
                torch.float32,
                {},
                "excluded",
            ),
            ("model.engram.table", (4,), torch.float32, {}, "excluded"),
            (
                "model.layers.3.self_attn.wo_a.weight",
                (0,),
                torch.bfloat16,
                {},
                "not allow",
            ),
            ("model.layers.3.q_norm.weight", (0,), torch.bfloat16, {}, "empty"),
            ("model.layers.3.hc_attn_fn", (24, 20480), torch.float32, {}, "not allow"),
            (
                "model.layers.3.self_attn.wq_b.weight_scale",
                (32768, 1),
                torch.float32,
                {},
                "bytes",
            ),
            ("model.layers.3.attn_sink", (16384,), torch.float32, {}, "bytes"),
            ("model.layers.3.attn_sink", (64,), torch.int32, {}, "dtype"),
            ("model.layers.3.attn_sink", (64,), torch.float32, {"view": True}, "view"),
            (
                "model.layers.3.attn_sink",
                (64,),
                torch.float32,
                {"device_type": "tpu"},
                "on cpu",
            ),
        ):
            with self.subTest(name=name, why=why):
                rule, reason = self._rule(name, shape, dtype, **kw)
                self.assertIsNone(rule)
                self.assertIn(why, reason)

    def test_prefix_view_stays_an_input(self):
        old = bsc.DEVICE_TYPE
        bsc.DEVICE_TYPE = "cpu"
        try:
            rule, reason = bsc.explain(("layers.0.attn_sink",), torch.zeros(128)[:64])
        finally:
            bsc.DEVICE_TYPE = old
        self.assertIsNone(rule)
        self.assertIn("view of 512 storage bytes", reason)

    def test_any_excluded_alias_keeps_the_input(self):
        tensor = torch.zeros(64)
        old = bsc.DEVICE_TYPE
        bsc.DEVICE_TYPE = "cpu"
        try:
            rule, _ = bsc.explain(("layers.0.attn_sink", "layers.0.slot_table"), tensor)
        finally:
            bsc.DEVICE_TYPE = old
        self.assertIsNone(rule)


# Arity census: the bound inputs of the c4 verify and draft executables
# (verify bound=1309 with
# 1222 model inputs, draft bound=165 with 135), modelled with the DSV4.1 runtime
# names of the census families. The shapes are the census's per-device ones;
# names the census could only infer (its "misc" rows) are modelled as not
# allow-listed. Large weights are represented by their count only.
_F32, _BF16, _I32 = torch.float32, torch.bfloat16, torch.int32
_PER_LAYER_SMALL = (
    ("hc_attn_base", (24,), _F32),
    ("hc_attn_scale", (3,), _F32),
    ("hc_ffn_base", (24,), _F32),
    ("hc_ffn_scale", (3,), _F32),
    ("_input_layernorm_weight_bf16", (5120,), _BF16),
    ("_post_attention_layernorm_weight_bf16", (5120,), _BF16),
    ("self_attn.q_norm.weight", (1280,), _BF16),
    ("self_attn.kv_norm.weight", (512,), _BF16),
    ("self_attn.wqkv_a.weight_scale", (1792, 1), _F32),
    ("self_attn.attn_sink", (64,), _F32),
    ("self_attn.dsv41_oproj_sa", (8192,), _F32),
    ("self_attn.dsv41_oproj_sb", (5120,), _F32),
    ("mlp.gate.e_score_correction_bias", (384,), _F32),
    ("mlp.shared_experts.gate_up_proj.weight_scale", (4608, 1), _F32),
    ("mlp.shared_experts.down_proj.weight_scale", (5120, 1), _F32),
)
_VERIFY_EXTRA_SMALL = (
    *(
        (f"model.layers.{layer}.self_attn.indexer.{name}", shape, dtype)
        for layer in range(0, 40, 5)
        for name, shape, dtype in (
            ("weights_proj.weight_scale", (4096, 1), _F32),
            ("k_norm.weight", (128,), _BF16),
        )
    ),
    ("model.norm.weight", (5120,), _BF16),
    ("model.hc_head_base", (4,), _F32),
    ("model.hc_head_scale", (1,), _F32),
    # Census "misc": int32 tensors and an unnamed bf16[4 x 5120].
    *((f"model.misc_index.{i}", (6,), _I32) for i in range(3)),
    ("model.misc_bf16", (4, 5120), _BF16),
)
_DRAFT_EXTRA_SMALL = (
    ("hc_head_base", (4,), _F32),
    ("hc_head_scale", (1,), _F32),
    ("main_norm.weight", (5120,), _BF16),
    ("norm.weight", (5120,), _BF16),
    *((f"stages.{s}.mlp.experts._fused_ep_rank", (1, 1), _I32) for s in range(3)),
    *(
        (f"stages.{s}.mlp.experts.{w}", (0,), _F32)
        for s in range(3)
        for w in ("w13_weight", "w2_weight", "w13_weight_scale", "w2_weight_scale")
    ),
)


def _census_baked(prefix_layers, extra):
    small = [
        (f"{prefix}.{name}", shape, dtype)
        for prefix in prefix_layers
        for name, shape, dtype in _PER_LAYER_SMALL
    ] + list(extra)
    old = bsc.DEVICE_TYPE
    bsc.DEVICE_TYPE = "cpu"
    try:
        return sum(
            bsc.select((name,), torch.zeros(shape, dtype=dtype)) is not None
            for name, shape, dtype in small
        )
    finally:
        bsc.DEVICE_TYPE = old


class TestArityCensus(CustomTestCase):
    def test_verify_and_draft_arity(self):
        verify = _census_baked(
            [f"model.layers.{i}" for i in range(40)], _VERIFY_EXTRA_SMALL
        )
        draft = _census_baked([f"stages.{i}" for i in range(3)], _DRAFT_EXTRA_SMALL)
        print(
            f"census arity: verify 1309 -> {1309 - verify}, draft 165 -> {165 - draft}"
        )
        # Targets from the census: verify about 685 (624 small inputs), draft
        # about 117 (48 small live inputs).
        self.assertEqual(1309 - verify, 690)
        self.assertEqual(165 - draft, 116)


class TestTensorParallelSkips(CustomTestCase):
    def test_tp_or_unknown_skips_baking(self):
        from types import SimpleNamespace
        from unittest import mock

        for sizes, why in (
            ((2, 1), "why=tp "),
            ((1, 2), "why=tp "),
            (None, "tp_unknown"),
        ):
            with self.subTest(sizes=sizes):
                model = torch.nn.Module()
                policy = SimpleNamespace(
                    name="target/forward",
                    model_runner=SimpleNamespace(model=model, is_draft_worker=False),
                    direct_compile_bake_constants=None,
                )
                with (
                    mock.patch.object(bsc, "tp_sizes", return_value=sizes),
                    self.assertLogs(bsc.logger, "INFO") as logs,
                ):
                    bsc.enable(policy)
                self.assertIsNone(policy.direct_compile_bake_constants)
                self.assertFalse(hasattr(model, "_derived_weight_cache_error"))
                (line,) = logs.output
                self.assertIn("site=bake_small_constants used=False", line)
                self.assertIn(why, line)

    def test_no_tp_enables(self):
        from types import SimpleNamespace
        from unittest import mock

        model = torch.nn.Module()
        policy = SimpleNamespace(
            model_runner=SimpleNamespace(model=model, is_draft_worker=False)
        )
        with mock.patch.object(bsc, "tp_sizes", return_value=(1, 1)):
            bsc.enable(policy)
        self.assertIsNotNone(policy.direct_compile_bake_constants)


class TestTargetOnly(CustomTestCase):
    """enable bakes only a policy whose runner says is_draft_worker is False."""

    def setUp(self):
        bsc.reset_logged()

    def _enable(self, policy):
        from unittest import mock

        with (
            mock.patch.object(bsc, "tp_sizes", return_value=(1, 1)),
            self.assertLogs(bsc.logger, "INFO") as logs,
        ):
            bsc.enable(policy)
            bsc.logger.info("end")
        return [line for line in logs.output if "site=bake_small_constants" in line]

    def test_unknown_or_draft_runner_does_not_bake(self):
        from types import SimpleNamespace

        model = torch.nn.Module()
        cases = (
            ("draft_program", SimpleNamespace(model=model, is_draft_worker=True)),
            ("not_target", None),
            ("not_target", SimpleNamespace(model=model)),
            ("not_target", SimpleNamespace(model=model, is_draft_worker=None)),
            ("not_target", SimpleNamespace(model=model, is_draft_worker=0)),
            ("not_target", SimpleNamespace(model=model, is_draft_worker=1)),
        )
        for index, (why, runner) in enumerate(cases):
            with self.subTest(why=why, runner=runner):
                policy = SimpleNamespace(
                    name=f"graph{index}",
                    model_runner=runner,
                    direct_compile_bake_constants=None,
                )
                (line,) = self._enable(policy)
                self.assertIn(f"used=False why={why} graph=graph{index}", line)
                self.assertIsNone(policy.direct_compile_bake_constants)
                self.assertFalse(hasattr(model, "_derived_weight_cache_error"))
        # No model_runner attribute at all.
        bare = SimpleNamespace(name="bare", direct_compile_bake_constants=None)
        (line,) = self._enable(bare)
        self.assertIn("why=not_target graph=bare", line)

    def test_draft_under_tp_reports_draft_program(self):
        from types import SimpleNamespace
        from unittest import mock

        policy = SimpleNamespace(
            name="draft/forward",
            model_runner=SimpleNamespace(model=torch.nn.Module(), is_draft_worker=True),
            direct_compile_bake_constants=None,
        )
        with (
            mock.patch.object(bsc, "tp_sizes", return_value=(2, 1)),
            self.assertLogs(bsc.logger, "INFO") as logs,
        ):
            bsc.enable(policy)
        (line,) = logs.output
        self.assertIn("used=False why=draft_program graph=draft/forward", line)
        self.assertIsNone(policy.direct_compile_bake_constants)


class TestRefusals(CustomTestCase):
    def setUp(self):
        self.model = torch.nn.Module()
        self.model.sub = torch.nn.Linear(2, 2)
        self.model.sub._derived_weight_cache_error = "submodule reason"

    def test_online_updates_refuse_naming_the_flag(self):
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _unsupported_derived_weight_cache_error,
        )

        self.assertEqual(
            _unsupported_derived_weight_cache_error(self.model), "submodule reason"
        )
        bsc.refuse_online_updates(self.model)
        reason = _unsupported_derived_weight_cache_error(self.model)
        self.assertTrue(reason.startswith(bsc.REFUSAL))
        self.assertIn(bsc.FLAG, reason)
        bsc.refuse_online_updates(self.model)  # idempotent
        self.assertEqual(_unsupported_derived_weight_cache_error(self.model), reason)

    def test_direct_load_and_weight_reset_refuse(self):
        from types import SimpleNamespace

        bsc.refuse_direct_load(self.model, [])  # not baked: passes
        bsc.refuse_online_updates(self.model)
        with self.assertRaisesRegex(RuntimeError, bsc.FLAG):
            bsc.refuse_direct_load(self.model, [])
        checker = SimpleNamespace(_get_model=lambda: self.model)
        with self.assertRaisesRegex(RuntimeError, bsc.FLAG):
            bsc.refuse_weight_reset(checker)

    def test_weights_loaded_mark(self):
        from types import SimpleNamespace

        runner = SimpleNamespace(model=self.model)
        self.assertIsNotNone(bsc._weights_ready(self.model))
        self.assertEqual(bsc.mark_weights_loaded("r", runner), "r")
        self.assertIsNone(bsc._weights_ready(self.model))

    def test_hook_targets_exist(self):
        import importlib

        from sglang_tpu.envs import envs as tpu_envs

        with tpu_envs.SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS.override(True):
            specs = bsc.hook_specs()
        for target, _, _ in specs:
            module_path, *attrs = target.split(".")
            parts = target.split(".")
            for cut in range(len(parts) - 1, 0, -1):
                try:
                    obj = importlib.import_module(".".join(parts[:cut]))
                except ImportError:
                    continue
                for attr in parts[cut:]:
                    obj = getattr(obj, attr)
                break
            self.assertTrue(callable(obj), target)


if __name__ == "__main__":
    if _CHILD_FLAG in sys.argv:
        _child_main()
    else:
        unittest.main()
