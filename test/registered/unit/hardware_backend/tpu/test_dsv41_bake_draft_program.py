# SPDX-License-Identifier: Apache-2.0
"""CPU checks: SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS (L2) and the DSpark draft
block program, through the DSV4.1 direct tracer's public entry
(``direct_tracer.prepare_direct_compile``) and ``direct_compile``.

History (why the draft opts out of L2): with
SGLANG_TPU_DSV41_DSPARK_MARKOV_FEWER_COLLECTIVES, the Markov op took the w1
slice (``_tpu_markov_w1_slice``, 16160x256 bf16 on DP8) as an operand it never
reads; MLIR lowering discards it while the deferred traversal still requires
it, so every draft block compile took direct_compile's retain-on-missing-input
fallback. Without L2 that fallback retains every model input (boots, c4 pair
#6). With L2 on the draft it retained only the device inputs, dropping the
baked placeholders, and libtpu aborted the draft block compile of the program
emitting the verify tokens (P1a, ``verify_tokens_of`` = ``cat``): "has deferred
argument cat.out[bs, 6]" (c4 j-09c7ae11-ffbf-45e2-9de3, c32
j-0cb203a0-44fd-46cd-b694). SGLANG_TPU_DSV41_MARKOV_DROP_UNUSED_W1_SLICE (off
by default) now removes that operand; the draft opt-out stays as a guard.

Here the stand-in lowering reproduces the discarded operand with a real
StableHLO module (argument uses), so the real ``_live_model_input_indices``,
``_retain_on_missing_input`` and the baked-placeholder retry run, for every
draft block bucket the c4 and c32 recipes warm (bs 1..64, width 5, verify rows
bs x 6):
- flag on, draft policy: no baking (engagement line ``used=False
  why=draft_program`` once per graph); env off: the every-input fallback, as
  without the flag; env on: plain pruning (the slice alone), no fallback;
- flag on, target policy: still bakes (a clean target-like graph);
- the abort's precondition with the opt-out disabled and the env off: the
  fallback drops the baked placeholders (with and without the P1a output);
  with the env on the baked draft prunes normally;
- flag off and env off: every model input, in registration order.

direct_compile imports torch_tpu, which CPU hosts lack: the checks run in a
child interpreter that stubs it.
"""

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=30, suite="stage-a-test-tpu-unit", chips=1)

import functools
import json
import os
import subprocess
import sys
import unittest

from sglang.test.test_utils import CustomTestCase

_CHILD_FLAG = "--bake-draft-child"
# Every draft block bucket the c4 / c32 recipes warm (block_compile_policy).
BUCKETS = (1, 2, 4, 8, 16, 32, 64)
WIDTH = 5  # draft_token_num; the verify rows are 1 + gamma = 6 per request
GAMMA = 5


def _child_main() -> None:
    import importlib.abc
    import importlib.machinery
    import logging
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

    sys.meta_path.insert(0, _StubFinder())
    try:
        import zstandard  # noqa: F401
    except ImportError:
        sys.modules["zstandard"] = mock.MagicMock(name="zstandard")

    import torch
    from jax._src.interpreters import mlir
    from jaxlib.mlir import ir
    from jaxlib.mlir.dialects import stablehlo
    from torch import nn
    from torch.utils._pytree import tree_leaves

    from sglang_tpu.compilation import baked_constants
    from sglang_tpu.compilation import direct_compile as dc
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.experimental.speculative.spec_ops import verify_tokens_of
    from sglang_tpu.models.deepseek_v41 import bake_small_constants as bsc
    from sglang_tpu.models.deepseek_v41 import direct_tracer
    from sglang_tpu.models.deepseek_v41 import markov_shard as ms

    lines = []

    class _Capture(logging.Handler):
        def emit(self, record):
            lines.append(record.getMessage())

    for name in (dc.__name__, bsc.__name__):
        logging.getLogger(name).addHandler(_Capture())
        logging.getLogger(name).setLevel(logging.INFO)

    bsc.DEVICE_TYPE = "cpu"
    bsc.tp_sizes = lambda: (1, 1)

    # --- stand-in TorchTPU: the deferred graph and its MLIR lowering ---------
    # read: placeholders a torch op consumed (lowered: MLIR argument uses);
    # required: placeholders the deferred graph references whose MLIR uses
    # lowering discards (the Markov op's w1 slice operand).
    read, required, placeholders = set(), set(), []

    class _Placeholder(torch.Tensor):
        @classmethod
        def __torch_function__(cls, func, types, args=(), kwargs=None):
            kwargs = kwargs or {}
            with torch._C.DisableTorchFunctionSubclass():
                out = func(*args, **kwargs)
            # Metadata (shape, size, dtype) is no read: no graph node, no use.
            if any(isinstance(v, torch.Tensor) for v in tree_leaves(out)):
                for value in tree_leaves((args, kwargs)):
                    if isinstance(value, _Placeholder):
                        read.add(id(value))
            return out

    def placeholder_like(tensor):
        value = tensor.detach().clone().as_subclass(_Placeholder)
        placeholders.append(value)
        return value

    class _Constant(torch.Tensor):
        pass

    def make_constant_tensor(host):
        return host.clone().as_subclass(_Constant)

    def build_mlir(result_tensors, graph_inputs):
        provided = {id(t) for t in graph_inputs}
        for value in placeholders:
            if id(value) in (read | required) and id(value) not in provided:
                shape = "x".join(map(str, value.shape))
                raise RuntimeError(
                    "build_mlir(): failed to validate and reorder inputs: identified "
                    f"an argument that was not provided: {shape}x{value.dtype}"
                )
        return SimpleNamespace(inputs=list(graph_inputs))

    def serialize_mlir_portable_artifact(lowered):
        # A real StableHLO module: argument i is used iff a torch op read it.
        count = len(lowered.inputs)
        used = [i for i, t in enumerate(lowered.inputs) if id(t) in read]
        args = ", ".join(f"%a{i}: tensor<1xf32>" for i in range(count))
        body, last = [], None
        for i in used:
            if last is None:
                last = f"%a{i}"
                continue
            body.append(f"%s{i} = stablehlo.add {last}, %a{i} : tensor<1xf32>")
            last = f"%s{i}"
        if last is None:
            body.append("%z = stablehlo.constant dense<0.0> : tensor<1xf32>")
            last = "%z"
        text = (
            f"module {{ func.func @main({args}) -> tensor<1xf32> {{ "
            + " ".join(body)
            + f" return {last} : tensor<1xf32> }} }}"
        )
        with mlir.make_ir_context():
            module = ir.Module.parse(text)
            return stablehlo.serialize_portable_artifact(
                module, stablehlo.get_current_version()
            )

    traversals = []

    class _Executable:
        def __init__(self, outputs):
            self.outputs = outputs

        def fingerprint_executable(self):
            return "fp"

        def subslice_origin(self):
            return None

    def traverse_and_compile(result_tensors, graph_inputs, **kwargs):
        # What the libtpu traversal receives: its arguments and its roots.
        traversals.append(
            dict(
                inputs={id(t) for t in graph_inputs},
                count=len(graph_inputs),
                result_shapes=[tuple(t.shape) for t in result_tensors],
            )
        )
        return SimpleNamespace(executable=_Executable(len(result_tensors)))

    launches = []

    def execute(executable, inputs):
        launches.append(list(inputs))
        return [torch.zeros(1) for _ in range(executable.outputs)]

    ttc = dc.tpu_torch_compile
    ttc.placeholder_like = placeholder_like
    ttc.make_constant_tensor = make_constant_tensor
    ttc.build_mlir = build_mlir
    ttc.serialize_mlir_portable_artifact = serialize_mlir_portable_artifact
    ttc.traverse_and_compile = traverse_and_compile
    ttc.execute = execute
    ttc.LoadedExecutableWithMetadata = type("Loaded", (), {})
    dc._is_tpu_tensor = lambda value: isinstance(value, torch.Tensor)
    # CPU tensors stand in for device tensors: none is host-resident here.
    dc._host_resident = lambda tensor: False
    dc.sync.synchronize = lambda *a, **k: None
    discover = direct_tracer.discover_extra_tensor_attrs
    direct_tracer.discover_extra_tensor_attrs = lambda model: discover(
        model, device_type="cpu"
    )

    # --- a DSpark-shaped draft model (DP8 per-device shapes, scaled down) ---
    hidden, vocab_shard, rank_dim, stages = 64, 32, 16, 3

    def param(*shape, dtype=torch.float32):
        return nn.Parameter(torch.rand(shape).to(dtype) + 0.5, requires_grad=False)

    def build_draft():
        model = nn.Module()
        model.stages = nn.ModuleList()
        for _ in range(stages):
            stage = nn.Module()
            stage.hc_attn_base = param(24)
            stage.hc_attn_scale = param(3)
            stage.self_attn = nn.Module()
            stage.self_attn.attn_sink = param(8)
            stage.self_attn.wq = nn.Module()
            stage.self_attn.wq.weight = param(hidden, hidden, dtype=torch.bfloat16)
            stage.self_attn.q_norm = nn.Module()
            stage.self_attn.q_norm.weight = param(hidden, dtype=torch.bfloat16)
            stage.mlp = nn.Module()
            stage.mlp.gate = nn.Module()
            stage.mlp.gate.e_score_correction_bias = param(16)
            # An alias path to a registered tensor (TopKConfig.correction_bias).
            stage.mlp.topk = SimpleNamespace(
                correction_bias=stage.mlp.gate.e_score_correction_bias
            )
            stage._input_layernorm_weight_bf16 = (
                torch.rand(hidden).to(torch.bfloat16) + 0.5
            )
            model.stages.append(stage)
        model.norm = nn.Module()
        model.norm.weight = param(hidden, dtype=torch.bfloat16)
        model.hc_head_base = param(4)
        model.lm_head = nn.Module()
        model.lm_head.weight = param(vocab_shard, hidden, dtype=torch.bfloat16)
        model.markov_head = nn.Module()
        model.markov_head.markov_w1 = nn.Module()
        model.markov_head.markov_w1.weight = param(
            vocab_shard * 8, rank_dim, dtype=torch.bfloat16
        )
        head = model.markov_head
        head.register_buffer(
            "_tpu_markov_w1_slice", torch.rand(vocab_shard, rank_dim).bfloat16()
        )
        head.register_buffer(
            "_tpu_markov_w2_slice", torch.rand(vocab_shard, rank_dim).bfloat16()
        )
        head.register_buffer("_tpu_markov_rank", torch.zeros(1, dtype=torch.int32))
        head.vocab_size = vocab_shard * 8
        setattr(head, ms._FEWER, True)  # DSPARK_MARKOV_FEWER_COLLECTIVES
        model.gamma = GAMMA
        setattr(model, bsc.LOADED_ATTR, True)
        return model

    def markov_op(*operands):
        """The FEWER_COLLECTIVES Markov op as lowered: it reads every operand
        except a w1 slice handed to it (only its shape is read in the JAX body,
        and keep_unused keeps it an operand; lowering drops its uses)."""
        w1_slice = getattr(markov_head_in_trace[0], ms._W1)
        reads = []
        for operand in operands:
            if operand is w1_slice:
                if isinstance(operand, _Placeholder):
                    required.add(id(operand))
            else:
                reads.append(operand)
        normed, prev, rank, w, w2, w1_full = reads
        base = normed.float() @ w.float().T
        latent = w1_full[prev.long().clamp(0, w1_full.shape[0] - 1)].float()
        bias = latent @ w2.float().T
        bs = prev.shape[0]
        score = base.view(bs, GAMMA, -1) + bias[:, None] + rank.float().sum()
        return torch.argmax(score, dim=-1).to(torch.int64)

    markov_head_in_trace = [None]

    def draft_forward(model, emits_verify_tokens):
        def fn(input_ids, hidden_states):
            bs = input_ids.shape[0] // WIDTH
            x = hidden_states
            for stage in model.stages:
                attn = stage.self_attn
                x = (x * stage._input_layernorm_weight_bf16).to(torch.bfloat16)
                x = (x @ attn.wq.weight.T * attn.q_norm.weight).to(torch.bfloat16)
                x = x + attn.attn_sink.sum().to(x.dtype)
                x = x + (stage.hc_attn_base.sum() * stage.hc_attn_scale.sum()).to(
                    x.dtype
                )
                x = x + stage.mlp.topk.correction_bias.sum().to(x.dtype)
            rows = x.view(bs, WIDTH, -1).reshape(bs * GAMMA, -1)
            normed = (rows * model.norm.weight + model.hc_head_base.sum()).to(
                torch.bfloat16
            )
            head = model.markov_head
            markov_head_in_trace[0] = head
            prev = input_ids.view(bs, WIDTH)[:, 0].to(torch.int32)
            drafts = ms.sharded_drafts(model, normed, prev)
            if not emits_verify_tokens:
                return (drafts,)
            # P1a: the draft program also returns verify_tokens_of(r, drafts).
            bonus = input_ids.reshape(bs, WIDTH)[:, 0]
            return (drafts, verify_tokens_of(bonus, drafts))

        return fn

    def target_forward(model):
        """A target-like program over the same model: reads every tensor,
        no Markov op (so no operand that lowering discards)."""

        def fn(input_ids, hidden_states):
            x = hidden_states
            for stage in model.stages:
                attn = stage.self_attn
                x = (x * stage._input_layernorm_weight_bf16).to(torch.bfloat16)
                x = (x @ attn.wq.weight.T * attn.q_norm.weight).to(torch.bfloat16)
                x = x + (attn.attn_sink.sum() + stage.mlp.topk.correction_bias.sum())
                x = (x + stage.hc_attn_base.sum() * stage.hc_attn_scale.sum()).to(
                    torch.bfloat16
                )
            head = model.markov_head
            x = (x * model.norm.weight + model.hc_head_base.sum()).to(torch.bfloat16)
            logits = x.float() @ model.lm_head.weight.float().T
            extra = (
                head.markov_w1.weight.float().sum()
                + getattr(head, ms._W1).float().sum()
                + getattr(head, ms._W2).float().sum()
                + getattr(head, ms._RANK).float().sum()
            )
            return (torch.argmax(logits + extra, dim=-1),)

        return fn

    def policy_for(model, *, draft):
        return SimpleNamespace(
            model_runner=SimpleNamespace(model=model, is_draft_worker=draft),
            name="draft/forward" if draft else "target/forward",
            spmd_safe=False,
            get_model_extra_tensor_attrs=lambda: (),
            direct_compile_bake_constants=None,
        )

    ms._build_op = lambda *key: markov_op
    torch.distributed.get_world_size = lambda *a, **k: 8

    def warm_buckets(
        *, draft, emits=True, opt_out=True, flag=True, target=False, drop=False
    ):
        """prepare_direct_compile + direct_compile as the DSV4.1 policy does,
        then the draft block warmup of every bucket."""
        model = build_draft()
        # SGLANG_TPU_DSV41_MARKOV_DROP_UNUSED_W1_SLICE, as prepare_markov_shard sets it.
        setattr(model.markov_head, ms._DROP, drop)
        policy = policy_for(model, draft=draft)
        with tpu_envs.SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS.override(flag):
            if not opt_out:
                # The pre-fix behaviour: the draft runner is not told apart.
                policy.model_runner.is_draft_worker = False
            direct_tracer.prepare_direct_compile(policy)
            policy.model_runner.is_draft_worker = draft
        compiled = dc.direct_compile(
            target_forward(model) if target else draft_forward(model, emits),
            specialization_key=lambda ids, h: tuple(ids.shape),
            model=model,
            model_extra_tensor_attrs=getattr(policy, "model_extra_tensor_attrs", ()),
            prune_unused_inputs=policy.direct_compile_prune_unused_inputs,
            bake_constants=policy.direct_compile_bake_constants,
            name=policy.name,
        )
        per_bucket = []
        for bs in BUCKETS:
            read.clear(), required.clear(), placeholders.clear()
            lines.clear(), traversals.clear(), launches.clear()
            ids = torch.arange(bs * WIDTH, dtype=torch.int64) % vocab_shard
            states = torch.rand(bs * WIDTH, hidden).to(torch.bfloat16)
            compiled(ids, states)
            artifact = compiled.cache[(bs * WIDTH,)]
            (traversal,) = traversals
            model_count = len(artifact.model_inputs)
            # placeholders[i] is model input i's (flat inputs start with them).
            baked_in_traversal = [
                item.name
                for item in artifact.baked_inputs
                if id(placeholders[item.index]) in traversal["inputs"]
            ]
            per_bucket.append(
                dict(
                    bs=bs,
                    baked=len(artifact.baked_inputs),
                    model_inputs=model_count,
                    model_input_names=[
                        source[1] if source[0] == "module" else source[-1]
                        for source in artifact.model_input_sources
                    ],
                    traversal_inputs=traversal["count"],
                    baked_placeholders_in_traversal=baked_in_traversal,
                    verify_rows_output=(bs * (GAMMA + 1),)
                    in traversal["result_shapes"],
                    bound=len(launches[0]),
                    retain_lines=[l for l in lines if "retaining" in l],
                    bake_lines=[l for l in lines if "bake_small_constants" in l],
                )
            )
            baked_constants.reset()
        total = len(
            {
                id(t)
                for t in (
                    *dict(model.named_parameters(remove_duplicate=False)).values(),
                    *dict(model.named_buffers(remove_duplicate=False)).values(),
                    *(s._input_layernorm_weight_bf16 for s in model.stages),
                )
            }
        )
        registered = {}
        for name, tensor in (
            *model.named_parameters(remove_duplicate=False),
            *model.named_buffers(remove_duplicate=False),
        ):
            registered.setdefault(id(tensor), name)
        extras = getattr(policy, "model_extra_tensor_attrs", ())
        seen = set(registered)
        for path in extras:
            tensor = functools.reduce(getattr, path.split("."), model)
            if id(tensor) not in seen:
                seen.add(id(tensor))
                registered[id(tensor)] = path.rsplit(".", 1)[-1]
        return dict(
            every_input_in_order=list(registered.values()),
            buckets=per_bucket,
            total_model_tensors=total,
            policy_bakes=policy.direct_compile_bake_constants is not None,
            refusal=getattr(model, "_derived_weight_cache_error", None),
        )

    bsc.reset_logged()
    all_lines = []
    capture_all = logging.Handler()
    capture_all.emit = lambda record: all_lines.append(record.getMessage())
    logging.getLogger(bsc.__name__).addHandler(capture_all)

    result = dict(
        draft=warm_buckets(draft=True, drop=True),
        draft_again=warm_buckets(draft=True, drop=True),
        draft_baked=warm_buckets(draft=True, opt_out=False, drop=True),
        draft_baked_no_p1a=warm_buckets(
            draft=True, emits=False, opt_out=False, drop=True
        ),
        draft_env_off=warm_buckets(draft=True),
        draft_baked_env_off=warm_buckets(draft=True, opt_out=False),
        draft_baked_env_off_no_p1a=warm_buckets(draft=True, emits=False, opt_out=False),
        target=warm_buckets(draft=False, target=True),
        opt_out_lines=[l for l in all_lines if "why=draft_program" in l],
    )
    all_lines.clear()
    result.update(
        flag_off_draft=warm_buckets(draft=True, flag=False),
        flag_off_target=warm_buckets(draft=False, flag=False, target=True),
        flag_off_lines=[l for l in all_lines if "bake_small_constants" in l],
    )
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


class TestBakeDraftProgram(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.result = _run_child()

    def _buckets(self, arm):
        buckets = self.result[arm]["buckets"]
        self.assertEqual([b["bs"] for b in buckets], list(BUCKETS))
        return buckets

    def test_draft_does_not_bake_nor_take_the_fallback(self):
        arm = self.result["draft"]
        self.assertFalse(arm["policy_bakes"])
        # Only the target's model refuses online updates for L2.
        self.assertNotIn("SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS", arm["refusal"] or "")
        for bucket in self._buckets("draft"):
            with self.subTest(bs=bucket["bs"]):
                self.assertEqual(bucket["baked"], 0)
                self.assertTrue(bucket["verify_rows_output"])
                # The Markov op no longer takes the unread w1 slice: plain
                # pruning drops the slice alone, no fallback.
                self.assertEqual(bucket["retain_lines"], [])
                self.assertNotIn(
                    "markov_head._tpu_markov_w1_slice", bucket["model_input_names"]
                )
                self.assertEqual(bucket["model_inputs"], arm["total_model_tensors"] - 1)
                self.assertEqual(bucket["bound"], bucket["traversal_inputs"])

    def test_env_off_takes_the_every_input_fallback(self):
        # MARKOV_DROP_UNUSED_W1_SLICE off: as today without L2 (c4 pair #6: boots).
        arm = self.result["draft_env_off"]
        for bucket in self._buckets("draft_env_off"):
            with self.subTest(bs=bucket["bs"]):
                (line,) = bucket["retain_lines"]
                self.assertIn(
                    f"retaining all {arm['total_model_tensors']} model inputs", line
                )
                self.assertIn("32x16xtorch.bfloat16", line)

    def test_baked_draft_env_on_prunes_normally(self):
        # Were the draft to bake (opt-out disabled), with the env on the
        # fallback no longer runs.
        for arm in ("draft_baked", "draft_baked_no_p1a"):
            total = self.result[arm]["total_model_tensors"]
            for bucket in self._buckets(arm):
                with self.subTest(arm=arm, bs=bucket["bs"]):
                    self.assertGreater(bucket["baked"], 0)
                    self.assertEqual(bucket["retain_lines"], [])
                    self.assertEqual(bucket["baked_placeholders_in_traversal"], [])
                    self.assertEqual(
                        bucket["model_inputs"], total - bucket["baked"] - 1
                    )

    def test_opt_out_line_once_per_graph(self):
        self.assertEqual(len(self.result["opt_out_lines"]), 1)
        self.assertIn(
            "site=bake_small_constants used=False why=draft_program "
            "graph=draft/forward",
            self.result["opt_out_lines"][0],
        )

    def test_baked_draft_env_off_drops_baked_placeholders(self):
        # The abort's precondition (c4 j-09c7ae11, c32 j-0cb203a0): the draft
        # bakes, the fallback retains only the device inputs, and the traversal
        # gets none of the baked placeholders, with (P1a) and without the
        # verify-rows cat output.
        for arm, p1a in (
            ("draft_baked_env_off", True),
            ("draft_baked_env_off_no_p1a", False),
        ):
            total = self.result[arm]["total_model_tensors"]
            for bucket in self._buckets(arm):
                with self.subTest(arm=arm, bs=bucket["bs"]):
                    self.assertGreater(bucket["baked"], 0)
                    self.assertEqual(bucket["verify_rows_output"], p1a)
                    (line,) = bucket["retain_lines"]
                    self.assertIn(
                        f"retaining {total - bucket['baked']}/{total} model inputs",
                        line,
                    )
                    self.assertIn("discarded by MLIR lowering", line)
                    self.assertEqual(bucket["baked_placeholders_in_traversal"], [])
                    self.assertEqual(bucket["model_inputs"], total - bucket["baked"])

    def test_target_still_bakes(self):
        arm = self.result["target"]
        self.assertTrue(arm["policy_bakes"])
        self.assertIn("SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS", arm["refusal"])
        for bucket in self._buckets("target"):
            with self.subTest(bs=bucket["bs"]):
                self.assertGreater(bucket["baked"], 0)
                self.assertEqual(bucket["retain_lines"], [])
                self.assertEqual(bucket["baked_placeholders_in_traversal"], [])
                self.assertEqual(
                    bucket["model_inputs"],
                    arm["total_model_tensors"] - bucket["baked"],
                )
                self.assertTrue(
                    any("used=True" in l for l in bucket["bake_lines"]),
                    bucket["bake_lines"],
                )

    def test_l2_off_env_off_input_list_unchanged(self):
        # L2 off, MARKOV_DROP_UNUSED_W1_SLICE off: every model input, in
        # registration order, as before either change.
        arm = self.result["flag_off_draft"]
        for bucket in self._buckets("flag_off_draft"):
            with self.subTest(bs=bucket["bs"]):
                self.assertEqual(
                    bucket["model_input_names"], arm["every_input_in_order"]
                )
                (line,) = bucket["retain_lines"]
                self.assertIn("retaining all", line)

    def test_flag_off_bakes_nothing(self):
        for arm in ("flag_off_draft", "flag_off_target"):
            with self.subTest(arm=arm):
                result = self.result[arm]
                self.assertFalse(result["policy_bakes"])
                self.assertNotIn(
                    "SGLANG_TPU_DSV41_BAKE_SMALL_CONSTANTS", result["refusal"] or ""
                )
                for bucket in self._buckets(arm):
                    self.assertEqual(bucket["baked"], 0)
                    self.assertEqual(bucket["bake_lines"], [])
        self.assertEqual(self.result["flag_off_lines"], [])


if __name__ == "__main__":
    if _CHILD_FLAG in sys.argv:
        _child_main()
    else:
        unittest.main()
