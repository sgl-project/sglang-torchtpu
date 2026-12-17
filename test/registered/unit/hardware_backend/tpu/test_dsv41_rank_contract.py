# SPDX-License-Identifier: Apache-2.0
"""DeepSeek-V4.1 rank-int contract (CPU).

Shared compilation ships one graph to every rank, so a rank read as a Python int
inside the traced forward bakes rank 0's value into rank 1's program. Two checks:

(a) A static AST ratchet over the modules the DSV4.1 forward reaches (SCOPE, plus
    the forward-path functions of large core layers in FUNCTION_SCOPE). It lists
    every read of a rank value: ``*_rank`` / ``rank`` / ``rank_in_group``
    attributes, PP predicates (``is_first_rank`` / ``is_last_rank``),
    ``getattr`` with a rank name, a module or imported RANK constant or an
    f-string, ``dist.get_rank`` / ``get_*_rank`` and rank helpers
    (``get_group_rank_size``, ``dp_slot_in``, ...), through ``import ... as``
    aliases. Matrix ranks (``q_lora_rank``, ``markov_rank``) are not ranks. Each
    read needs an ALLOW entry with its count and category:

    - load: runs at load or construction, outside any trace;
    - host: eager per-step host bookkeeping, outside the trace;
    - hooked-away: core's read is in traced code, but a TPU hook replaces the
      function (``hook`` must exist and be referenced: registered or called);
    - lifted: the rank comes from the lifted rank tensor or a per-rank buffer
      (data, not an int);
    - invariant: the value is the same on every rank of a served config
      (``enforced_by`` must exist and be referenced; None marks a known gap,
      pinned in KNOWN_GAPS);
    - pair-invariant: attention-DP ranks and DP slots, equal on both ranks of a
      pair (across groups they differ exactly as under TP1 DP8);
    - unused: the read does not feed a value (``_, size = ...``);
    - unreached: the read sits behind a branch or caller TPU DSV4.1 never takes.

    The ratchet fails on an unclassified read, on a count change and on a stale
    entry (one whose read is gone). Limit: a call from traced code into a helper
    already classified "load" adds no read; reviewers must check new callers.

(b) A dynamic poison check: rank values are replaced by an int subclass (and
    group objects by stand-ins whose ``rank`` / ``rank_in_group`` are poisoned)
    that raises on __index__, __int__, __eq__, __hash__, __bool__, comparisons,
    arithmetic and str while armed. The traced paths that CPU can run are traced
    (JAX: jax.make_jaxpr) or called with the poison armed: the vocab-parallel
    head (tp=8) and Markov drafts, DecoderTail.global_ids and the bound
    attention sinks. Uses at load
    (before arming) are allowed. Negative controls show the poison fires.
    Limit: C code reads an int subclass's value without a dunder, so a bare
    index or slice bound (``x[rank]``), ``range(rank)``, ``operator.index``,
    ``torch.tensor(rank)`` / ``torch.full(..., rank)``, ``narrow`` / ``select``
    and ``jnp.asarray(rank)`` are not caught here; the ratchet still lists the
    read. Arithmetic on the rank (``rank * n``), comparisons, hashing, bool()
    and int()/float()/str() are caught. The JAX part needs jax (skipped without).

SCOPE leaves out modules the static import closure reaches but the DSV4.1
forward does not trace: compile policies (host precompile drivers), disaggregation and
other models' packages.
"""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=60, suite="base-a-test-cpu")

import ast
import collections
import contextlib
import importlib.util
import os
import re
import subprocess
import sys
import textwrap
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.test.test_utils import CustomTestCase

ROOT = Path(__file__).resolve().parents[5]

SCOPE = (
    "sglang_tpu/models/deepseek_v41/**/*.py",
    "sglang_tpu/experimental/speculative/dspark/**/*.py",
    "sglang_tpu/attn_tp_runtime.py",
    "sglang_tpu/experimental/speculative/*.py",
    "sglang_tpu/hooks/dsv4.py",
    "python/sglang/srt/models/deepseek_v4*.py",
    "python/sglang/srt/models/dspark.py",
    "python/sglang/srt/models/deepseek_v2.py",  # DeepseekV2MoE, decoder mixins
    "python/sglang/srt/models/deepseek_common/**/*.py",
    "python/sglang/srt/layers/engram.py",
    "python/sglang/srt/layers/attention/dsv4/dsv41_sparse.py",
    # Shared TPU modules on the DSV4.1 forward / weight path.
    "sglang_tpu/fp8_linear.py",
    "sglang_tpu/fp4_moe.py",
    "sglang_tpu/fp8_moe.py",
    "sglang_tpu/w4a16_moe.py",
    "sglang_tpu/moe/**/*.py",
    "sglang_tpu/dsv4_mxfp4_moe.py",
    "sglang_tpu/dsv4_mxfp4_k32z.py",
    "sglang_tpu/top_k.py",
    "sglang_tpu/rank_local.py",
    "sglang_tpu/compilation/compiled_forward_shim.py",
)

# Large shared core layers: only their functions on the DSV4.1 traced forward
# (each must exist; a rename fails test_function_scope_exists). Helpers they
# call outside this list are not ratcheted.
FUNCTION_SCOPE = {
    "python/sglang/srt/layers/linear.py": (
        "ColumnParallelLinear.forward",
        "RowParallelLinear.forward",
    ),
    "python/sglang/srt/layers/dp_attention.py": (
        "dp_gather_slot",
        "dp_slot_in",
        "get_dp_local_info",
        "_dp_gather",
        "_dp_gather_via_all_reduce",
        "_dp_gather_tpu_all_reduce",
        "_dp_gather_via_all_gather",
        "_dp_gather_via_all_gatherv",
        "dp_gather_partial",
        "dp_gather_replicate",
        "dp_scatter",
        "dp_reduce_scatter_tensor",
        "attn_tp_all_reduce",
        "_rank_tensor",
        "attn_rank0_scale",
    ),
    "python/sglang/srt/layers/logits_processor.py": (
        "LogitsProcessor.forward",
        "LogitsProcessor._get_logits",
        "LogitsMetadata.compute_dp_attention_metadata",
    ),
}

# Every ``.rank`` load counts, whatever its object is called (a group held in
# ``g`` or ``ps._TP`` is still a group); a non-rank ``.rank`` gets a load entry.
RANK_ATTRS = frozenset(
    {
        "attn_tp_rank",
        "tp_rank",
        "attn_dp_rank",
        "attn_cp_rank",
        "moe_ep_rank",
        "pp_rank",
        "rank_in_group",
        "rank",
    }
)
# get_rank, get_attention_tp_rank, get_tensor_model_parallel_rank, ...
RANK_GETTER = re.compile(r"^get_(?:\w+_)?rank$")
# Calls that return a rank, a (rank, size) pair or a rank-derived slot.
RANK_CALLS = frozenset(
    {"get_group_rank_size", "dp_slot_in", "dp_gather_slot", "derive_attention_ranks"}
)
RANK_PREDICATES = frozenset({"is_first_rank", "is_last_rank"})


def _is_rank_name(name: str) -> bool:
    """A parallel-rank attribute name: RANK_ATTRS or any ``*_rank``; LoRA and
    q/kv matrix ranks (``q_lora_rank``) are not parallel ranks."""
    if name in RANK_ATTRS:
        return True
    return name.endswith("_rank") and not MATRIX_RANK.search(name)


# q_lora_rank, kv_lora_rank, markov_rank: matrix ranks, not parallel ranks.
MATRIX_RANK = re.compile(r"lora|^markov_rank$", re.I)


def _is_rank_getattr_name(name: str) -> bool:
    """getattr's attribute: a rank name, f"..._rank", or a RANK constant."""
    if MATRIX_RANK.search(name):
        return False
    bare = name.strip("'\"")
    if bare in RANK_ATTRS or bare.endswith("rank") or bare == "rank_in_group":
        return True
    return (name.isupper() and "RANK" in name) or name.endswith("RANK_ATTR")


DIST_MODULES = frozenset({"torch.distributed"})


def _scope_files():
    files = set()
    for pattern in SCOPE:
        files.update(ROOT.glob(pattern))
    return sorted(files)


class _Scanner(ast.NodeVisitor):
    """Collects (qualname, symbol, line) for every rank read in one module."""

    def __init__(self, tree):
        self.reads = []
        self.stack = []
        self.dist_aliases = set(DIST_MODULES)  # names bound to torch.distributed
        self.getter_aliases = {}  # local name -> imported getter name
        self.aliases = {}  # local name -> imported name (``import`` / ``from`` as)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for a in node.names:
                    if a.name in DIST_MODULES:
                        self.dist_aliases.add(a.asname or a.name)
                    if a.asname:
                        self.aliases[a.asname] = a.name
            elif isinstance(node, ast.ImportFrom):
                for a in node.names:
                    full = f"{node.module}.{a.name}" if node.module else a.name
                    if full in DIST_MODULES:
                        self.dist_aliases.add(a.asname or a.name)
                    elif RANK_GETTER.match(a.name):
                        self.getter_aliases[a.asname or a.name] = a.name
                    if a.asname:
                        self.aliases[a.asname] = a.name
        # Module-level string constants, for getattr(x, _RANK_ATTR).
        self.str_consts = {}
        for node in tree.body:
            if isinstance(node, ast.Assign) and isinstance(node.value, ast.Constant):
                if isinstance(node.value.value, str):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            self.str_consts[target.id] = node.value.value

    def _resolved(self, expr) -> str:
        """``expr`` as text, its leading name replaced by what it aliases."""
        text = ast.unparse(expr)
        head = expr
        while isinstance(head, (ast.Attribute, ast.Call, ast.Subscript)):
            head = head.func if isinstance(head, ast.Call) else head.value
        if isinstance(head, ast.Name) and head.id in self.aliases:
            text = self.aliases[head.id] + text[len(head.id) :]
        return text

    def _add(self, node, symbol):
        self.reads.append((".".join(self.stack) or "<module>", symbol, node.lineno))

    def _scoped(self, node):
        self.stack.append(node.name)
        self.generic_visit(node)
        self.stack.pop()

    visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scoped

    def visit_Attribute(self, node):
        if isinstance(node.ctx, ast.Load):
            if _is_rank_name(node.attr) or node.attr in RANK_PREDICATES:
                self._add(node, node.attr)
            elif node.attr == "get_rank":
                if ast.unparse(node.value) in self.dist_aliases:
                    self._add(node, "get_rank")
                else:
                    self._add(node, f"{self._resolved(node.value)}.get_rank")
            elif RANK_GETTER.match(node.attr) or node.attr in RANK_CALLS:
                self._add(node, node.attr)
        self.generic_visit(node)

    def visit_Name(self, node):
        if isinstance(node.ctx, ast.Load):
            if node.id in self.getter_aliases:
                self._add(node, self.getter_aliases[node.id])
            elif self.aliases.get(node.id, node.id) in RANK_CALLS:
                self._add(node, self.aliases.get(node.id, node.id))

    def visit_Call(self, node):
        func = node.func
        if isinstance(func, ast.Name) and func.id == "getattr" and len(node.args) >= 2:
            arg, name = node.args[1], None
            if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                name = arg.value
            elif isinstance(arg, ast.Name):
                name = self.str_consts.get(arg.id, arg.id)
            elif isinstance(arg, ast.Attribute):  # an imported constant
                name = arg.attr
            elif isinstance(arg, ast.JoinedStr):  # f"{x}_rank"
                name = ast.unparse(arg)
            if name and _is_rank_getattr_name(name):
                self._add(node, f"getattr:{name}")
        self.generic_visit(node)


def scan_source(source: str):
    tree = ast.parse(source)
    scanner = _Scanner(tree)
    scanner.visit(tree)
    return scanner.reads


def scan_scope():
    """{(relpath, qualname, symbol): [lines]} over SCOPE."""
    found = collections.defaultdict(list)
    for path in _scope_files():
        rel = path.relative_to(ROOT).as_posix()
        for qualname, symbol, line in scan_source(path.read_text()):
            found[(rel, qualname, symbol)].append(line)
    for rel, functions in FUNCTION_SCOPE.items():
        for qualname, symbol, line in scan_source((ROOT / rel).read_text()):
            if any(qualname == f or qualname.startswith(f + ".") for f in functions):
                found[(rel, qualname, symbol)].append(line)
    # PP predicates are one invariant per file (qualname "*").
    merged = collections.defaultdict(list)
    for (rel, qualname, symbol), lines in found.items():
        key = (
            (rel, "*", symbol) if symbol in RANK_PREDICATES else (rel, qualname, symbol)
        )
        merged[key].extend(lines)
    return merged


Entry = collections.namedtuple(
    "Entry", "category count reason hook enforced_by", defaults=(None, None)
)

V4 = "python/sglang/srt/models/deepseek_v4.py"
DSPARK = "python/sglang/srt/models/deepseek_v4_dspark.py"
D41 = "sglang_tpu/models/deepseek_v41/"
CP_REFUSAL = "sglang_tpu/tpu_platform.py:_PREFILL_CP_ARCHITECTURES"
TBO_REFUSAL = D41 + "attention_tp.py:_refuse_two_batch_overlap"
MOE_PATH_REFUSAL = D41 + "attention_tp.py:_refuse_rank_indexed_moe_paths"
BACKEND_CP_REFUSAL = D41 + "attention_backend.py:_check_supported"
MAX_LEN_REFUSAL = (
    "sglang_tpu/compilation/compiled_forward_shim.py:_dp_attn_compute_padding"
)
PP_RULE = BACKEND_CP_REFUSAL  # pp_size == 1 (and CP / DCP 1)

ALLOW = {
    # Core DeepSeek-V4 model.
    (V4, "MqaAttentionBase.__init__", "attn_tp_rank"): Entry(
        "load", 1, "constructor; traced users go through the sink/head hooks"
    ),
    (V4, "MqaAttentionBase._local_attn_sink", "attn_tp_rank"): Entry(
        "hooked-away",
        1,
        "the lazy first call slices by the int rank; the bound buffer makes the "
        "slice branch dead (the read itself is unused)",
        hook=D41 + "attention_tp.py:bind_local_attn_sinks",
    ),
    (V4, "MqaAttentionBase.maybe_use_decode_attn_tp", "attn_tp_rank"): Entry(
        "invariant",
        1,
        "CP decode attention TP needs attn_cp_size > 1; TPU refuses prefill CP "
        "for DeepseekV4 (ctx.is_enabled is False)",
        enforced_by=CP_REFUSAL,
    ),
    (V4, "DeepseekV4Model._forward_layers_hc_pre_from_prev", "attn_cp_rank"): Entry(
        "invariant",
        1,
        "attn_cp_rank is 0 on every rank at attn_cp_size 1",
        enforced_by=CP_REFUSAL,
    ),
    (V4, "DeepseekV4Model._forward_layers_tbo", "attn_dp_rank"): Entry(
        "invariant",
        1,
        "prefill two-batch overlap; refused under attention TP",
        enforced_by=TBO_REFUSAL,
    ),
    (V4, "DeepseekV4Model._forward_layers_tbo", "attn_tp_rank"): Entry(
        "invariant",
        1,
        "prefill two-batch overlap; refused under attention TP",
        enforced_by=TBO_REFUSAL,
    ),
    # Core DSpark draft.
    (DSPARK, "DSparkV4MarkovHead.configure_tp_shard", "rank"): Entry(
        "load", 1, "draft load (post_load_weights), logging only"
    ),
    # sglang_tpu DSV4.1 package.
    (D41 + "attention_tp.py", "bind_local_attn_sinks", "attn_tp_rank"): Entry(
        "load", 1, "builds the sink buffers eagerly after load"
    ),
    (D41 + "engram_hbm.py", "_parallel_ranks", "get_rank"): Entry(
        "load", 1, "prepare_engram_hbm's table shard choice at load"
    ),
    (D41 + "expert_layout.py", "tag_target_layers", "moe_ep_rank"): Entry(
        "load", 1, "expert layout tagging at load"
    ),
    (D41 + "fused_ep_op.py", "prepare_model_for_dsv41_fused_ep", "moe_ep_rank"): Entry(
        "load", 1, "fused-EP preparation; the traced rank is rank_local.traced_rank"
    ),
    (
        D41 + "loader.py",
        "DSV41RunaiModelStreamerLoader._get_all_weights",
        "moe_ep_rank",
    ): Entry("load", 1, "weight loading"),
    (D41 + "loader.py", "DSV41RunaiModelStreamerLoader._split_kept", "tp_rank"): Entry(
        "load", 1, "weight loading"
    ),
    (D41 + "loader.py", "_draft_ep_local_names", "moe_ep_rank"): Entry(
        "load", 1, "draft weight loading"
    ),
    (D41 + "engram_tp8_split.py", "prepare_model", "get_rank"): Entry(
        "load",
        1,
        "Engram wkv column slices at load (the rank picks a host copy; the gate "
        "reads the mesh axis index in-trace)",
    ),
    (D41 + "engram_tp8_split.py", "split_reason", "attn_tp_rank"): Entry(
        "load",
        2,
        "load-time check that the attention-TP rank tensor the gate takes is the "
        "world rank (comparison + refusal message)",
    ),
    (D41 + "engram_tp8_split.py", "split_reason", "get_rank"): Entry(
        "load", 2, "the same load-time check's other side"
    ),
    (D41 + "markov_shard.py", "prepare_markov_shard", "get_rank"): Entry(
        "load", 1, "Markov shard buffers at load (the rank becomes a buffer)"
    ),
    (D41 + "vocab_parallel_head.py", "shard_lm_head", "get_rank"): Entry(
        "load", 1, "head shard at load"
    ),
    (D41 + "vocab_parallel_head.py", "shard_lm_head", "tp_rank"): Entry(
        "load", 2, "head shard ownership check at load"
    ),
    # Shared TPU modules.
    ("sglang_tpu/fp8_linear.py", "_layer_tp_rank", "getattr:tp_rank"): Entry(
        "load",
        1,
        "callers are compute_tpu_fp8_linear_scale_shape and "
        "_requantize_tpu_block_fp8_to_channelwise (weight processing)",
    ),
    ("sglang_tpu/fp8_linear.py", "_layer_tp_rank", "tp_rank"): Entry(
        "load", 1, "as above"
    ),
    ("sglang_tpu/moe/ep_rank.py", "traced_moe_ep_rank", "tp_rank"): Entry(
        "lifted", 1, "expected rank passed to get_traced_rank (returns the tensor)"
    ),
    ("sglang_tpu/moe/ep_rank.py", "traced_moe_ep_rank", "get_traced_rank"): Entry(
        "lifted", 2, "the platform's lifted rank tensor (None when not lifted)"
    ),
    ("sglang_tpu/rank_local.py", "traced_rank", "get_rank"): Entry(
        "lifted", 1, "the rank-input check outside dynamo; returns the rank tensor"
    ),
    ("sglang_tpu/rank_local.py", "rank_slice", "get_rank"): Entry(
        "lifted",
        1,
        "reached only with the rank input active (the untraced path returns "
        "first): validates the rank order; the slice uses the lifted tensor",
    ),
    (
        "sglang_tpu/compilation/compiled_forward_shim.py",
        "_dp_attn_compute_padding",
        "attn_dp_rank",
    ): Entry(
        "host",
        1,
        "per-step bucket padding on the host, before the compiled call; both "
        "ranks of a pair have the same attn_dp_rank",
    ),
    (
        "sglang_tpu/experimental/speculative/base_spec_worker.py",
        "TpuSpecWorker._tp_target_draws_ctx",
        "attn_dp_rank",
    ): Entry(
        "host",
        1,
        "the group-deterministic draw's stream key, a host int (every rank of a "
        "TP group has the same attn_dp_rank, 0 under the TP8 layout, so they draw "
        "the same tokens)",
    ),
    (D41 + "expert_layout.py", "place_expert_ids", "getattr:_dsv41_layout_rank"): Entry(
        "load", 1, "AROUND the expert weight loader"
    ),
    (D41 + "expert_layout.py", "placed_layers", "getattr:_dsv41_layout_rank"): Entry(
        "load",
        1,
        "the loader's fetch plan at load; tests the tag's presence (is not None), "
        "never its value",
    ),
    (
        D41 + "expert_layout.py",
        "permute_local_expert_routers",
        "getattr:_dsv41_layout_rank",
    ): Entry(
        "load",
        2,
        "after-load router permutation; a presence test plus the value in a "
        "refusal message, never in a traced graph",
    ),
    (
        D41 + "fused_ep_op.py",
        "apply_fused_ep",
        "getattr:_tpu_dsv41_fused_ep_ep_rank",
    ): Entry(
        "lifted",
        1,
        "the int is the expected rank for _rank_operand, which returns the "
        "traced rank tensor (or the per-rank rank buffer)",
    ),
    (D41 + "markov_shard.py", "sharded_drafts", "getattr:_tpu_markov_rank"): Entry(
        "lifted", 1, "the registered int32 rank buffer (a graph input)"
    ),
    (
        D41 + "markov_shard.py",
        "refresh_markov_shard",
        "getattr:_tpu_markov_rank",
    ): Entry("load", 1, "weight refresh, eager"),
    (
        "sglang_tpu/fp8_linear.py",
        "_requantize_tpu_block_fp8_to_channelwise",
        "getattr:tpu_fp8_output_tp_rank",
    ): Entry("load", 1, "weight processing"),
    ("sglang_tpu/fp8_linear.py", "_layer_tp_rank", "get_group_rank_size"): Entry(
        "load", 1, "as _layer_tp_rank above"
    ),
    (
        "sglang_tpu/fp4_moe.py",
        "apply_tpu_nvfp4_moe",
        "getattr:_tpu_oneshot_rank",
    ): Entry("lifted", 1, "the registered int32 one-shot rank buffer (a graph input)"),
    ("sglang_tpu/fp4_moe.py", "apply_tpu_nvfp4_moe", "moe_ep_rank"): Entry(
        "lifted",
        1,
        "mask_tpu_moe_non_local_experts takes traced_ep_rank when the rank is "
        "lifted; the int is the untraced fallback",
    ),
    ("sglang_tpu/fp8_moe.py", "apply_tpu_fp8_moe", "moe_ep_rank"): Entry(
        "lifted",
        1,
        "moe_ep_rank * num_local_experts goes to fused_moe_op."
        "_resolve_expert_group_offset, which substitutes the traced rank tensor",
    ),
    ("sglang_tpu/w4a16_moe.py", "apply_tpu_w4a16_moe", "moe_ep_rank"): Entry(
        "lifted", 1, "as apply_tpu_fp8_moe (_resolve_expert_group_offset)"
    ),
    (
        "sglang_tpu/moe/pallas/fused_moe_decode/fused_moe_decode_op.py",
        "_prepare_fp8_routed_experts",
        "moe_ep_rank",
    ): Entry("load", 1, "layer preparation"),
    (
        "sglang_tpu/moe/pallas/fused_moe_decode/fused_moe_decode_op.py",
        "prepare_moe_layer_for_fused_decode",
        "moe_ep_rank",
    ): Entry("load", 1, "layer preparation"),
    (
        "sglang_tpu/moe/pallas/fused_moe_rs_op.py",
        "prepare_fused_moe_rs",
        "moe_ep_rank",
    ): Entry("load", 1, "layer preparation"),
    (
        "sglang_tpu/moe/pallas/fused_moe_rs_op.py",
        "prepare_fused_moe_rs",
        "tp_rank",
    ): Entry("load", 1, "layer preparation (registers the rank buffer)"),
    (
        "sglang_tpu/moe/pallas/moe_tp_decode/op.py",
        "prepare_moe_tp_decode",
        "tp_rank",
    ): Entry("load", 1, "layer preparation"),
    (
        "sglang_tpu/moe/pallas/moe_tp_decode/op.py",
        "apply_moe_tp_decode",
        "tp_rank",
    ): Entry(
        "lifted",
        1,
        "expected rank for traced_rank; the fallback is the _fmt_rank buffer",
    ),
    (
        "python/sglang/srt/models/deepseek_common/decoder_swa_bounded_replay.py",
        "late_layer_dp_counts",
        "attn_dp_rank",
    ): Entry(
        "hooked-away",
        1,
        "AROUND hook returns the shared decoder bucket, never calls core",
        hook=D41 + "decoder_replay.py:lockstep_late_layer_dp_counts",
    ),
    (
        "python/sglang/srt/models/deepseek_common/decoder_swa_bounded_replay.py",
        "enter_late_layer_dp",
        "attn_dp_rank",
    ): Entry(
        "hooked-away",
        1,
        "AROUND hook returns None (the backend keeps MAX_LEN), never calls core",
        hook=D41 + "decoder_replay.py:keep_backend_late_layer_dp",
    ),
    (
        "python/sglang/srt/models/deepseek_common/moe_transport.py",
        "MoeRowTransport.return_output",
        "attn_cp_rank",
    ): Entry(
        "invariant", 1, "attn_cp_rank is 0 at attn_cp_size 1", enforced_by=CP_REFUSAL
    ),
    (
        "python/sglang/srt/models/deepseek_common/moe_transport.py",
        "_tbo_gather_moe_input",
        "attn_tp_rank",
    ): Entry("invariant", 1, "TBO path (CUDA streams)", enforced_by=TBO_REFUSAL),
    (
        "python/sglang/srt/models/deepseek_common/moe_transport.py",
        "_tbo_gather_moe_input",
        "rank_in_group",
    ): Entry("invariant", 1, "TBO path (CUDA streams)", enforced_by=TBO_REFUSAL),
    (
        "python/sglang/srt/models/deepseek_common/moe_transport.py",
        "MoeRowTransport.__init__",
        "attn_tp_rank",
    ): Entry(
        "invariant",
        1,
        "per-forward transport; the attention-TP a2a scatter picks chunk [rank] "
        "when attn_scatter is True. Off-CUDA the only constructor is "
        "NonCudaDecoderMixin._run_moe_ffn_dp_sync, which leaves attn_scatter to "
        "the default (needs a non-'none' MoE a2a backend, refused under "
        "attention TP); "
        "the explicit attn_scatter of deepseek_v4_boundary.MoeTransport is CUDA "
        "only and False for the 'none'-backend row plan "
        "(TestMoeTransportUnderAttnTp)",
        enforced_by=MOE_PATH_REFUSAL,
    ),
    # Core shared layers (FUNCTION_SCOPE).
    ("python/sglang/srt/layers/dp_attention.py", "dp_slot_in", "dp_gather_slot"): Entry(
        "pair-invariant", 1, "the DP slot: the same on both ranks of a pair"
    ),
    (
        "python/sglang/srt/layers/dp_attention.py",
        "dp_gather_slot",
        "attn_dp_rank",
    ): Entry(
        "pair-invariant",
        1,
        "the same on both ranks of a pair; across groups as under TP1 DP8",
    ),
    ("python/sglang/srt/layers/dp_attention.py", "dp_gather_slot", "tp_rank"): Entry(
        "invariant",
        1,
        "elastic world-group gather (EP join) only; elastic EP refused under "
        "attention TP",
        enforced_by=MOE_PATH_REFUSAL,
    ),
    (
        "python/sglang/srt/layers/dp_attention.py",
        "get_dp_local_info",
        "dp_slot_in",
    ): Entry("pair-invariant", 1, "the DP slot: the same on both ranks of a pair"),
    (
        "python/sglang/srt/layers/dp_attention.py",
        "_dp_gather_via_all_gatherv",
        "dp_slot_in",
    ): Entry("pair-invariant", 1, "the DP slot: the same on both ranks of a pair"),
    (
        "python/sglang/srt/layers/dp_attention.py",
        "_dp_gather_via_all_reduce",
        "attn_tp_rank",
    ): Entry(
        "invariant",
        1,
        "reached only under CP or a non-MAX_LEN DP layout; TPU refuses both",
        enforced_by=MAX_LEN_REFUSAL,
    ),
    (
        "python/sglang/srt/layers/dp_attention.py",
        "_dp_gather_via_all_gather",
        "attn_tp_rank",
    ): Entry(
        "unreached",
        2,
        "after the ``if _is_tpu: _dp_gather_tpu_all_reduce(...); return`` branch",
    ),
    (
        "python/sglang/srt/layers/dp_attention.py",
        "_dp_gather_via_all_reduce",
        "attn_cp_rank",
    ): Entry(
        "invariant", 1, "attn_cp_rank is 0 at attn_cp_size 1", enforced_by=CP_REFUSAL
    ),
    (
        "python/sglang/srt/layers/dp_attention.py",
        "dp_reduce_scatter_tensor",
        "attn_dp_rank",
    ): Entry(
        "invariant",
        1,
        "the attn_cp_size > 1 branch",
        enforced_by=CP_REFUSAL,
    ),
    (
        "python/sglang/srt/layers/dp_attention.py",
        "dp_reduce_scatter_tensor",
        "tp_rank",
    ): Entry(
        "invariant",
        1,
        "the tp_size != attn_dp_size branch; its only caller (MoeRowTransport) "
        "requires tp_size == attn_dp_size, false under attention TP",
        enforced_by="python/sglang/srt/models/deepseek_common/moe_transport.py:"
        "MoeRowTransport",
    ),
    (
        "python/sglang/srt/layers/linear.py",
        "ColumnParallelLinear.forward",
        "get_group_rank_size",
    ): Entry("unused", 1, "only the size is kept (``_, tp_size``)"),
    (
        "python/sglang/srt/layers/linear.py",
        "RowParallelLinear.forward",
        "get_group_rank_size",
    ): Entry(
        "invariant",
        1,
        "tp_rank feeds slice_tensor_for_rank (lifted below) and the bias choice "
        "``None if tp_rank > 0 ... else self.bias``, which bakes nothing only while "
        "every attention-TP row-parallel layer (wo_b) has no bias",
        enforced_by=None,
    ),
    (
        "python/sglang/srt/layers/linear.py",
        "RowParallelLinear.forward",
        "slice_tensor_for_rank",
    ): Entry(
        "lifted", 1, "TpuSRTPlatform.slice_tensor_for_rank -> rank_local.rank_slice"
    ),
    (
        "python/sglang/srt/layers/logits_processor.py",
        "LogitsMetadata.compute_dp_attention_metadata",
        "attn_dp_rank",
    ): Entry("pair-invariant", 1, "the same on both ranks of a pair"),
    # Core Engram (the TPU hook serves the host-staged rows instead).
    (
        "python/sglang/srt/layers/engram.py",
        "EngramEmbedding.__init__",
        "tp_rank",
    ): Entry("load", 1, "constructor"),
    (
        "python/sglang/srt/layers/engram.py",
        "EngramEmbedding.forward",
        "attn_cp_rank",
    ): Entry(
        "invariant", 1, "attn_cp_rank is 0 at attn_cp_size 1", enforced_by=CP_REFUSAL
    ),
    (
        "python/sglang/srt/layers/engram.py",
        "EngramEmbedding._dp_all_to_all_lookup",
        "tp_rank",
    ): Entry(
        "hooked-away",
        1,
        "core's device lookup; the TPU AROUND hook serves the host-staged rows "
        "(the HBM Engram path never reaches it)",
        hook=D41 + "hooks.py:tpu_dsv41_engram_embed_forward",
    ),
    (
        "python/sglang/srt/layers/engram.py",
        "EngramEmbedding._dp_all_to_all_lookup",
        "attn_dp_rank",
    ): Entry(
        "hooked-away",
        1,
        "as above",
        hook=D41 + "hooks.py:tpu_dsv41_engram_embed_forward",
    ),
    (
        "python/sglang/srt/layers/engram.py",
        "EngramEmbedding._dp_all_to_all_lookup",
        "_cols_per_rank",
    ): Entry("unused", 1, "a column count, not a rank"),
    (
        "python/sglang/srt/layers/engram.py",
        "EngramEmbedding._dp_sizes",
        "attn_dp_rank",
    ): Entry(
        "hooked-away",
        1,
        "as _dp_all_to_all_lookup",
        hook=D41 + "hooks.py:tpu_dsv41_engram_embed_forward",
    ),
    (
        "python/sglang/srt/layers/engram.py",
        "_HostTable._open_shared_fd",
        "rank_in_group",
    ): Entry("load", 2, "host table setup"),
    (
        "python/sglang/srt/layers/engram.py",
        "_PeerShards.connect",
        "rank_in_group",
    ): Entry("load", 1, "setup"),
    # Core model code.
    (
        "python/sglang/srt/models/deepseek_common/attention_forward_methods/"
        "forward_mla.py",
        "_select_local_dcp_heads_for_autotune",
        "attn_dcp_rank",
    ): Entry(
        "invariant",
        1,
        "decode CP: the DSV4.1 backend refuses attn_dcp_size != 1",
        enforced_by=BACKEND_CP_REFUSAL,
    ),
    (V4, "MqaAttentionBase.maybe_use_decode_attn_tp", "decode_tp_rank"): Entry(
        "invariant",
        1,
        "as the attn_tp_rank read of this function",
        enforced_by=CP_REFUSAL,
    ),
    (V4, "DeepseekV4Model._forward_layers_tbo", "dp_slot_in"): Entry(
        "invariant", 1, "prefill two-batch overlap", enforced_by=TBO_REFUSAL
    ),
    (
        "python/sglang/srt/models/deepseek_v4_replay_tail.py",
        "_tail_layers_in_prefill_graph",
        "attn_dp_rank",
    ): Entry("pair-invariant", 1, "host assertion; the same on both ranks of a pair"),
    (
        "python/sglang/srt/models/dspark.py",
        "VanillaMarkov.configure_tp_shard",
        "rank_in_group",
    ): Entry("load", 1, "draft load, logging only"),
    # TPU modules.
    (D41 + "engram_host.py", "hbm_lookup_operand", "tpu_hbm_rank"): Entry(
        "lifted",
        1,
        "the HBM Engram op's [1, 1] rank buffer (the lookup operand without the "
        "row-range form): a per-rank buffer, data not an int",
    ),
    (D41 + "local_expert_moe.py", "apply", "moe_ep_rank"): Entry(
        "lifted",
        1,
        "mask_tpu_moe_non_local_experts takes traced_ep_rank when the rank is "
        "lifted; the int is the untraced fallback (as apply_tpu_nvfp4_moe)",
    ),
    (D41 + "fused_ep_op.py", "_rank_operand", "getattr:RANK"): Entry(
        "lifted", 1, "the per-rank rank buffer (a graph input)"
    ),
    (
        D41 + "fused_ep_op.py",
        "prepare_moe_layer_for_fused_ep",
        "getattr:LAYOUT_RANK_ATTR",
    ): Entry("load", 1, "layer preparation"),
    (
        D41 + "loader.py",
        "DSV41RunaiModelStreamerLoader._get_all_weights",
        "_layout_rank",
    ): Entry("load", 1, "weight loading"),
    (
        D41 + "loader.py",
        "DSV41RunaiModelStreamerLoader._plan_expert_fetch",
        "_layout_rank",
    ): Entry("load", 2, "weight loading"),
    (
        "sglang_tpu/moe/pallas/fused_moe_decode/fused_moe_decode_op.py",
        "_resolve_rank_tensor",
        "_fmd_rank",
    ): Entry("lifted", 1, "the per-rank rank buffer (a graph input)"),
    (
        "sglang_tpu/moe/pallas/fused_moe_decode/fused_moe_decode_op.py",
        "apply_fused_moe_decode",
        "_tpu_fused_moe_decode_ep_rank",
    ): Entry(
        "lifted", 1, "expected rank for _resolve_rank_tensor (traced_rank / buffer)"
    ),
    (
        "sglang_tpu/moe/pallas/fused_moe_rs_op.py",
        "prepare_fused_moe_rs",
        "moe_tp_rank",
    ): Entry("load", 1, "layer preparation"),
    (
        "sglang_tpu/moe/pallas/moe_tp_decode/op.py",
        "apply_moe_tp_decode",
        "_fmt_rank",
    ): Entry("lifted", 1, "the per-rank rank buffer (a graph input)"),
    (
        "sglang_tpu/top_k.py",
        "negotiate_pallas_distributed_top_k_config",
        "getattr:rank_in_group",
    ): Entry("load", 1, "startup capability negotiation"),
    ("sglang_tpu/top_k.py", "negotiate_pallas_distributed_top_k_config", "rank"): Entry(
        "load", 4, "startup capability negotiation"
    ),
    ("sglang_tpu/top_k.py", "distributed_tpu_top_k", "rank_in_group"): Entry(
        "unreached", 1, "only dflash_utils_tpu calls it (not DSV4.1 / DSpark)"
    ),
    # PP stage predicates: True on every rank at pp_size 1 (the backend requires it).
    (
        "python/sglang/srt/models/deepseek_common/deepseek_weight_loader.py",
        "*",
        "is_last_rank",
    ): Entry(
        "invariant", 1, "pp_size 1: every rank is first and last", enforced_by=PP_RULE
    ),
    ("python/sglang/srt/models/deepseek_v2.py", "*", "is_first_rank"): Entry(
        "invariant", 3, "pp_size 1: every rank is first and last", enforced_by=PP_RULE
    ),
    ("python/sglang/srt/models/deepseek_v2.py", "*", "is_last_rank"): Entry(
        "invariant", 7, "pp_size 1: every rank is first and last", enforced_by=PP_RULE
    ),
    ("python/sglang/srt/models/deepseek_v4.py", "*", "is_first_rank"): Entry(
        "invariant", 4, "pp_size 1: every rank is first and last", enforced_by=PP_RULE
    ),
    ("python/sglang/srt/models/deepseek_v4.py", "*", "is_last_rank"): Entry(
        "invariant", 9, "pp_size 1: every rank is first and last", enforced_by=PP_RULE
    ),
    ("sglang_tpu/compilation/compiled_forward_shim.py", "*", "is_first_rank"): Entry(
        "invariant", 1, "pp_size 1: every rank is first and last", enforced_by=PP_RULE
    ),
    (
        "sglang_tpu/experimental/speculative/base_spec_worker.py",
        "*",
        "is_last_rank",
    ): Entry(
        "invariant", 1, "pp_size 1: every rank is first and last", enforced_by=PP_RULE
    ),
    (
        "sglang_tpu/experimental/speculative/pipeline_stage_worker.py",
        "*",
        "is_last_rank",
    ): Entry(
        "invariant", 1, "pp_size 1: every rank is first and last", enforced_by=PP_RULE
    ),
    # Fold paths: all at load or on the host.
    (D41 + "embed_rows_in_graph.py", "self_check", "get_rank"): Entry(
        "load", 1, "boot self-check log line, outside any trace"
    ),
    (D41 + "engram_columns.py", "prepare_model", "get_rank"): Entry(
        "load", 1, "chip-group lookup at load (needs attention TP 1)"
    ),
    (D41 + "engram_hbm.py", "_self_test_lookup", "tpu_hbm_rank"): Entry(
        "load",
        1,
        "boot self-test: the device of the lifted rank tensor (the operand now "
        "comes from engram_host.hbm_lookup_operand)",
    ),
    (D41 + "fused_ep_op.py", "_num_tokens_per_dp", "dp_slot_in"): Entry(
        "host",
        1,
        "live-row width: an index into global_num_tokens_cpu on the host; the DP "
        "gather slot is the attention-DP rank, the same on every rank of a group",
    ),
    (D41 + "l2_verify_mk.py", "_boot_reason", "attn_tp_rank"): Entry(
        "load",
        2,
        "boot engage/refusal check (comparison + refusal message): runs from "
        "prepare, the postprocess_weights hook, before any trace; the traced "
        "rank is the lifted tensor in forward_layer",
    ),
    (D41 + "l2_verify_mk.py", "_boot_reason", "moe_ep_rank"): Entry(
        "load", 2, "the same boot check's other side"
    ),
    (D41 + "l2_verify_mk.py", "prepare", "_mesh_rank"): Entry(
        "load",
        1,
        "boot check that this rank sits at its TP-group position; the int is "
        "dropped (the traced rank is twoshot_all_reduce._rank_tensor, lifted)",
    ),
    (D41 + "l2_draft_mk.py", "_boot_reason", "attn_tp_rank"): Entry(
        "load",
        2,
        "boot engage/refusal check (comparison + refusal message): runs from "
        "prepare, the postprocess_weights hook, before any trace; the traced "
        "rank is the lifted tensor in try_draft_forward",
    ),
    (D41 + "l2_draft_mk.py", "_boot_reason", "moe_ep_rank"): Entry(
        "load", 2, "the same boot check's other side"
    ),
    (D41 + "l2_draft_mk.py", "prepare", "_mesh_rank"): Entry(
        "load",
        1,
        "boot check that this rank sits at its TP-group position; the int is "
        "dropped (the traced rank is twoshot_all_reduce._rank_tensor, lifted)",
    ),
    # The layout-2 verify megakernel recipes' paths (classified with the merge;
    # they were unclassified on their own tree too).
    (D41 + "commit_in_verify.py", "check_pair", "_lift_rank"): Entry(
        "host",
        2,
        "compares the two compiled functions' lift_rank options (a bool), not a rank",
    ),
    (D41 + "commit_in_verify.py", "fused_function", "_lift_rank"): Entry(
        "host", 1, "passes the target's lift_rank option to the fused compile"
    ),
    (D41 + "embed_replicated.py", "refuse_reason", "tp_rank"): Entry(
        "load", 1, "boot shard-layout check before the table gather"
    ),
    (D41 + "embed_replicated.py", "install", "tp_rank"): Entry(
        "load", 1, "load-time self-check of this rank's rows in the gathered table"
    ),
    (D41 + "l2_mk_replicas.py", "HotSet.slots", "per_rank"): Entry(
        "host",
        1,
        "replica slots per EP rank: a count from the hot-set file, not a rank id",
    ),
    (D41 + "l2_mk_replicas.py", "log_boot", "per_rank"): Entry(
        "host", 1, "boot log line of the same count"
    ),
    (D41 + "l2_verify_mk.py", "_install_replicas", "_mesh_rank"): Entry(
        "load", 1, "replica tables built at load for this rank's mesh position"
    ),
    (D41 + "sp_prefill.py", "_Forward.__init__", "rank"): Entry(
        "lifted", 1, "the row offset from the lifted attention-TP rank tensor"
    ),
    (D41 + "sp_prefill.py", "_Forward.rows_of", "rank"): Entry(
        "lifted", 1, "index_select of this rank's rows by the lifted rank tensor"
    ),
    (D41 + "sp_prefill.py", "_Forward.reduce_scatter", "rank"): Entry(
        "lifted", 1, "the ring reduce-scatter's rank input (the lifted tensor)"
    ),
    (D41 + "sp_prefill.py", "prepare", "_mesh_rank"): Entry(
        "load",
        1,
        "boot check that this rank sits at its TP-group position; the int is "
        "dropped (the traced rank is dp_attention's lifted attn_tp tensor)",
    ),
    (D41 + "output_projection.py", "_prepare_pair", "get_rank"): Entry(
        "load", 1, "chip-pair id row built at load into a device tensor"
    ),
    (D41 + "qb_rope_pair.py", "prepare_model", "get_rank"): Entry(
        "load", 1, "chip-pair id row built at load into a device tensor"
    ),
    (D41 + "dspark_main_proj_tp8.py", "split_reason", "attn_tp_rank"): Entry(
        "load", 2, "boot gate checks attention-TP rank matches global rank"
    ),
    (D41 + "dspark_main_proj_tp8.py", "split_reason", "get_rank"): Entry(
        "load", 2, "boot gate checks attention-TP rank matches global rank"
    ),
    (D41 + "dspark_main_proj_tp8.py", "prepare_model", "get_rank"): Entry(
        "load", 1, "column-shard slice chosen once at load"
    ),
}

# Invariants nothing refuses yet: pinned so a change is noticed; close each with
# a refusal and move it to enforced_by.
KNOWN_GAPS = {
    (
        "python/sglang/srt/layers/linear.py",
        "RowParallelLinear.forward",
        "get_group_rank_size",
    ),
}

CATEGORIES = {
    "load",
    "host",
    "hooked-away",
    "lifted",
    "invariant",
    "pair-invariant",
    "unused",
    "unreached",
}


def _defines(relpath_and_name: str) -> bool:
    rel, name = relpath_and_name.split(":")
    tree = ast.parse((ROOT / rel).read_text())
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name == name:
            return True
        if isinstance(node, ast.Assign) and any(
            isinstance(t, ast.Name) and t.id == name for t in node.targets
        ):
            return True
    return False


class TestRankReadRatchet(CustomTestCase):
    def test_every_rank_read_is_classified(self):
        found = scan_scope()
        unclassified = {k: v for k, v in found.items() if k not in ALLOW}
        stale = sorted(k for k in ALLOW if k not in found)
        recount = {
            k: (ALLOW[k].count, len(v))
            for k, v in found.items()
            if k in ALLOW and ALLOW[k].count != len(v)
        }
        problems = []
        for (rel, qual, sym), lines in sorted(unclassified.items()):
            problems.append(f"unclassified: {rel}:{lines} {qual} reads {sym}")
        for key in stale:
            problems.append(f"stale allowlist entry (read gone): {key}")
        for key, (want, got) in sorted(recount.items()):
            problems.append(f"count changed {want} -> {got}: {key} {found[key]}")
        self.assertFalse(problems, "\n".join(problems))

    def test_entries_are_well_formed(self):
        for key, entry in ALLOW.items():
            self.assertIn(entry.category, CATEGORIES, key)
            self.assertTrue(entry.reason, key)
            if entry.category == "hooked-away":
                self.assertTrue(entry.hook and _defines(entry.hook), key)
            else:
                self.assertIsNone(entry.hook, key)
            if entry.category == "invariant":
                if entry.enforced_by is None:
                    self.assertIn(key, KNOWN_GAPS)
                else:
                    self.assertTrue(_defines(entry.enforced_by), key)
            else:
                self.assertIsNone(entry.enforced_by, key)
        gaps = {k for k, e in ALLOW.items() if e.category == "invariant"}
        gaps = {k for k in gaps if ALLOW[k].enforced_by is None}
        self.assertEqual(gaps, KNOWN_GAPS)

    def test_check_attention_tp_calls_the_tbo_refusal(self):
        """TBO_REFUSAL is reached from check_attention_tp (the attention-TP support
        check), not just defined."""
        tree = ast.parse((ROOT / D41 / "attention_tp.py").read_text())
        check = next(
            n
            for n in ast.walk(tree)
            if isinstance(n, ast.FunctionDef) and n.name == "check_attention_tp"
        )
        called = {
            n.func.id
            for n in ast.walk(check)
            if isinstance(n, ast.Call) and isinstance(n.func, ast.Name)
        }
        self.assertIn("_refuse_two_batch_overlap", called)

    def test_hooks_and_refusals_are_wired(self):
        """Each hook / refusal is referenced beyond its definition (registered in
        a hook spec or called), not just defined."""
        names = {
            ref.split(":")[1]
            for entry in ALLOW.values()
            for ref in (entry.hook, entry.enforced_by)
            if ref
        }
        sources = [
            p.read_text()
            for pattern in ("sglang_tpu/**/*.py", "python/sglang/srt/**/*.py")
            for p in ROOT.glob(pattern)
        ]
        for name in sorted(names):
            word = re.compile(rf"\b{re.escape(name)}\b")
            uses = sum(len(word.findall(src)) for src in sources)
            self.assertGreaterEqual(uses, 2, f"{name} is defined but never used")

    def test_function_scope_exists(self):
        for rel, functions in FUNCTION_SCOPE.items():
            tree = ast.parse((ROOT / rel).read_text())
            defined = set()

            class _Defs(ast.NodeVisitor):
                stack = []

                def _scoped(self, node):
                    self.stack.append(node.name)
                    defined.add(".".join(self.stack))
                    self.generic_visit(node)
                    self.stack.pop()

                visit_FunctionDef = visit_ClassDef = _scoped

            _Defs().visit(tree)
            for function in functions:
                self.assertIn(function, defined, rel)

    def test_cp_refusal_covers_deepseek_v4(self):
        """CP_REFUSAL invariants: prefill CP (attn_cp_size > 1) is refused for
        DeepseekV4, so attn_cp_rank is 0 and CP decode attention TP is off."""
        from sglang_tpu import tpu_platform

        for arch in (
            "DeepseekV4ForCausalLM",
            "DeepseekV4ForCausalLMDSpark",
            "DeepseekV4ForCausalLMNextN",
        ):
            self.assertNotIn(arch, tpu_platform._PREFILL_CP_ARCHITECTURES)

    def test_scope_matches_files(self):
        for pattern in SCOPE:
            self.assertTrue(list(ROOT.glob(pattern)), pattern)

    def test_scanner_catches_indirect_reads(self):
        src = textwrap.dedent(
            """
            import torch
            import torch.distributed as d
            from torch import distributed as td
            from torch.distributed import get_rank as gr
            from sglang.srt.layers.dp_attention import get_attention_tp_rank as atr
            from sglang.srt.runtime_context import get_parallel as gp
            from sglang.srt.distributed.utils import get_group_rank_size
            import sglang.srt.distributed.parallel_state as ps

            _RANK_ATTR = "_tpu_dsv41_fused_ep_ep_rank"

            from sglang.srt.layers.dp_attention import dp_slot_in
            from sglang_tpu.models.deepseek_v41 import expert_layout

            def f(layer, info, group_info, cfg, sizes):
                a = getattr(layer, "tp_rank", None)
                b = gp().attn_tp_rank
                c = gp().rank
                d.get_rank()
                td.get_rank()
                torch.distributed.get_rank()
                gr()
                atr()
                layer.attn_tp_rank = 3          # a store, not a read
                e = group_info.rank
                g = layer.rank                   # any .rank counts
                h = gp().attn_tp_group.rank_in_group
                i = get_group_rank_size(gp().attn_tp_group)[0]
                j = getattr(layer, _RANK_ATTR)
                k = ps._TP.rank
                q = getattr(cfg, "q_lora_rank")  # a matrix rank: not counted
                m = cfg.markov_rank                # a matrix rank: not counted
                l = ps.get_pp_group().is_last_rank
                n = getattr(gp(), f"{q}_rank")
                o = getattr(layer, expert_layout.LAYOUT_RANK_ATTR)
                p_ = dp_slot_in(sizes)
                u = layer._tpu_markov_rank
                return getattr(layer, "attn_dp_rank")
            """
        )
        got = sorted(sym for _, sym, _ in scan_source(src))
        self.assertEqual(
            got,
            sorted(
                [
                    "getattr:tp_rank",
                    "attn_tp_rank",
                    "rank",
                    "get_rank",
                    "get_rank",
                    "get_rank",
                    "get_rank",
                    "get_attention_tp_rank",
                    "rank",
                    "rank",
                    "rank_in_group",
                    "get_group_rank_size",
                    "getattr:_tpu_dsv41_fused_ep_ep_rank",
                    "rank",
                    "is_last_rank",
                    "getattr:f'{q}_rank'",
                    "getattr:LAYOUT_RANK_ATTR",
                    "dp_slot_in",
                    "_tpu_markov_rank",
                    "getattr:attn_dp_rank",
                ]
            ),
        )


class TestMoeTransportUnderAttnTp(CustomTestCase):
    """MoeRowTransport's attn_scatter (chunk [attn_tp_rank]) under attention TP
    (a DP4 x attention-TP 2 world as the probe): only the backend-gated default is
    reachable off CUDA, and the explicit row-plan value is False for the 'none'
    MoE a2a backend attention TP requires (MOE_PATH_REFUSAL). The production
    constructors and expressions run (no copies of their text)."""

    TRANSPORT = "python/sglang/srt/models/deepseek_common/moe_transport.py"
    CLASSES = ("MoeRowTransport", "MoeTransport", "OverlappedMoeTransport")
    CUDA_CLASSES = ("DeepseekV4CudaDecoderLayer", "DSparkV4CudaStage")

    @staticmethod
    def _parallel():
        return SimpleNamespace(
            attn_dp_size=4, attn_tp_size=2, attn_cp_size=1, tp_size=8
        )

    @staticmethod
    def _backend(ep):
        return SimpleNamespace(is_none=lambda: not ep)

    # -- reachability -------------------------------------------------------

    def _constructor_calls(self, names):
        """{(relpath, qualname, class)} for calls to ``names`` in SCOPE, through
        ``import ... as`` aliases and module attributes."""
        calls = set()
        for path in _scope_files():
            rel = path.relative_to(ROOT).as_posix()
            tree = ast.parse(path.read_text())
            local = {}
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom):
                    for a in node.names:
                        if a.name in names:
                            local[a.asname or a.name] = a.name
            for name in names:
                local.setdefault(name, name)  # defined in this module

            class _V(ast.NodeVisitor):
                stack = []

                def _scoped(self, node):
                    self.stack.append(node.name)
                    self.generic_visit(node)
                    self.stack.pop()

                visit_FunctionDef = visit_AsyncFunctionDef = visit_ClassDef = _scoped

                def visit_Call(self, node):
                    func = node.func
                    name = None
                    if isinstance(func, ast.Name):
                        name = local.get(func.id)
                    elif isinstance(func, ast.Attribute) and func.attr in names:
                        name = func.attr
                    if name:
                        calls.add((rel, ".".join(self.stack), name))
                    self.generic_visit(node)

            _V().visit(tree)
        return calls

    def test_transport_constructors(self):
        """Every MoE transport construction in SCOPE: the platform one (default
        attn_scatter) and the CUDA decoder's boundary bindings."""
        self.assertEqual(
            self._constructor_calls(self.CLASSES),
            {
                (
                    "python/sglang/srt/models/deepseek_v4_platform_stage.py",
                    "NonCudaDecoderMixin._run_moe_ffn_dp_sync",
                    "MoeRowTransport",
                ),
                (
                    "python/sglang/srt/models/deepseek_v4.py",
                    "DeepseekV4CudaDecoderLayer._bind_moe_transport",
                    "MoeTransport",
                ),
                (
                    "python/sglang/srt/models/deepseek_v4.py",
                    "DeepseekV4CudaDecoderLayer._bind_moe_transport",
                    "OverlappedMoeTransport",
                ),
            },
        )

    def test_transport_subclasses(self):
        from sglang.srt.models import deepseek_v4  # noqa: F401
        from sglang.srt.models import deepseek_v4_dspark  # noqa: F401
        from sglang.srt.models import deepseek_v4_boundary as boundary
        from sglang.srt.models.deepseek_common import moe_transport

        def all_subclasses(cls):
            out = set()
            for sub in cls.__subclasses__():
                out |= {sub} | all_subclasses(sub)
            return out

        self.assertEqual(
            all_subclasses(moe_transport.MoeRowTransport), {boundary.MoeTransport}
        )
        self.assertEqual(all_subclasses(moe_transport.OverlappedMoeTransport), set())

    def test_cuda_layers_are_built_only_through_the_cuda_selectors(self):
        """The CUDA decoder layer / draft stage (the only boundary-transport
        builders) are instantiated nowhere directly; the model builds the
        selector names, which off CUDA are the platform classes."""
        from sglang.srt.models import deepseek_v4, deepseek_v4_dspark

        self.assertEqual(self._constructor_calls(self.CUDA_CLASSES), set())
        self.assertTrue(
            {(r, q) for r, q, _ in self._constructor_calls(("DeepseekV4DecoderLayer",))}
        )
        self.assertTrue(self._constructor_calls(("DSparkV4Stage",)))
        if not deepseek_v4._is_cuda:
            self.assertIs(
                deepseek_v4.DeepseekV4DecoderLayer,
                deepseek_v4.DeepseekV4PlatformDecoderLayer,
            )
            self.assertIs(
                deepseek_v4_dspark.DSparkV4Stage,
                deepseek_v4_dspark.DSparkV4PlatformStage,
            )
        # Every platform-class constructor chain avoids the CUDA layer.
        for cls in (
            deepseek_v4.DeepseekV4PlatformDecoderLayer,
            deepseek_v4_dspark.DSparkV4PlatformStage,
        ):
            self.assertNotIn(deepseek_v4.DeepseekV4CudaDecoderLayer, cls.__mro__)

    # -- the platform path: the default decision, executed -------------------

    def test_platform_constructor_passes_no_attn_scatter(self):
        """Run NonCudaDecoderMixin._run_moe_ffn_dp_sync with MoeRowTransport
        replaced by a recorder: it leaves attn_scatter to the default."""
        from sglang.srt.models import deepseek_v4_platform_stage as stage

        seen = {}

        class _Stop(Exception):
            pass

        def record(*args, **kwargs):
            seen.update(kwargs)
            raise _Stop

        layer = SimpleNamespace(
            mlp=SimpleNamespace(dp_local_forward=None),
            config=SimpleNamespace(model_type="deepseek_v41"),
        )
        with mock.patch.object(stage, "MoeRowTransport", record):
            with self.assertRaises(_Stop):
                stage.NonCudaDecoderMixin._run_moe_ffn_dp_sync(
                    layer,
                    torch.zeros(2, 4),
                    SimpleNamespace(),
                    input_ids=None,
                    input_ids_global=None,
                )
        self.assertNotIn("attn_scatter", seen)

    def _default_scatter(self, ep):
        """MoeRowTransport.__init__'s own statements for _use_cp and
        _use_tp_attn_a2a_scatter, executed with attn_scatter / use_cp at their
        signature defaults."""
        import inspect

        from sglang.srt.models.deepseek_common import moe_transport

        init = moe_transport.MoeRowTransport.__init__
        params = inspect.signature(init).parameters
        tree = ast.parse(textwrap.dedent(inspect.getsource(init)))
        wanted = {"_use_cp", "_use_tp_attn_a2a_scatter"}
        body = [
            node
            for node in tree.body[0].body
            if isinstance(node, ast.Assign)
            and {getattr(t, "id", None) for t in node.targets} & wanted
        ]
        self.assertEqual(len(body), 2)
        namespace = dict(
            attn_scatter=params["attn_scatter"].default,
            use_cp=params["use_cp"].default,
            forward_batch=SimpleNamespace(),
            is_cp_active=lambda fb: False,
            get_parallel=self._parallel,
            get_moe_a2a_backend=lambda: self._backend(ep),
        )
        exec(
            compile(ast.Module(body=body, type_ignores=[]), "<init>", "exec"), namespace
        )
        return namespace["_use_tp_attn_a2a_scatter"]

    def test_default_does_not_scatter_with_the_none_backend(self):
        self.assertIs(self._default_scatter(ep=False), False)

    def test_negative_control_default_scatters_with_an_ep_backend(self):
        self.assertIs(self._default_scatter(ep=True), True)

    # -- the boundary transport (CUDA only): the argument it really passes ---

    def _boundary_scatter(self, ep):
        """{variant: attn_scatter} that deepseek_v4_boundary.MoeTransport passes
        to MoeRowTransport for each FFN row plan stages() builds under the probe
        world (DP4 x attention TP 2)."""
        from sglang.srt.layers.layer_boundary import layout
        from sglang.srt.models import deepseek_v4_boundary as boundary
        from sglang.srt.models.deepseek_common import moe_transport

        parallel, backend = self._parallel(), self._backend(ep)
        patches = (
            mock.patch.object(boundary, "get_moe_a2a_backend", return_value=backend),
            mock.patch.object(boundary, "get_parallel", return_value=parallel),
            mock.patch.object(layout, "get_parallel", return_value=parallel),
        )
        with contextlib.ExitStack() as stack:
            for p in patches:
                stack.enter_context(p)
            _, ffn = boundary.stages(
                SimpleNamespace(hc_pre_from_prev_sublayer=False), 0
            )
            seen = {}

            def parent_init(self_, *args, **kwargs):
                seen["attn_scatter"] = kwargs["attn_scatter"]
                self_.mlp_reduce_scatter = False
                self_.input = args[1] if len(args) > 1 else None

            stack.enter_context(
                mock.patch.object(
                    moe_transport.MoeRowTransport, "__init__", parent_init
                )
            )
            layer = SimpleNamespace(
                mlp=SimpleNamespace(),
                config=SimpleNamespace(model_type="deepseek_v41"),
                boundary_mhc_fusions=False,
            )
            call = SimpleNamespace(input_ids=None, input_ids_global=None)
            out = {}
            for variant, rows in ffn.row_transport.rows.items():
                seen.clear()
                boundary.MoeTransport(layer, torch.zeros(2, 4), None, call, rows)
                out[variant] = seen["attn_scatter"]
        return out

    def test_boundary_row_plans_do_not_scatter_with_the_none_backend(self):
        values = self._boundary_scatter(ep=False)
        self.assertTrue(values)
        self.assertFalse(any(values.values()), values)

    def test_negative_control_boundary_scatters_with_an_ep_backend(self):
        self.assertTrue(any(self._boundary_scatter(ep=True).values()))


# ---------------------------------------------------------------------------
# (b) Dynamic poison.


class PoisonedRankUse(AssertionError):
    pass


_ARMED = [False]


def _poisoned(name):
    def method(self, *args):
        if _ARMED[0]:
            raise PoisonedRankUse(f"rank {self._label} used via {name} inside a trace")
        return getattr(int, name)(int.__int__(self), *args)

    method.__name__ = name
    return method


class PoisonInt(int):
    """A rank that raises on any use while armed (reads alone are fine)."""

    def __new__(cls, value, label):
        obj = super().__new__(cls, value)
        obj._label = label
        return obj

    def __repr__(self):
        return f"PoisonInt({int.__int__(self)}, {self._label!r})"


for _name in (
    "__index__ __int__ __float__ __bool__ __hash__ __eq__ __ne__ __lt__ __le__ "
    "__gt__ __ge__ __add__ __radd__ __sub__ __rsub__ __mul__ __rmul__ "
    "__floordiv__ __rfloordiv__ __truediv__ __rtruediv__ __mod__ __rmod__ "
    "__neg__ __pos__ __abs__ __invert__ __and__ __rand__ __or__ __ror__ __xor__ __rxor__ "
    "__lshift__ __rlshift__ __rshift__ __rrshift__ __pow__ __rpow__ __divmod__ "
    "__rdivmod__ __format__ __str__"
).split():
    setattr(PoisonInt, _name, _poisoned(_name))


@contextlib.contextmanager
def armed():
    _ARMED[0] = True
    try:
        yield
    finally:
        _ARMED[0] = False


def poisoned_parallel(rank=1, **sizes):
    """A get_parallel() stand-in for TP rank ``rank`` of a DP4 x attention-TP 2
    world (attention-TP and attention-DP ranks both vary): sizes are real ints,
    every rank attribute is poisoned."""
    values = dict(
        attn_dp_size=4,
        attn_tp_size=2,
        attn_cp_size=1,
        tp_size=8,
        pp_size=1,
        moe_ep_size=8,
        moe_tp_size=1,
    )
    values.update(sizes)
    ranks = dict(
        attn_tp_rank=rank % 2,
        attn_dp_rank=rank // 2,
        attn_cp_rank=0,
        attn_dcp_rank=0,
        tp_rank=rank,
        moe_ep_rank=rank,
        moe_tp_rank=0,
        moe_dp_rank=0,
        pp_rank=0,
    )
    values.update({k: PoisonInt(v, k) for k, v in ranks.items()})
    groups = dict(
        tp_group=(rank, 8),
        attn_tp_group=(rank % 2, 2),
        moe_ep_group=(rank, 8),
        world_group=(rank, 8),
        pp_group=(0, 1),
    )
    for name, (r, size) in groups.items():
        values[name] = poisoned_group(name, r, size)
    return SimpleNamespace(**values)


def poisoned_group(name, rank, size, **extra):
    """A group stand-in: real world_size, poisoned rank / rank_in_group."""
    r = PoisonInt(rank, f"{name}.rank_in_group")
    return SimpleNamespace(rank=r, rank_in_group=r, world_size=size, **extra)


@contextlib.contextmanager
def patched_rank_sources(rank=1):
    """Patch get_parallel and torch.distributed.get_rank, including names bound
    by ``from ... import`` in already-imported modules."""
    import torch.distributed as dist

    from sglang.srt import runtime_context

    parallel = poisoned_parallel(rank)
    fake_get_parallel = lambda: parallel  # noqa: E731
    fake_get_rank = lambda group=None: PoisonInt(rank, "get_rank")  # noqa: E731
    from sglang.srt.distributed import parallel_state as ps

    originals = {
        runtime_context.get_parallel: fake_get_parallel,
        dist.get_rank: fake_get_rank,
    }
    for name, value in (
        ("get_tensor_model_parallel_rank", rank),
        ("get_attn_tensor_model_parallel_rank", rank % 2),
        ("get_attn_context_model_parallel_rank", 0),
        ("get_pipeline_model_parallel_rank", 0),
        ("get_moe_data_parallel_rank", 0),
        ("get_moe_expert_parallel_rank", rank),
        ("get_moe_tensor_parallel_rank", 0),
        ("get_dcp_rank", 0),
        ("get_world_rank", rank),
    ):
        fn = getattr(ps, name, None)
        if fn is not None:
            originals[fn] = lambda *a, _v=value, _n=name, **k: PoisonInt(_v, _n)
    with contextlib.ExitStack() as stack:
        # Every binding of the originals, under any name (``as`` aliases too).
        targets = {id(fn): fake for fn, fake in originals.items()}
        for module in list(sys.modules.values()):
            namespace = getattr(module, "__dict__", None)
            if not isinstance(namespace, dict):
                continue
            for attr, value in list(namespace.items()):
                fake = targets.get(id(value))
                if fake is not None:
                    stack.enter_context(mock.patch.object(module, attr, fake))
        yield parallel


class TestPoisonSelfCheck(CustomTestCase):
    def test_poison_fires_on_use_not_on_read(self):
        r = PoisonInt(1, "attn_tp_rank")
        with armed():
            held = r  # a read and a bind are fine
            for use in (
                lambda: int(r),
                lambda: r + 1,
                lambda: 2 * r,
                lambda: r == 1,
                lambda: hash(r),
                lambda: slice(r * 4, (r + 1) * 4),
                lambda: bool(r),
                lambda: ~r,
                lambda: torch.arange(4)[r + 0],
            ):
                with self.assertRaises(PoisonedRankUse):
                    use()
        self.assertEqual(int(held) + 1, 2)  # unarmed: a plain int

    def test_aliased_bindings_are_patched(self):
        """``from ... import get_parallel as gp`` / ``get_rank as gr`` bindings in
        already-imported modules get the poisoned sources too."""
        import types

        import torch.distributed as dist

        from sglang.srt import runtime_context

        module = types.ModuleType("_rank_contract_alias_probe")
        module.gp = runtime_context.get_parallel
        module.gr = dist.get_rank
        with mock.patch.dict(sys.modules, {module.__name__: module}):
            with patched_rank_sources(rank=1), armed():
                with self.assertRaises(PoisonedRankUse):
                    module.gp().attn_tp_rank * 2
                with self.assertRaises(PoisonedRankUse):
                    module.gr() + 0

    def test_negative_control_traced_rank_use_is_caught(self):
        """A traced function that reads get_parallel().attn_tp_rank as an int
        fails under the poison."""

        def leaky(x):
            from sglang.srt.runtime_context import get_parallel

            rank = get_parallel().attn_tp_rank
            return x[rank * 2 : (rank + 1) * 2]  # the lazy-sink pattern

        with patched_rank_sources(), armed():
            with self.assertRaises(PoisonedRankUse):
                leaky(torch.zeros(4))


class TestTracedPathsDoNotUseRankInts(CustomTestCase):
    def test_decoder_tail_global_ids(self):
        from sglang.srt.layers import dp_attention
        from sglang.srt.layers.dp_attention import DpPaddingMode
        from sglang_tpu.models.deepseek_v41.decoder_replay import DecoderTail

        rows = 6
        ids = torch.arange(rows, dtype=torch.int64) + 1000

        def rank_tensor(axis, device):  # lifted rank: data, not an int
            return torch.tensor(1 if axis == "attn_tp" else 0)

        with patched_rank_sources(rank=1) as parallel:
            parallel.tp_group = poisoned_group("tp_group", 1, 8, all_reduce=lambda x: x)
            with (
                mock.patch.object(dp_attention, "_rank_tensor", rank_tensor),
                mock.patch.object(dp_attention, "_is_tpu", True),
                mock.patch.object(
                    dp_attention, "is_dp_gatherv_active", return_value=False
                ),
                mock.patch.object(
                    dp_attention, "get_global_dp_buffer_len", return_value=rows * 4
                ),
                mock.patch(
                    "sglang.srt.layers.moe.get_moe_a2a_backend",
                    return_value=SimpleNamespace(is_none=lambda: True),
                ),
                armed(),
            ):
                fb = SimpleNamespace(dp_padding_mode=DpPaddingMode.MAX_LEN)
                out = DecoderTail.global_ids(ids, fb)
        self.assertEqual(tuple(out.shape), (rows * 4,))

    def test_bound_attention_sinks(self):
        from torch import nn

        from sglang.srt.models.deepseek_v4 import MqaAttentionBase
        from sglang_tpu import attn_tp_runtime
        from sglang_tpu.models.deepseek_v41 import attention_tp

        def attn(rank):
            m = object.__new__(MqaAttentionBase)
            nn.Module.__init__(m)
            m.attn_tp_size, m.attn_tp_rank = 8, rank
            m.n_heads, m.n_local_heads = 64, 8
            m.attn_sink = nn.Parameter(torch.arange(64, dtype=torch.float32) + 1)
            m._attn_sink_local = None
            return m

        model = nn.Module()
        model.attn = attn(PoisonInt(1, "attn_tp_rank"))
        with mock.patch.object(
            attn_tp_runtime, "dsv41_tp8_layout_enabled", return_value=True
        ):
            self.assertEqual(attention_tp.bind_local_attn_sinks(model), 1)  # load
        with armed():
            sink = model.attn._local_attn_sink(kernel_num_heads=8)
        self.assertTrue(torch.equal(sink, torch.arange(8, 16, dtype=torch.float32) + 1))

        unbound = attn(PoisonInt(1, "attn_tp_rank"))  # negative control
        with armed(), self.assertRaises(PoisonedRankUse):
            unbound._local_attn_sink(kernel_num_heads=8)

    @unittest.skipUnless(
        importlib.util.find_spec("jax") is not None, "needs jax (TPU stack)"
    )
    def test_jax_ops_on_eight_cpu_devices(self):
        env = dict(os.environ)
        env["XLA_FLAGS"] = (
            env.get("XLA_FLAGS", "") + " --xla_force_host_platform_device_count=8"
        ).strip()
        env["JAX_PLATFORMS"] = "cpu"
        child = (
            "import importlib.util, sys\n"
            "spec = importlib.util.spec_from_file_location('rank_contract', sys.argv[1])\n"
            "m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)\n"
            "m._jax_child()\n"
        )
        out = subprocess.run(
            [sys.executable, "-c", child, __file__],
            env=env,
            capture_output=True,
            text=True,
            timeout=600,
            stdin=subprocess.DEVNULL,
        )
        self.assertEqual(out.returncode, 0, out.stderr[-4000:])
        self.assertIn("RANK_CONTRACT_JAX_OK", out.stdout, out.stderr[-4000:])


def _jax_child():
    """Runs in a subprocess with 8 forced CPU devices: trace each JAX op with
    jax.make_jaxpr while the rank sources are poisoned."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh

    from sglang_tpu.models.deepseek_v41 import markov_shard
    from sglang_tpu.models.deepseek_v41 import vocab_parallel_head as vph

    W, V, D, R, G, T = 8, 8 * 16, 32, 16, 3, 4
    mesh = Mesh(np.array(jax.devices()[:W]), ("model",))
    sds = jax.ShapeDtypeStruct

    # Built at load (unarmed); world / vocab / tp / gamma are sizes, not ranks.
    head = vph.make_head(mesh, W, V, tp=W)
    markov = markov_shard.make_markov(mesh, W, V, G)
    traces = {
        "vocab head tp=8": (
            head,
            (sds((W * T, D), jnp.bfloat16), sds((V, D), jnp.bfloat16)),
        ),
        "markov drafts": (
            markov,
            (
                sds((W * 2 * G, D), jnp.bfloat16),
                sds((W * 2,), jnp.int32),
                sds((W,), jnp.int32),
                sds((V, D), jnp.bfloat16),
                sds((V, R), jnp.bfloat16),
                sds((V, R), jnp.bfloat16),
            ),
        ),
    }
    with patched_rank_sources(rank=1), armed():
        for name, (fn, args) in traces.items():
            jaxpr = jax.make_jaxpr(fn)(*args)
            assert jaxpr.eqns, name

        def leaky(x):  # negative control: an int rank inside the trace
            from sglang.srt.runtime_context import get_parallel

            rank = get_parallel().attn_tp_rank
            return x[rank * 2 : (rank + 1) * 2]

        try:
            jax.make_jaxpr(leaky)(sds((4,), jnp.float32))
        except PoisonedRankUse:
            pass
        else:
            raise AssertionError("negative control: the poison did not fire")
    print("RANK_CONTRACT_JAX_OK")


if __name__ == "__main__":
    unittest.main()
