# SPDX-License-Identifier: Apache-2.0
"""Qwen3.5 / Qwen3.8 TPU runtime hooks (out-of-tree plugin).

init_qwen3_5_gdn_qk_replication
  Why: Qwen3.8-2.4T-A95B-FP8 has ``linear_num_key_heads=16`` and
       ``linear_num_value_heads=128``. At ``attn_tp_size=32``, core
       ``Qwen3_5GatedDeltaNet.__init__`` computes ``num_k_heads // attn_tp_size == 0``
       and shards Q/K weights by 32 (half a head per rank). In addition,
       ``self._fused_input_proj_cpu_enabled`` is a ``LazyValue`` whose first
       evaluation inside ``torch.compile`` mutates ``_creator`` to ``None`` and
       invalidates Dynamo guards on the second call under ``fail_on_recompile``.
  How: AROUND ``Qwen3_5GatedDeltaNet.__init__``. When ``attn_tp_size > num_k_heads``,
       runs the original constructor with a config proxy exposing
       ``linear_num_key_heads = attn_tp_size`` (replicated ``qk_rep`` times),
       restores ``self.config``, tags ``in_proj_qkvz`` with its unreplicated
       checkpoint output sizes and per-shard TP replication factors, and binds
       ``conv1d.weight`` to the replicated Mamba v2 sharded weight loader. For
       all Qwen3.5/Qwen3.8 GDN layers off CPU, eagerly resolves
       ``_fused_input_proj_cpu_enabled.value`` during ``__init__`` before
       compilation.
  Upstream PR or issue: not filed (Qwen3.8 TPU bring-up).
  Remove when: core ``Qwen3_5GatedDeltaNet`` supports ``attn_tp_size > linear_num_key_heads``
       and avoids mutating ``LazyValue`` during compiled ``_forward_input_proj``.

get_qwen3_5_gdn_split_sizes, make_qwen3_5_gdn_packed_weight_loader
  Why: Replicated ``in_proj_qkvz`` has module ``output_sizes`` scaled by
       ``qk_rep`` on shards 0 and 1, while the checkpoint holds unreplicated
       Q/K dims and consecutive groups of ``qk_rep`` TP ranks must load the
       same Q/K head slice (``tp_rank // qk_rep``).
  How: AROUND ``Qwen3_5GatedDeltaNet._get_split_sizes_for_param`` temporarily
       uses ``module._checkpoint_output_sizes`` when present. AROUND
       ``Qwen3_5GatedDeltaNet._make_packed_weight_loader`` wraps the per-shard
       loader to remap ``tp_rank -> tp_rank // rep`` for replicated shards and
       expands ``loaded_shard_id=None`` into all logical shards when
       ``_checkpoint_output_sizes`` is set.
  Upstream PR or issue: not filed (Qwen3.8 TPU bring-up).
  Remove when: core ``Qwen3_5GatedDeltaNet`` supports replicated Q/K shards.

replicated_mamba_v2_sharded_weight_loader
  Why: Core ``mamba_v2_sharded_weight_loader`` hardcodes ``rank = 0`` whenever
       ``duplicate_groups=True`` (assuming ``num_groups == 1``), which loads
       head 0 onto every TP rank when ``num_groups > 1`` and ``tp_size > num_groups``.
  How: AROUND ``mamba_v2_sharded_weight_loader``. When any spec sets
       ``duplicate_groups=True``, returns a loader computing
       ``rep = full_dim // (full_dim - extra)`` and ``rank = tp_rank // rep``.
  Upstream PR or issue: not filed (Qwen3.8 TPU bring-up).
  Remove when: core ``mamba_v2_sharded_weight_loader`` supports multi-group
       replication (``tp_rank // rep``).

validate_extra_groups_for_head_shards, annotate_gdn_conv_shard_groups
  Why: Core ``extra_groups_for_head_shards`` returns ``tp_size - ngroups``
       without checking that ``tp_size`` is divisible by ``ngroups``, and
       ``Mamba2StateShape.create`` keeps plain-int ``conv_shard_groups`` which
       cannot express head-granularity Q/K replication for heterogeneous P/D
       state transfers.
  How: BEFORE ``extra_groups_for_head_shards`` checks ``divide(tp_size, ngroups)``
       when ``ngroups % tp_size != 0``. AROUND ``Mamba2StateShape.create``
       upgrades GDN ``[key_dim, key_dim, value_dim]`` descriptors to
       ``[(key_dim, state_size), (key_dim, state_size), (intermediate_size, head_dim)]``.
  Upstream PR or issue: not filed (Qwen3.8 TPU bring-up).
  Remove when: core ``Mamba2StateShape`` validates divisibility and publishes
       head-granularity ``conv_shard_groups``.

compute_replicated_mamba_state_slice_blocks
  Why: Core ``compute_mamba_state_slice_blocks`` divides every sub-block by
       ``attn_tp_size`` without accounting for Q/K head replication when
       ``attn_tp_size > num_k_heads``, which mixes channels or overruns slots
       during heterogeneous-TP P/D transfer.
  How: AROUND ``compute_mamba_state_slice_blocks`` resolves ``(full_dim, head_dim)``
       sub-blocks with ``resolve_conv_subblock``, deduplicates replicated
       writers during aggregation, and rejects missing/mismatched metadata when
       channels are replicated.
  Upstream PR or issue: not filed (Qwen3.8 TPU bring-up).
  Remove when: core ``compute_mamba_state_slice_blocks`` supports replicated
       conv sub-blocks.

guard_qwen3_5_text_mrope_forward, remap_qwen3_5_text_vl_checkpoint_weights
  Why: Text-only serving via ``qwen3_5_text.Qwen3_5MoeForCausalLM`` on a
       VL-packaged checkpoint with ``mrope_section`` in ``rope_parameters`` has
       ``forward_batch.mrope_positions is None`` (causing core ``forward`` to
       overwrite ``positions`` with ``None``) and ships weights under
       ``model.language_model.*`` / ``language_model.*`` alongside unused
       ``model.visual.*`` and ``mtp.*`` keys.
  How: AROUND ``qwen3_5_text.Qwen3_5ForCausalLM.forward`` skips the
       ``mrope_positions`` substitution when ``forward_batch.mrope_positions``
       is ``None``. BEFORE ``qwen3_5_text.Qwen3_5ForCausalLM.load_weights``
       lazily skips visual/MTP keys and remaps ``model.language_model.*``,
       ``language_model.*``, and ``model.lm_head.weight`` onto the text
       namespace (leaving Kev ``pooler`` loads untouched).
  Upstream PR or issue: not filed (Qwen3.8 TPU bring-up).
  Remove when: core ``qwen3_5_text.Qwen3_5ForCausalLM`` guards
       ``mrope_positions is not None`` and normalizes VL checkpoint prefixes.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Sequence
from types import SimpleNamespace
from typing import List, Optional, Tuple, Union

import torch

from sglang.srt.distributed.utils import divide, get_group_rank_size

ConvShardGroup = Union[int, Tuple[int, int], Sequence[int]]

_QWEN3_5_SKIP_PREFIXES = ("model.visual.", "visual.", "mtp.", "model.mtp.")


class _ReplicatedKeyHeadsConfigProxy:
    """Delegate all config attributes while exposing replicated GDN key heads."""

    def __init__(self, base_config, replicated_num_k_heads: int) -> None:
        self._base_config = base_config
        self.linear_num_key_heads = replicated_num_k_heads
        self.linear_num_key_heads_cpu = replicated_num_k_heads

    def __getattr__(self, name: str):
        return getattr(self._base_config, name)


def resolve_conv_subblock(entry: ConvShardGroup, tp_size: int) -> Tuple[int, int]:
    """Return ``(local_sub_dim, tp_rep)`` for one conv sub-block at ``tp_size``.

    ``entry`` is either ``(full_dim, head_dim)`` (head-sharded at ``head_dim``
    granularity and replicated when ``tp_size > full_dim // head_dim``) or a
    plain ``int`` ``full_dim`` (unreplicated; must divide evenly by ``tp_size``).
    """
    if tp_size <= 0:
        raise ValueError(f"Attention TP size must be positive: tp_size={tp_size}")
    if isinstance(entry, (tuple, list)):
        if len(entry) != 2:
            raise ValueError(
                f"Expected (full_dim, head_dim) conv_shard_groups entry, got {entry!r}"
            )
        full_sd, head_sd = int(entry[0]), int(entry[1])
        if full_sd <= 0 or head_sd <= 0 or full_sd % head_sd != 0:
            raise ValueError(
                f"Invalid conv_shard_groups entry {(full_sd, head_sd)}: "
                "full_dim must be positive and divisible by head_dim"
            )
        num_heads = full_sd // head_sd
        if num_heads >= tp_size:
            if num_heads % tp_size != 0:
                raise ValueError(
                    f"Conv sub-block num_heads={num_heads} (full_dim={full_sd}, "
                    f"head_dim={head_sd}) is not divisible by attn_tp_size={tp_size}"
                )
            return full_sd // tp_size, 1
        if tp_size % num_heads != 0:
            raise ValueError(
                f"attn_tp_size={tp_size} is not divisible by conv sub-block "
                f"num_heads={num_heads} (full_dim={full_sd}, head_dim={head_sd})"
            )
        return head_sd, tp_size // num_heads

    full_sd = int(entry)
    if full_sd <= 0:
        raise ValueError(
            f"Invalid conv_shard_groups entry {full_sd}: full_dim must be positive"
        )
    if full_sd % tp_size != 0:
        raise ValueError(
            f"Unreplicated conv sub-block full_dim={full_sd} is not divisible by "
            f"attn_tp_size={tp_size}"
        )
    return full_sd // tp_size, 1


def conv_subblock_full_dim(entry: ConvShardGroup) -> int:
    """Return the unreplicated logical width of one ``conv_shard_groups`` entry."""
    if isinstance(entry, (tuple, list)):
        if len(entry) != 2:
            raise ValueError(
                f"Expected (full_dim, head_dim) conv_shard_groups entry, got {entry!r}"
            )
        return int(entry[0])
    return int(entry)


def _replicated_mamba_v2_loader(
    shard_spec: list[tuple[int, int, bool]],
    tp_size: int,
    tp_rank: int,
):
    def loader(param: torch.Tensor, loaded_weight: torch.Tensor) -> None:
        boundary, loaded_boundary = 0, 0
        for full_dim, extra, duplicate_groups in shard_spec:
            shard_size = full_dim // tp_size
            if duplicate_groups:
                unreplicated_dim = full_dim - extra
                assert unreplicated_dim > 0 and full_dim % unreplicated_dim == 0, (
                    f"Invalid replicated shard spec: full_dim={full_dim}, extra={extra}"
                )
                rep = full_dim // unreplicated_dim
                rank = tp_rank // rep
            else:
                rank = tp_rank
            loaded_skip = rank * shard_size
            loaded_start_idx = loaded_boundary + loaded_skip
            take = min(shard_size, full_dim - extra - loaded_skip)
            param.data[boundary : (boundary + take), ...] = loaded_weight[
                loaded_start_idx : (loaded_start_idx + take)
            ]
            boundary += shard_size
            loaded_boundary += full_dim - extra

    return loader


def replicated_mamba_v2_sharded_weight_loader(
    original,
    shard_spec: list[tuple[int, int, bool]],
    tp_size: int,
    tp_rank: int,
):
    if not any(duplicate_groups for _, _, duplicate_groups in shard_spec):
        return original(shard_spec, tp_size, tp_rank)
    return _replicated_mamba_v2_loader(shard_spec, tp_size, tp_rank)


def init_qwen3_5_gdn_qk_replication(
    original,
    self,
    config,
    layer_id: int,
    *args,
    **kwargs,
) -> None:
    from sglang.srt.layers.attention.mamba.mamba import (
        mamba_v2_sharded_weight_loader,
    )
    from sglang.srt.models import qwen3_5 as qwen3_5_mod

    parallel_group = qwen3_5_mod.linear_attn_parallel_group()
    _, attn_tp_size = qwen3_5_mod.resolve_linear_parallel_group(parallel_group)
    num_v_heads = (
        config.linear_num_value_heads
        if not qwen3_5_mod._is_cpu
        else config.linear_num_value_heads_cpu
    )
    num_k_heads = (
        config.linear_num_key_heads
        if not qwen3_5_mod._is_cpu
        else config.linear_num_key_heads_cpu
    )

    assert num_v_heads % attn_tp_size == 0, (
        f"linear_num_value_heads ({num_v_heads}) must be divisible by "
        f"attn_tp_size ({attn_tp_size})."
    )
    assert num_k_heads % attn_tp_size == 0 or attn_tp_size % num_k_heads == 0, (
        f"linear_num_key_heads ({num_k_heads}) and attn_tp_size "
        f"({attn_tp_size}) must divide one another."
    )

    if attn_tp_size > num_k_heads:
        qk_rep = attn_tp_size // num_k_heads
        orig_key_dim = config.linear_key_head_dim * num_k_heads
        replicated_num_k_heads = num_k_heads * qk_rep
        replicated_key_dim = orig_key_dim * qk_rep
        proxy_config = _ReplicatedKeyHeadsConfigProxy(config, replicated_num_k_heads)
        original(self, proxy_config, layer_id, *args, **kwargs)
        self.config = config
        self.qk_rep = qk_rep
        self.local_num_k_heads = replicated_num_k_heads // attn_tp_size
        self.local_num_v_heads = num_v_heads // attn_tp_size
        self.local_key_dim = self.local_num_k_heads * self.head_k_dim
        self.replicated_key_dim = replicated_key_dim
        self.in_proj_qkvz._checkpoint_output_sizes = [
            orig_key_dim,
            orig_key_dim,
            self.value_dim,
            self.value_dim,
        ]
        self.in_proj_qkvz._shard_tp_reps = (qk_rep, qk_rep, 1, 1)
        query_key_settings = (
            replicated_key_dim,
            replicated_key_dim - orig_key_dim,
            True,
        )
        value_settings = (self.value_dim, 0, False)
        self._override_weight_loader(
            self.conv1d.weight,
            mamba_v2_sharded_weight_loader(
                [query_key_settings, query_key_settings, value_settings],
                self.attn_tp_size,
                self.attn_tp_rank,
            ),
        )
    else:
        original(self, config, layer_id, *args, **kwargs)
        self.qk_rep = 1
        self.local_num_k_heads = num_k_heads // attn_tp_size
        self.local_num_v_heads = num_v_heads // attn_tp_size
        self.local_key_dim = self.local_num_k_heads * self.head_k_dim
        self.replicated_key_dim = self.key_dim

    # Eagerly evaluate _fused_input_proj_cpu_enabled outside torch.compile so the
    # first compiled forward does not mutate LazyValue._creator and invalidate
    # Dynamo guards on the second call under fail_on_recompile.
    if not qwen3_5_mod._is_cpu:
        lazy = getattr(self, "_fused_input_proj_cpu_enabled", None)
        if lazy is not None:
            _ = lazy.value


def get_qwen3_5_gdn_split_sizes(original, module, param, loaded_shard_id):
    checkpoint_sizes = getattr(module, "_checkpoint_output_sizes", None)
    if checkpoint_sizes is None:
        return original(module, param, loaded_shard_id)
    orig_sizes = module.output_sizes
    module.output_sizes = checkpoint_sizes
    try:
        return original(module, param, loaded_shard_id)
    finally:
        module.output_sizes = orig_sizes


def make_qwen3_5_gdn_packed_weight_loader(
    original, cls, module, original_weight_loader
):
    def _call_single_shard(param, loaded_weight, loaded_shard_id=None):
        shard_tp_reps = getattr(module, "_shard_tp_reps", None)
        rep = (
            shard_tp_reps[loaded_shard_id]
            if shard_tp_reps is not None and isinstance(loaded_shard_id, int)
            else 1
        )
        if rep > 1 and not getattr(module, "use_presharded_weights", False):
            if hasattr(module, "tp_group"):
                orig_tp_group = module.tp_group
                orig_tp_rank, orig_tp_size = get_group_rank_size(orig_tp_group)
                module.tp_group = SimpleNamespace(
                    rank_in_group=orig_tp_rank // rep,
                    world_size=orig_tp_size,
                )
                try:
                    return original_weight_loader(param, loaded_weight, loaded_shard_id)
                finally:
                    module.tp_group = orig_tp_group
            orig_tp_rank = module.tp_rank
            module.tp_rank = orig_tp_rank // rep
            try:
                return original_weight_loader(param, loaded_weight, loaded_shard_id)
            finally:
                module.tp_rank = orig_tp_rank
        return original_weight_loader(param, loaded_weight, loaded_shard_id)

    wrapped = original(cls, module, _call_single_shard)

    def weight_loader(param, loaded_weight, loaded_shard_id=None):
        if (
            loaded_shard_id is None
            and hasattr(module, "_checkpoint_output_sizes")
            and not getattr(module, "use_presharded_weights", False)
        ):
            loaded_shard_id = tuple(range(len(module.output_sizes)))
        return wrapped(param, loaded_weight, loaded_shard_id)

    return weight_loader


def validate_extra_groups_for_head_shards(ngroups: int, tp_size: int) -> None:
    if ngroups % tp_size != 0:
        divide(tp_size, ngroups)


def annotate_gdn_conv_shard_groups(
    original,
    *,
    tp_world_size: int,
    intermediate_size: int,
    n_groups: int,
    num_heads: int,
    head_dim: int,
    state_size: int,
    conv_kernel: int,
    conv_shard_groups: Optional[List[ConvShardGroup]] = None,
):
    shape = original(
        tp_world_size=tp_world_size,
        intermediate_size=intermediate_size,
        n_groups=n_groups,
        num_heads=num_heads,
        head_dim=head_dim,
        state_size=state_size,
        conv_kernel=conv_kernel,
        conv_shard_groups=conv_shard_groups,
    )
    if (
        conv_shard_groups is not None
        and len(conv_shard_groups) == 3
        and all(isinstance(x, int) for x in conv_shard_groups)
        and state_size > 0
        and head_dim > 0
        and list(conv_shard_groups)
        == [
            n_groups * state_size,
            n_groups * state_size,
            intermediate_size,
        ]
    ):
        return dataclasses.replace(
            shape,
            conv_shard_groups=[
                (n_groups * state_size, state_size),
                (n_groups * state_size, state_size),
                (intermediate_size, head_dim),
            ],
        )
    return shape


def compute_replicated_mamba_state_slice_blocks(
    original,
    src_dim: int,
    dst_dim: int,
    src_attn_tp_size: int,
    dst_attn_tp_size: int,
    dst_tp_rank_in_group: int,
    local_tp_rank_in_group: int,
    conv_shard_groups: Optional[List[ConvShardGroup]] = None,
) -> List[Tuple[int, int, int]]:
    if src_attn_tp_size <= 0 or dst_attn_tp_size <= 0:
        raise ValueError(
            f"Attention TP sizes must be positive: src={src_attn_tp_size}, "
            f"dst={dst_attn_tp_size}"
        )
    larger_tp = max(src_attn_tp_size, dst_attn_tp_size)
    smaller_tp = min(src_attn_tp_size, dst_attn_tp_size)
    if larger_tp % smaller_tp != 0:
        raise ValueError(
            "One attention TP size must divide the other for Mamba state slice "
            f"transfer: src={src_attn_tp_size}, dst={dst_attn_tp_size}"
        )

    if conv_shard_groups is None:
        if src_dim * src_attn_tp_size != dst_dim * dst_attn_tp_size:
            raise ValueError(
                "Mamba state tensor has replicated channels across attention TP "
                f"(src_dim={src_dim} * src_tp={src_attn_tp_size} != "
                f"dst_dim={dst_dim} * dst_tp={dst_attn_tp_size}), which requires "
                "conv_shard_groups metadata for heterogeneous TP transfer"
            )
        return original(
            src_dim,
            dst_dim,
            src_attn_tp_size,
            dst_attn_tp_size,
            dst_tp_rank_in_group,
            local_tp_rank_in_group,
            conv_shard_groups=None,
        )

    src_subs = [resolve_conv_subblock(e, src_attn_tp_size) for e in conv_shard_groups]
    dst_subs = [resolve_conv_subblock(e, dst_attn_tp_size) for e in conv_shard_groups]
    expected_src_dim = sum(s for s, _ in src_subs)
    expected_dst_dim = sum(d for d, _ in dst_subs)
    if expected_src_dim != src_dim or expected_dst_dim != dst_dim:
        raise ValueError(
            "Mamba conv_shard_groups does not match per-rank conv dims: "
            f"conv_shard_groups={conv_shard_groups}, "
            f"src_dim={src_dim} (expected {expected_src_dim} at tp={src_attn_tp_size}), "
            f"dst_dim={dst_dim} (expected {expected_dst_dim} at tp={dst_attn_tp_size})"
        )

    blocks: List[Tuple[int, int, int]] = []
    src_off = 0
    dst_off = 0
    if src_attn_tp_size > dst_attn_tp_size:
        for (src_sub, src_rep), (dst_sub, dst_rep) in zip(src_subs, dst_subs):
            dup_writers = max(1, src_rep // dst_rep)
            if local_tp_rank_in_group % dup_writers == 0:
                dst_sub_off = ((local_tp_rank_in_group // src_rep) * src_sub) % dst_sub
                blocks.append((src_off, dst_off + dst_sub_off, src_sub))
            src_off += src_sub
            dst_off += dst_sub
        return blocks

    for (src_sub, _), (dst_sub, dst_rep) in zip(src_subs, dst_subs):
        src_sub_off = ((dst_tp_rank_in_group // dst_rep) * dst_sub) % src_sub
        blocks.append((src_off + src_sub_off, dst_off, dst_sub))
        src_off += src_sub
        dst_off += dst_sub
    return blocks


def guard_qwen3_5_text_mrope_forward(
    original,
    self,
    input_ids,
    positions,
    forward_batch,
    *args,
    **kwargs,
):
    if self.is_mrope_enabled and forward_batch.mrope_positions is None:
        self.is_mrope_enabled = False
        try:
            return original(self, input_ids, positions, forward_batch, *args, **kwargs)
        finally:
            self.is_mrope_enabled = True
    return original(self, input_ids, positions, forward_batch, *args, **kwargs)


def _remap_qwen3_5_text_weights(weights):
    for name, loaded_weight in weights:
        if name.startswith(_QWEN3_5_SKIP_PREFIXES):
            continue
        if name.startswith("model.language_model."):
            name = "model." + name[len("model.language_model.") :]
        elif name.startswith("language_model."):
            name = name[len("language_model.") :]
        if name == "model.lm_head.weight":
            name = "lm_head.weight"
        yield name, loaded_weight


def remap_qwen3_5_text_vl_checkpoint_weights(self, *args, **kwargs):
    if getattr(self, "pooler", None) is not None:
        return None
    if args:
        weights = args[0]
        rest = args[1:]
        return (self, _remap_qwen3_5_text_weights(weights), *rest), kwargs
    if "weights" in kwargs:
        new_kwargs = dict(kwargs)
        new_kwargs["weights"] = _remap_qwen3_5_text_weights(kwargs["weights"])
        return (self,), new_kwargs
    return None


def hook_specs():
    from sglang.srt.plugins.hook_registry import HookType

    gdn = "sglang.srt.models.qwen3_5.Qwen3_5GatedDeltaNet"
    text_lm = "sglang.srt.models.qwen3_5_text.Qwen3_5ForCausalLM"
    return [
        (f"{gdn}.__init__", init_qwen3_5_gdn_qk_replication, HookType.AROUND),
        (
            f"{gdn}._get_split_sizes_for_param",
            get_qwen3_5_gdn_split_sizes,
            HookType.AROUND,
        ),
        (
            f"{gdn}._make_packed_weight_loader",
            make_qwen3_5_gdn_packed_weight_loader,
            HookType.AROUND,
        ),
        (
            "sglang.srt.layers.attention.mamba.mamba.mamba_v2_sharded_weight_loader",
            replicated_mamba_v2_sharded_weight_loader,
            HookType.AROUND,
        ),
        (
            "sglang.srt.configs.mamba_utils.extra_groups_for_head_shards",
            validate_extra_groups_for_head_shards,
            HookType.BEFORE,
        ),
        (
            "sglang.srt.configs.mamba_utils.Mamba2StateShape.create",
            annotate_gdn_conv_shard_groups,
            HookType.AROUND,
        ),
        (
            "sglang.srt.disaggregation.utils.compute_mamba_state_slice_blocks",
            compute_replicated_mamba_state_slice_blocks,
            HookType.AROUND,
        ),
        (f"{text_lm}.forward", guard_qwen3_5_text_mrope_forward, HookType.AROUND),
        (
            f"{text_lm}.load_weights",
            remap_qwen3_5_text_vl_checkpoint_weights,
            HookType.BEFORE,
        ),
    ]
