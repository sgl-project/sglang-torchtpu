# SPDX-License-Identifier: Apache-2.0
"""DSpark greedy Markov drafts over the vocab split across the attention-DP
ranks (SGLANG_TPU_DSV41_DSPARK_MARKOV_SHARD).

``dspark.greedy_markov_drafts`` reads the whole Markov tables at every draft
step: the w1 row lookup is a one-hot matmul over the full vocab and the bias is
``latent @ w2.T`` (2 x ~66 MB per step, ~0.3 ms a cycle at c4/c32), after the
vocab-parallel head has already all-to-all'd full-vocab logits back to every
rank. Here, as the vocab-parallel head does for the logits, rank i holds vocab
rows [i*V/W, (i+1)*V/W) of the head, w1 and w2, and every rank works on every
rank's rows:

1. gather every rank's draft rows and anchor ids;
2. score them against the local head slice, once for all gamma steps;
3. per step: the owner of each previous token contributes its w1 row (local
   one-hot, psum -> the exact latent; with
   SGLANG_TPU_DSV41_DSPARK_MARKOV_FEWER_COLLECTIVES every rank reads the row
   from the full w1 it already holds, and the (value, index) gathers below are
   one packed all-to-all), every rank adds its slice of the bias
   and takes its local argmax, and the (value, index) pairs are gathered; the
   global pick is the largest value, ties to the lowest rank, i.e. the lowest
   vocab index, as torch.argmax's first maximum;
4. return each rank's own rows.

Each logit and bias is the same dot product as the unsharded path, rounded the
same way, so the drafts are equal on CPU; on TPU the smaller matmuls may reorder
the FP32 reductions (the vocab-parallel head's caveat), so a near-tie can flip.
The collectives pair across ranks: the DP lockstep draft forward calls it on
every rank with the same row count, as for the vocab-parallel head.

Note the Markov tables are sliced at load; the rank offset enters as a sharded
input rather than an axis index.
"""

import functools
import logging
from collections.abc import Callable

import torch

logger = logging.getLogger(__name__)

_AXIS = "model"
_W1 = "_tpu_markov_w1_slice"
_W2 = "_tpu_markov_w2_slice"
_RANK = "_tpu_markov_rank"
_FEWER = "_tpu_markov_fewer"
_DROP = "_tpu_markov_drop_w1_slice"
_LOGGED: set = set()


def make_markov(
    mesh, world: int, vocab: int, gamma: int, fewer: bool = False, drop: bool = False
):
    """The SPMD drafts over ``mesh``: (normed rows [W*bs*gamma, D] bf16, anchor
    ids [W*bs] int32, rank [W] int32, head [V, D], w1 [V, R], w2 [V, R]), all
    sharded on axis 0, -> drafts [W*bs, gamma] int32 sharded on axis 0.

    ``fewer`` (SGLANG_TPU_DSV41_DSPARK_MARKOV_FEWER_COLLECTIVES): a 7th input, the
    full w1 [V, R] replicated on every rank. Each step's latent row is a local
    gather from it instead of the one-owner psum, and the step's (max, argmax)
    exchange packs both into one all-to-all. For a finite w1 the drafts are bitwise
    identical: the psum adds zeros to the owner's row, so the latent equals the row
    up to the sign of zero entries (-0.0 + 0.0 = +0.0), which no product or sum
    downstream can tell apart. A non-finite w1 would not be (0 * inf is NaN in the
    one-hot dot); prepare_markov_shard keeps the psum path then.

    ``drop`` (with ``fewer``; SGLANG_TPU_DSV41_MARKOV_DROP_UNUSED_W1_SLICE): the
    w1 slice, which the fewer drafts never read, is not an input (x, prev, rank,
    head, w2, w1_full). Kept as an operand, lowering discards its uses while the
    deferred traversal still references it, so every DSpark draft block compile
    took direct_compile's retain-on-missing-input fallback. Same body, one
    argument fewer: the drafts are identical."""
    import jax
    import jax.numpy as jnp
    from jax.sharding import PartitionSpec as P

    assert vocab % world == 0, f"vocab {vocab} is not divisible by {world} ranks"
    shard = vocab // world

    def gather(v):
        """Every rank's ``v`` stacked on a new axis 0: the vocab-parallel head's
        all-to-all of W copies (XLA's all-gather was unsafe there)."""
        copies = jnp.broadcast_to(v[None], (world, *v.shape))
        flat = copies.reshape(world * v.shape[0], *v.shape[1:])
        every = jax.lax.all_to_all(flat, _AXIS, 0, 0, tiled=True)
        return every.reshape(world, *v.shape)

    def local(x, prev, rank, w, w1, w2, w1_full=None):
        rows, width = x.shape
        bs = prev.shape[0]
        every = gather(x).reshape(world * rows, width)
        prev = gather(prev).reshape(world * bs)
        # As the vocab-parallel head: FP32 dot rounded once to BF16, then FP32.
        base = (
            jax.lax.dot_general(
                every, w, (((1,), (1,)), ((), ())), preferred_element_type=jnp.float32
            )
            .astype(jnp.bfloat16)
            .astype(jnp.float32)
        )
        base = base.reshape(world * bs, gamma, shard)
        offset = rank[0] * shard
        lanes = jnp.arange(shard, dtype=jnp.int32)
        drafts = []
        for step in range(gamma):
            if w1_full is not None:
                assert w1_full.shape[0] >= vocab
                if w1 is not None:
                    assert w1_full.shape[1] == w1.shape[1]
                    assert w1_full.dtype == w1.dtype, (w1_full.dtype, w1.dtype)
                else:
                    # drop: no slice to check against; w2 has the latent width
                    # (its dtype may be FP32), and fewer requires a BF16 w1.
                    assert w1_full.shape[1] == w2.shape[1], (w1_full.shape, w2.shape)
                    assert w1_full.dtype == jnp.bfloat16, w1_full.dtype
                # The owner's row, read locally; ids outside the vocabulary get zeros,
                # as no owner matches them in the psum below.
                valid = (prev >= 0) & (prev < vocab)
                rowv = jnp.take(w1_full, jnp.clip(prev, 0, vocab - 1), axis=0)
                latent = jnp.where(valid[:, None], rowv, jnp.zeros_like(rowv))
            else:
                one_hot = ((prev - offset)[:, None] == lanes[None, :]).astype(w1.dtype)
                # One owner contributes its row, the others zeros: the sum is exact.
                part = jax.lax.dot_general(
                    one_hot,
                    w1,
                    (((1,), (0,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                latent = jax.lax.psum(part, _AXIS).astype(w1.dtype)
            bias = (
                jax.lax.dot_general(
                    latent.astype(w2.dtype),
                    w2,
                    (((1,), (1,)), ((), ())),
                    preferred_element_type=jnp.float32,
                )
                .astype(w2.dtype)
                .astype(jnp.float32)
            )
            score = base[:, step] + bias
            value = jnp.max(score, axis=-1)
            index = jnp.argmax(score, axis=-1).astype(jnp.int32) + offset
            if w1_full is not None:
                # One exchange: the f32 maxima as int32 bits beside the argmax ids.
                packed = jnp.stack(
                    [jax.lax.bitcast_convert_type(value, jnp.int32), index]
                )
                every = gather(packed)  # [W, 2, n]
                values = jax.lax.bitcast_convert_type(every[:, 0], jnp.float32)
                indices = every[:, 1]
            else:
                values, indices = gather(value), gather(index)
            best = jnp.argmax(values, axis=0)  # first maximum: the lowest rank
            prev = jnp.take_along_axis(indices, best[None], axis=0)[0]
            drafts.append(prev)
        mine = jnp.stack(drafts, axis=1)
        return jax.lax.dynamic_slice(mine, (rank[0] * bs, 0), (bs, gamma))

    specs = (
        P(_AXIS, None),
        P(_AXIS),
        P(_AXIS),
        P(_AXIS, None),
        P(_AXIS, None),
        P(_AXIS, None),
    )

    if fewer and drop:

        def local_dropped(x, prev, rank, w, w2, w1_full):
            return local(x, prev, rank, w, None, w2, w1_full)

        def drafts(x, prev, rank, w, w2, w1_full):
            return jax.shard_map(
                local_dropped,
                mesh=mesh,
                in_specs=specs[:4] + specs[5:] + (P(),),
                out_specs=P(_AXIS, None),
                check_vma=False,
            )(x, prev, rank, w, w2, w1_full)

        return drafts

    if fewer:

        def drafts(x, prev, rank, w, w1, w2, w1_full):
            return jax.shard_map(
                local,
                mesh=mesh,
                in_specs=specs + (P(),),
                out_specs=P(_AXIS, None),
                check_vma=False,
            )(x, prev, rank, w, w1, w2, w1_full)

        return drafts

    def drafts(x, prev, rank, w, w1, w2):
        return jax.shard_map(
            local,
            mesh=mesh,
            in_specs=specs,
            out_specs=P(_AXIS, None),
            check_vma=False,
        )(x, prev, rank, w, w1, w2)

    return drafts


def _fewer_collectives(w1: torch.Tensor) -> bool:
    """Whether the fewer-collectives drafts apply: the flag is on and w1 is finite
    (the condition for them to equal the psum path); decided once at load."""
    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_DSPARK_MARKOV_FEWER_COLLECTIVES.get():
        return False
    # A BF16 one-hot product is exact on the MXU; an FP32 table would be rounded
    # by the default-precision dot but not by the gather.
    if w1.dtype != torch.bfloat16:
        logger.warning("DSpark Markov fewer collectives off: w1 is %s", w1.dtype)
        return False
    if bool(torch.isfinite(w1).all()):
        return True
    logger.warning("DSpark Markov fewer collectives off: w1 has non-finite entries")
    return False


def _drop_w1_slice(fewer: bool) -> bool:
    """Whether the fewer op drops its unread w1 slice operand (decided once at
    load, logged once)."""
    from sglang_tpu.envs import envs as tpu_envs

    flag = tpu_envs.SGLANG_TPU_DSV41_MARKOV_DROP_UNUSED_W1_SLICE.get()
    used = bool(flag and fewer)
    why = "flag_off" if not flag else ("fewer_collectives" if fewer else "no_fewer")
    if ("drop", used, why) not in _LOGGED:
        _LOGGED.add(("drop", used, why))
        logger.info("[dsv41] site=markov_drop_w1_slice used=%s why=%s", used, why)
    return used


@functools.cache
def _build_op(
    world: int,
    vocab: int,
    width: int,
    rank_dim: int,
    gamma: int,
    fewer: bool,
    drop: bool,
) -> Callable:
    """The torch op of ``make_markov``; builds the mesh, so call it at load.
    Each form has its own op name: ``_fc`` (7 operands), ``_fc6`` (``drop``)."""
    import jax
    from jax.sharding import PartitionSpec as P
    from torch_tpu._internal.pallas import get_pallas_mesh

    from sglang_tpu.pallas_jax_op import cpu_export_jax_op

    mesh = get_pallas_mesh((_AXIS,), (world,))
    fn = make_markov(mesh, world, vocab, gamma, fewer, drop and fewer)
    specs = (
        P(_AXIS, None),
        P(_AXIS),
        P(_AXIS),
        P(_AXIS, None),
        P(_AXIS, None),
        P(_AXIS, None),
    )
    name = f"sglang_tpu_pallas::dsv41_dspark_markov_w{world}_v{vocab}_d{width}_r{rank_dim}_g{gamma}"
    if fewer and drop:

        def _wrapped_dropped(
            x: jax.Array,
            prev: jax.Array,
            rank: jax.Array,
            w: jax.Array,
            w2: jax.Array,
            w1_full: jax.Array,
        ) -> jax.Array:
            return fn(x, prev, rank, w, w2, w1_full)

        return cpu_export_jax_op(
            name + "_fc6",
            _wrapped_dropped,
            mesh=mesh,
            input_partition_specs=specs[:4] + specs[5:] + (P(),),
            output_partition_specs=(P(_AXIS, None),),
        )
    if fewer:

        def _wrapped_fewer(
            x: jax.Array,
            prev: jax.Array,
            rank: jax.Array,
            w: jax.Array,
            w1: jax.Array,
            w2: jax.Array,
            w1_full: jax.Array,
        ) -> jax.Array:
            return fn(x, prev, rank, w, w1, w2, w1_full)

        return cpu_export_jax_op(
            name + "_fc",
            _wrapped_fewer,
            mesh=mesh,
            input_partition_specs=specs + (P(),),
            output_partition_specs=(P(_AXIS, None),),
        )

    def _wrapped(
        x: jax.Array,
        prev: jax.Array,
        rank: jax.Array,
        w: jax.Array,
        w1: jax.Array,
        w2: jax.Array,
    ) -> jax.Array:
        return fn(x, prev, rank, w, w1, w2)

    return cpu_export_jax_op(
        name,
        _wrapped,
        mesh=mesh,
        input_partition_specs=specs,
        output_partition_specs=(P(_AXIS, None),),
    )


def prepare_markov_shard(model) -> bool:
    """Slice this rank's vocab rows of the draft's Markov tables into buffers and
    build the op, at load (outside any trace). Returns whether it is ready."""
    import torch.distributed as dist

    from sglang_tpu.envs import envs as tpu_envs

    if not tpu_envs.SGLANG_TPU_DSV41_DSPARK_MARKOV_SHARD.get():
        return False
    head = model.markov_head
    vocab = int(head.vocab_size)
    world, rank = dist.get_world_size(), dist.get_rank()
    w1 = head.markov_w1.weight
    if vocab % world or w1.device.type != "tpu":
        logger.info(
            "DSpark Markov shard off: vocab %d over %d ranks on %s",
            vocab,
            world,
            w1.device,
        )
        return False
    shard = vocab // world
    rows = slice(rank * shard, (rank + 1) * shard)
    head.register_buffer(_W1, w1.data[rows].contiguous().clone(), persistent=False)
    head.register_buffer(
        _W2, head.markov_w2.weight.data[rows].contiguous().clone(), persistent=False
    )
    head.register_buffer(
        _RANK,
        torch.tensor([rank], dtype=torch.int32, device=w1.device),
        persistent=False,
    )
    fewer = _fewer_collectives(w1.data)
    setattr(head, _FEWER, fewer)
    drop = _drop_w1_slice(fewer)
    setattr(head, _DROP, drop)
    lm_width = int(model.config.hidden_size)
    _build_op(world, vocab, lm_width, int(w1.shape[1]), int(model.gamma), fewer, drop)
    logger.info(
        "DSpark Markov shard: rank %d holds vocab rows [%d, %d) of w1/w2",
        rank,
        rows.start,
        rows.stop,
    )
    return True


def applies(model, bs: int) -> bool:
    """Whether the sharded drafts serve this draft call; logged once per bs."""
    from sglang_tpu.models.deepseek_v41.vocab_parallel_head import VocabParallelLMHead

    used = isinstance(model.lm_head, VocabParallelLMHead) and (
        getattr(model.markov_head, _W1, None) is not None
    )
    key = (int(bs), used)
    if key not in _LOGGED:
        _LOGGED.add(key)
        logger.info("[dsv41] site=dspark_markov_shard rows=%d used=%s", key[0], used)
        if getattr(model.markov_head, _FEWER, False):
            logger.info(
                "[dsv41] site=dspark_markov_fewer_collectives rows=%d used=%s",
                key[0],
                used,
            )
    return used


def sharded_drafts(
    model,
    normed: torch.Tensor,
    prev: torch.Tensor,
    *,
    out_dtype: "torch.dtype | None" = None,
) -> torch.Tensor:
    """[bs, gamma] drafts (out_dtype, default int64) from this rank's normed [bs * gamma, D]
    rows and [bs] int32 anchor ids; call only where ``applies``."""
    import torch.distributed as dist

    head = model.markov_head
    lm_head = model.lm_head
    fewer = bool(getattr(head, _FEWER, False))
    drop = fewer and bool(getattr(head, _DROP, False))
    # drop: the fewer op never reads the slice, so it is not even touched here.
    w1 = head.markov_w1.weight if drop else getattr(head, _W1)
    op = _build_op(
        dist.get_world_size(),
        int(head.vocab_size),
        int(lm_head.weight.shape[1]),
        int(w1.shape[1]),
        int(model.gamma),
        fewer,
        drop,
    )
    x, prev, rank = (
        normed.to(torch.bfloat16),
        prev.to(torch.int32),
        getattr(head, _RANK),
    )
    # The full w1 is the live table itself: weight updates in place reach it.
    if drop:
        out = op(x, prev, rank, lm_head.weight, getattr(head, _W2), w1)
    elif fewer:
        out = op(
            x, prev, rank, lm_head.weight, w1, getattr(head, _W2), head.markov_w1.weight
        )
    else:
        out = op(x, prev, rank, lm_head.weight, w1, getattr(head, _W2))
    return out.to(torch.int64 if out_dtype is None else out_dtype)


def refresh_markov_shard(head) -> None:
    """Copy this rank's rows of the live w1/w2 into the existing slice buffers in
    place, so compiled programs that captured the buffers see the new values."""
    w1 = getattr(head, _W1)
    shard = int(w1.shape[0])
    start = int(getattr(head, _RANK).cpu()[0]) * shard
    w1.copy_(head.markov_w1.weight.data[start : start + shard])
    if getattr(head, _FEWER, False) and not bool(
        torch.isfinite(head.markov_w1.weight.data).all()
    ):
        logger.error(
            "DSpark Markov fewer collectives: the updated w1 has non-finite entries;"
            " drafts may differ from the psum path until restart"
        )
    getattr(head, _W2).copy_(head.markov_w2.weight.data[start : start + shard])


def tpu_dsv41_dspark_refresh_markov_after_direct_update(result, model, named_tensors):
    """AFTER _model_load_weights_direct: the raw update API bypasses
    post_load_weights, so refresh the slices of any Markov table it wrote."""
    heads = {}
    for name, _ in named_tensors:
        module_path, _, param = name.rpartition(".")
        head_path, _, table = module_path.rpartition(".")
        if param != "weight" or table not in ("markov_w1", "markov_w2"):
            continue
        head = model.get_submodule(head_path) if head_path else model
        if getattr(head, _W1, None) is not None:
            heads[id(head)] = head
    for head in heads.values():
        refresh_markov_shard(head)
    return result


def tpu_dsv41_dspark_prepare_markov_after_load(result, model, *args, **kwargs):
    """AFTER DeepseekV4ForCausalLMDSpark.post_load_weights."""
    prepare_markov_shard(model)
    return result
