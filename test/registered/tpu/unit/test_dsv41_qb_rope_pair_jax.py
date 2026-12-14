# SPDX-License-Identifier: Apache-2.0
"""DSV4.1 Q-B chip-pair numerics on TPU (JAX): the pair on the forward's shared
RoPE rows (SGLANG_TPU_DSV41_SHARED_ROPE_ROWS) equals the pair on positions + table;
the draft's wide-row pair (SGLANG_TPU_DSV41_DRAFT_QB_ROPE_WIDE_ROWS) equals the
per-rank op; at the draft's pair rows under the v14 c64 / c128 recipe env, the pair
with the resident head (SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD) equals it without.
JAX on TPU in its own module: test_dsv41_qb_rope.py pins JAX to CPU for its torch-TPU
tests, so a JAX-on-TPU test there always skips."""

import os
import sys

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=120,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

os.environ.setdefault("JAX_PLATFORMS", "tpu")

import pytest  # noqa: E402

pytest.importorskip("torch_tpu", reason="requires TorchTPU")
pytest.importorskip("jax")


@pytest.mark.parametrize(
    ("tokens", "fused", "head"),
    [(6, False, False), (16, False, True), (16, True, False), (48, True, True)],
)
def test_pair_from_shared_rope_rows_is_bitwise(tokens, fused, head):
    """SGLANG_TPU_DSV41_SHARED_ROPE_ROWS: the chip pair on the forward's shared
    rows (make_projection(from_rows=True)) equals the pair on positions + the
    lane-packed table bit for bit, out-of-range positions included; rows of other
    positions change it (positive control)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding

    from sglang_tpu.dsv4.rope import cos_sin_rows
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kernels.chip_pair import pair_ids
    from sglang_tpu.models.deepseek_v41 import qb_rope_pair as qp
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    if get_pallas_tpu_device_kind() != "TPU7x" or jax.default_backend() != "tpu":
        pytest.skip("requires a TPU7x JAX backend")
    if len(jax.devices()) < 2:
        pytest.skip("requires one chip's two cores")
    W = 2
    mesh = Mesh(np.array(jax.devices()[:W]), (qp.AXIS,))
    rng = np.random.default_rng(tokens)
    x = jnp.asarray(rng.standard_normal((W * tokens, 1280)), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(-400, 400, (1280, 32768)), jnp.float8_e4m3fn)
    s = jnp.asarray(rng.uniform(1e-4, 1e-2, (32768,)), jnp.float32)
    ang = rng.uniform(0, 6.28, (4097, 32))
    plain = np.concatenate([np.cos(ang), np.sin(ang)], 1).astype(np.float32)
    table = jnp.asarray(np.concatenate([plain, plain[-1:]]).reshape(-1, 128))
    pos = rng.integers(0, 4097, (W * tokens,))
    pos[:4] = (-1, 4097, 4096, 0)
    pos = jnp.asarray(pos, jnp.int32)
    ids = jnp.asarray([pair_ids(((0, 1),), r) for r in range(W)], jnp.int32).reshape(-1)
    head_copy = w[:, :4096] if head else None
    bits = lambda a: np.asarray(jax.lax.bitcast_convert_type(a, jnp.uint16))  # noqa: E731
    put = lambda a, spec: jax.device_put(a, NamedSharding(mesh, spec))  # noqa: E731

    with (
        tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED.override(fused),
        tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_MAX_ROWS.override(max(16, tokens)),
    ):
        today, specs, _ = qp.make_projection(mesh, 1, head, fused=fused)
        shared, rspecs, _ = qp.make_projection(
            mesh, 1, head, fused=fused, from_rows=True
        )
        common = (
            put(x, specs[0]),
            put(jnp.tile(w, (W, 1)), specs[1]),
            put(jnp.tile(s, W), specs[2]),
        )
        extra = (
            () if head_copy is None else (put(jnp.tile(head_copy, (W, 1)), specs[-1]),)
        )
        ref = jax.jit(today)(
            *common,
            put(pos, specs[3]),
            put(jnp.tile(table, (W, 1)), specs[4]),
            put(ids, specs[5]),
            *extra,
        )

        def run(p):
            return jax.jit(shared)(
                *common,
                put(cos_sin_rows(table, p), rspecs[3]),
                put(ids, rspecs[4]),
                *extra,
            )

        out = run(pos)
        control = run((pos + 1) % 4097)
    assert (bits(out) == bits(ref)).all()
    assert not (bits(control) == bits(ref)).all()


@pytest.mark.parametrize("tokens", [20, 40, 80])
def test_draft_wide_rows_pair_matches_per_rank(tokens):
    """SGLANG_TPU_DSV41_DRAFT_QB_ROPE_WIDE_ROWS: the fused flat chip pair over one
    chip's two cores (QB_ROPE_PAIR_FUSED + PAIR_FLAT, PAIR_MAX_ROWS 80) at the draft's
    20 / 40 / 80 rows per rank equals the per-rank fused op on each core's rows bit
    for bit (exact rows; 20 rows, not a multiple of 8, through any_rows). The
    per-rank op equals the draft's unfused wq_b + RoPE bit for bit
    (test_dsv41_qb_rope.test_qb_rope_matches_channelwise_linear_and_rope). A flipped
    input bit on one core changes that core's output (positive control)."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    from jax.sharding import Mesh, NamedSharding

    from sglang_tpu.dsv4.rope import cos_sin_rows
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.kernels.chip_pair import pair_ids
    from sglang_tpu.models.deepseek_v41 import qb_rope_pair as qp
    from sglang_tpu.models.deepseek_v41.kernels import qb_rope
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    if get_pallas_tpu_device_kind() != "TPU7x" or jax.default_backend() != "tpu":
        pytest.skip("requires a TPU7x JAX backend")
    if len(jax.devices()) < 2:
        pytest.skip("requires one chip's two cores")
    W = 2
    mesh = Mesh(np.array(jax.devices()[:W]), (qp.AXIS,))
    rng = np.random.default_rng(23 + tokens)
    x = jnp.asarray(rng.standard_normal((W * tokens, 1280)), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(-400, 400, (1280, 32768)), jnp.float8_e4m3fn)
    s = jnp.asarray(rng.uniform(1e-4, 1e-2, (32768,)), jnp.float32)
    ang = rng.uniform(0, 6.28, (4097, 32))
    plain = np.concatenate([np.cos(ang), np.sin(ang)], 1).astype(np.float32)
    table = jnp.asarray(np.concatenate([plain, plain[-1:]]).reshape(-1, 128))
    pos = jnp.asarray(rng.integers(0, 4097, (W * tokens,)), jnp.int32)
    ids = jnp.asarray([pair_ids(((0, 1),), r) for r in range(W)], jnp.int32).reshape(-1)
    bits = lambda a: np.asarray(jax.lax.bitcast_convert_type(a, jnp.uint16))  # noqa: E731
    put = lambda a, spec: jax.device_put(a, NamedSharding(mesh, spec))  # noqa: E731

    with (
        tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_FUSED.override(True),
        tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_FLAT.override(True),
        tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_PAIR_MAX_ROWS.override(80),
    ):
        assert qp.padded_rows(tokens) == -(-tokens // 16) * 16
        project, specs, _ = qp.make_projection(mesh, 1, fused=True, flat=True)

        def pair(xin):
            return jax.jit(project)(
                put(xin, specs[0]),
                put(jnp.tile(w, (W, 1)), specs[1]),
                put(jnp.tile(s, W), specs[2]),
                put(pos, specs[3]),
                put(jnp.tile(table, (W, 1)), specs[4]),
                put(ids, specs[5]),
            )

        out = pair(x)
        out_flipped = pair(x.at[3, 5].set(-x[3, 5] + jnp.bfloat16(1.0)))
    assert out.shape == (W * tokens, 64, 512)
    for r in range(W):
        rows = slice(r * tokens, (r + 1) * tokens)
        per_rank = qb_rope.fused_qb_rope(
            x[rows],
            w,
            s,
            cos_sin_rows(table, pos[rows]),
            exact_rows=True,
            any_rows=tokens % 8 != 0,
        )
        assert (bits(out[rows]) == bits(per_rank)).all(), f"core {r} differs"
    assert not (bits(out_flipped[:tokens]) == bits(out[:tokens])).all()


def _v14_recipe_env(name):
    """The SGLANG_* runtime env of the v14 c64 / c128 recipe, rendered from its
    config module (libtpu / XLA keys are left out: JAX is already initialized)."""
    import importlib
    from pathlib import Path

    root = str(Path(__file__).resolve().parents[4])
    if root not in sys.path:
        sys.path.insert(0, root)
    module = importlib.import_module(
        "benchmark.tpu.recipe.configs.deepseek_v41_flash_agx."
        f"deepseek_v41_flash_v14_{name}"
    )
    env = module.CONFIG["runtime_env"]
    return {k: str(v) for k, v in env.items() if k.startswith("SGLANG_")}


@pytest.mark.parametrize("rope", ["positions", "rows"])
@pytest.mark.parametrize("tokens", [5, 10, 20, 40, 80])
@pytest.mark.parametrize("recipe", ["c64", "c128"])
def test_draft_pair_resident_head_is_bitwise(recipe, tokens, rope, monkeypatch):
    """SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD at the DSpark draft's Q-B + RoPE.

    Under the rendered SGLANG_* env of the v14 c64 / c128 recipe (QB_ROPE_CHIP_SPLIT,
    PAIR_FUSED, PAIR_FLAT, PAIR_MAX_ROWS 80, DRAFT_QB_ROPE, DRAFT_QB_ROPE_WIDE_ROWS,
    RESIDENT_HEAD; c128 also PAIR_DRAFT_ONLY, which only changes target layers), the
    draft's pair rows (5 / 10 and the wide 20 / 40 / 80 per rank, all asserted to be
    admitted by qb_rope_pair.draft_pair_tokens()) run the chip-pair op over one
    chip's two cores as qb_rope_pair.maybe_project builds it, on positions + table
    or on the shared RoPE rows (SHARED_ROPE_ROWS, on in both recipes).

    Compared, as raw int16 bits of the [2 * tokens, 64, 512] BF16 output: the op
    with each core's resident-head copy (its half's first wq_b head pairs, sliced
    by qb_rope_head.head_slice as the load-time copy is) against the same op
    without a head. The kernel reads the head only when both cores' padded rows
    fit one tile of at most RESIDENT_WEIGHT_MAX_TOKENS rows (5 / 10 / 20 here);
    at 40 / 80 it ignores it. Engagement: the other half's columns as the head
    change the output exactly where the head is read. Positive control: one
    flipped input bit changes the output.

    Served code gives the draft stages no head copy today (qb_rope_head prepares
    target layers only), so this pins the kernel contract at the draft's shapes."""
    import jax
    import jax.numpy as jnp
    import numpy as np
    import torch
    from jax.sharding import Mesh, NamedSharding

    from sglang_tpu.dsv4.rope import cos_sin_rows
    from sglang_tpu.kernels.chip_pair import pair_ids
    from sglang_tpu.models.deepseek_v41 import qb_rope_head
    from sglang_tpu.models.deepseek_v41 import qb_rope_pair as qp
    from sglang_tpu.models.deepseek_v41.kernels import qb_rope
    from sglang_tpu.pallas_export import get_pallas_tpu_device_kind

    if get_pallas_tpu_device_kind() != "TPU7x" or jax.default_backend() != "tpu":
        pytest.skip("requires a TPU7x JAX backend")
    if len(jax.devices()) < 2:
        pytest.skip("requires one chip's two cores")
    for key, value in _v14_recipe_env(recipe).items():
        monkeypatch.setenv(key, value)
    from sglang_tpu.envs import envs as tpu_envs

    assert tpu_envs.SGLANG_TPU_DSV41_QB_ROPE_RESIDENT_HEAD.get()
    assert qp.enabled() and qp.fused_enabled() and qp.flat_enabled()
    assert tokens in qp.draft_pair_tokens(), sorted(qp.draft_pair_tokens())
    own = qp.padded_rows(tokens)
    head_read = 2 * own <= qb_rope.RESIDENT_WEIGHT_MAX_TOKENS
    from_rows = rope == "rows"
    if from_rows:
        assert tpu_envs.SGLANG_TPU_DSV41_SHARED_ROPE_ROWS.get()

    W = 2
    mesh = Mesh(np.array(jax.devices()[:W]), (qp.AXIS,))
    rng = np.random.default_rng(1000 + tokens)
    x = jnp.asarray(rng.standard_normal((W * tokens, 1280)), jnp.bfloat16)
    w = jnp.asarray(rng.uniform(-400, 400, (1280, 32768)), jnp.float8_e4m3fn)
    s = jnp.asarray(rng.uniform(1e-4, 1e-2, (32768,)), jnp.float32)
    ang = rng.uniform(0, 6.28, (4097, 32))
    plain = np.concatenate([np.cos(ang), np.sin(ang)], 1).astype(np.float32)
    table = jnp.asarray(np.concatenate([plain, plain[-1:]]).reshape(-1, 128))
    pos = jnp.asarray(rng.integers(0, 4097, (W * tokens,)), jnp.int32)
    id_rows = [pair_ids(((0, 1),), r) for r in range(W)]
    ids = jnp.asarray(id_rows, jnp.int32).reshape(-1)
    meta = torch.empty(1280, 32768, device="meta")

    def head_copies(swap):
        parts = []
        for _, half in id_rows:
            attr, start, width = qb_rope_head.head_slice(
                meta, 1 - half if swap else half
            )
            assert attr == qb_rope_head.PAIR_HEAD_ATTR
            parts.append(w[:, start : start + width])
        return jnp.concatenate(parts, axis=0)

    bits = lambda a: np.asarray(jax.lax.bitcast_convert_type(a, jnp.int16))  # noqa: E731
    put = lambda a, spec: jax.device_put(a, NamedSharding(mesh, spec))  # noqa: E731
    streamed_fn, specs, _ = qp.make_projection(
        mesh, 1, False, fused=True, flat=True, from_rows=from_rows
    )
    head_fn, head_specs, _ = qp.make_projection(
        mesh, 1, True, fused=True, flat=True, from_rows=from_rows
    )
    streamed_fn, head_fn = jax.jit(streamed_fn), jax.jit(head_fn)

    def inputs(xin, spec):
        common = (
            put(xin, spec[0]),
            put(jnp.tile(w, (W, 1)), spec[1]),
            put(jnp.tile(s, W), spec[2]),
        )
        if from_rows:
            return (*common, put(cos_sin_rows(table, pos), spec[3]), put(ids, spec[4]))
        return (
            *common,
            put(pos, spec[3]),
            put(jnp.tile(table, (W, 1)), spec[4]),
            put(ids, spec[5]),
        )

    streamed = bits(streamed_fn(*inputs(x, specs)))
    args = inputs(x, head_specs)
    with_head = bits(head_fn(*args, put(head_copies(False), head_specs[-1])))
    wrong_head = bits(head_fn(*args, put(head_copies(True), head_specs[-1])))
    flipped = x.at[1, 7].set(
        jax.lax.bitcast_convert_type(
            jax.lax.bitcast_convert_type(x[1, 7], jnp.uint16) ^ jnp.uint16(1 << 6),
            jnp.bfloat16,
        )
    )
    control = bits(streamed_fn(*inputs(flipped, specs)))
    assert streamed.shape == (W * tokens, 64, 512)
    assert (with_head == streamed).all(), "resident head changed the draft's Q"
    assert (wrong_head == streamed).all() == (not head_read), (tokens, own, head_read)
    assert not (control == streamed).all(), "a flipped input bit changed nothing"


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
