# SPDX-License-Identifier: Apache-2.0
"""Wave-64 Decode Edge unit, Interpret(race/NaN), and TPU7x AOT tests for XOR distributed TopK."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parents[5]
_DTK_PATH = _REPO_ROOT / "sglang_tpu/kernels/distributed_topk.py"


def test_distributed_topk_ast_and_zero_raw_environ() -> None:
    """Verify distributed_topk.py has clean AST and zero raw os.environ accesses."""
    src = _DTK_PATH.read_text()
    tree = ast.parse(src)
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name):
            assert not (node.value.id == "os" and node.attr == "environ"), (
                f"Raw os.environ access in {_DTK_PATH}"
            )
    assert "distributed_topk_xor_tp" in src


def test_distributed_topk_xor_interpret_and_aot() -> None:
    """Verify XOR 1-hop + double-buffered distributed TopK parity, tie-break, padding, and TPU7x AOT."""
    jax = pytest.importorskip("jax")
    jnp = pytest.importorskip("jax.numpy")
    from jax.experimental import topologies
    from jax.experimental.pallas import tpu as pltpu
    from jax.sharding import Mesh, PartitionSpec as P

    from sglang_tpu.kernels import distributed_topk as dtk

    cpu_devs = jax.devices("cpu")
    ip = pltpu.InterpretParams(
        dma_execution_mode="on_wait",
        detect_races=True,
        uninitialized_memory="nan",
    )

    def _ref_topk(
        local_logits,
        *,
        world_size: int,
        org_vocab_size: int,
        global_vocab_size: int,
        org_vocab_padded_count: int,
        k: int,
    ):
        me = jax.lax.axis_index("model").astype(jnp.int32)
        local_width = local_logits.shape[-1]
        added_width = local_width - org_vocab_padded_count
        pos = jax.lax.broadcasted_iota(jnp.int32, local_logits.shape, 1)
        org_count = jnp.clip(org_vocab_size - me * org_vocab_padded_count, 0, org_vocab_padded_count)
        added_start = org_vocab_size + me * added_width
        added_count = jnp.clip(global_vocab_size - added_start, 0, added_width)
        added_pos = pos - org_vocab_padded_count
        valid = (pos < org_count) | ((added_pos >= 0) & (added_pos < added_count))
        masked = jnp.where(valid, local_logits.astype(jnp.float32), -jnp.inf)
        gids = jnp.where(
            pos < org_vocab_padded_count,
            me * org_vocab_padded_count + pos,
            org_vocab_size + me * added_width + added_pos,
        ).astype(jnp.int32)
        all_v = jax.lax.all_gather(masked, axis_name="model", axis=1, tiled=True)
        all_i = jax.lax.all_gather(gids, axis_name="model", axis=1, tiled=True)
        if k == 1:
            rmax = jnp.max(all_v, axis=1, keepdims=True)
            min_id = jnp.min(jnp.where(all_v == rmax, all_i, jnp.int32(0x7FFFFFFF)), axis=1, keepdims=True)
            return rmax, min_id
        vals, sel = jax.lax.top_k(all_v, k)
        return vals, jnp.take_along_axis(all_i, sel, axis=1)

    for tp_n in (8, 16):
        if len(cpu_devs) < tp_n:
            continue
        mesh = Mesh(np.array(cpu_devs[:tp_n]), ("model",))
        rng = np.random.default_rng(400 + tp_n)
        local_w = 192
        org_pad = local_w - 8
        org_vocab = org_pad * tp_n - 4
        global_vocab = org_vocab + 5
        # Cover single tile (1), unaligned 2-tile dbl (33), and 4-tile double-buffered slot wrap-around (100).
        cases = (
            ((jnp.bfloat16, (1, 100)), (jnp.float32, (33,)))
            if tp_n == 8
            else ((jnp.bfloat16, (100,)),)
        )
        for dtype, b_cases in cases:
            for b in b_cases:
                logits_np = rng.uniform(-5.0, 5.0, size=(b, tp_n * local_w)).astype(np.float32)
                # Ensure distinct top-k values per row for exact ID comparison and plant an exact tie row for k=1
                for r in range(b):
                    perm = rng.permutation(tp_n * local_w)
                    logits_np[r, perm[:80]] = 100.0 + np.arange(80, 0, -1, dtype=np.float32)
                if b >= 2:
                    logits_np[b - 1, :] = -1.0
                    logits_np[b - 1, 7] = 250.0
                    logits_np[b - 1, local_w + 17] = 250.0
                # Poison invalid org/added padding slots on the last rank so masking is strictly exercised.
                logits_np[:, (tp_n - 1) * local_w + org_pad - 2 : (tp_n - 1) * local_w + org_pad] = 999.0
                logits_np[:, -2:] = 999.0
                x = jnp.asarray(logits_np, dtype)
                for k in (1, 64):
                    with pltpu.force_tpu_interpret_mode(ip):
                        got_v, got_i = jax.jit(
                            jax.shard_map(
                                lambda lx: dtk.distributed_top_k(
                                    lx,
                                    world_size=tp_n,
                                    org_vocab_size=org_vocab,
                                    global_vocab_size=global_vocab,
                                    org_vocab_padded_count=org_pad,
                                    k=k,
                                ),
                                mesh=mesh,
                                in_specs=P(None, "model"),
                                out_specs=(P(), P()),
                                check_vma=False,
                            )
                        )(x)
                        ref_v, ref_i = jax.jit(
                            jax.shard_map(
                                lambda lx: _ref_topk(
                                    lx,
                                    world_size=tp_n,
                                    org_vocab_size=org_vocab,
                                    global_vocab_size=global_vocab,
                                    org_vocab_padded_count=org_pad,
                                    k=k,
                                ),
                                mesh=mesh,
                                in_specs=P(None, "model"),
                                out_specs=(P(), P()),
                                check_vma=False,
                            )
                        )(x)
                    got_v_np = np.asarray(got_v, np.float32)
                    ref_v_np = np.asarray(ref_v, np.float32)
                    got_i_np = np.asarray(got_i, np.int32)
                    ref_i_np = np.asarray(ref_i, np.int32)
                    assert np.array_equal(got_v_np, ref_v_np)
                    if k == 1 or b < 2:
                        assert np.array_equal(got_i_np, ref_i_np)
                    else:
                        # Rows 0..b-2 have strictly distinct top-k values; row b-1 plants a
                        # uniform -1.0 tie for k=1 testing, where k=64 permits any valid unique IDs.
                        assert np.array_equal(got_i_np[:-1], ref_i_np[:-1])
                        tie_row_ids = got_i_np[-1]
                        assert set(tie_row_ids[:2].tolist()) == {7, org_pad + 17}
                        assert len(set(tie_row_ids.tolist())) == k
                        assert np.all((tie_row_ids >= 0) & (tie_row_ids < global_vocab))

    # TPU7x AOT across production TP=8 and TP=16 Muse Spark 202,048-vocab shapes
    try:
        for topo_name, tp_ws, w_part in (
            ("tpu7x=2x2x1", 8, 25256),
            ("tpu7x=2x2x2", 16, 12628),
        ):
            topo = topologies.get_topology_desc(platform="tpu", topology_name=topo_name)
            mesh = Mesh(np.array(topo.devices[:tp_ws]), ("model",))
            for b in (64, 128, 256):
                low = (
                    jax.jit(
                        jax.shard_map(
                            lambda lx: dtk.distributed_top_k(
                                lx,
                                world_size=tp_ws,
                                org_vocab_size=202048,
                                global_vocab_size=202048,
                                org_vocab_padded_count=w_part,
                                k=64,
                            ),
                            mesh=mesh,
                            in_specs=P(None, "model"),
                            out_specs=(P(), P()),
                            check_vma=False,
                        )
                    )
                    .trace(jax.ShapeDtypeStruct((b, tp_ws * w_part), jnp.bfloat16))
                    .lower()
                )
                assert f"distributed_topk_xor_tp{tp_ws}" in low.as_text("stablehlo")
                comp = low.compile()
                imem = int(getattr(comp.memory_analysis(), "generated_code_size_in_bytes", -1))
                # Single-copy bitonic kernel keeps TP=8/TP=16 IMEM ~3.3-3.5 MB (vs ~5.4 MB if pair-unrolled).
                assert 0 < imem <= 3_800_000, f"{topo_name} B={b} imem={imem}"
    finally:
        jax.clear_caches()
