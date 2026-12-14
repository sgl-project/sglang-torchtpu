"""SGLANG_TPU_DSV41_DRAFT_KV_SWA_PLAN on a TPU: the SWA KV the DSpark draft stages
publish into their pages is bitwise the same with the plan on and off.

The draft-KV write runs through its public entry (dspark.write_target_hidden_kv)
under the rendered SGLANG_* env of the v14 c64 / c128 recipe (SWA_SC_PACK,
SWA_SC_PACK_ROLLED, SWA_SC_PACK_EXTEND, SWA_SC_PACK_BUCKETS, DRAFT_KV_SWA_PLAN as
served). The csa2 torch ops it calls (publish_swa, swa_plan, publish_swa_planned)
run their JAX bodies (csa2._DEFINITIONS) under jax.jit on the TPU, so plan off
takes the native or fused sort + pack publish per stage, and plan on builds one
plan and publishes every stage through the planned SparseCore pack. Needs a JAX
TPU backend with a SparseCore; skipped elsewhere. The CPU side (which path each
size takes, and the same comparison with the writers emulated in NumPy) is in
test/registered/unit/hardware_backend/tpu/test_dsv41_draft_kv_swa_plan.py."""

import sys
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import jax
import jax.numpy as jnp
import numpy as np
import pytest
import torch

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=240,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

PAGE = 64
WIDTH = 6  # verify rows per request (DSpark block 5 + 1): the draft-KV publish rows
STAGES = (10, 11, 12)  # draft stage layer ids, one SWA pages buffer each
DRAFT_SC_ROWS = 128  # paged_swa.SC_PACK_MAX_ROWS: the draft's plan row limit

tpu_only = pytest.mark.skipif(jax.default_backend() != "tpu", reason="requires a TPU")


def _v14_recipe_env(name):
    """The SGLANG_* runtime env of the v14 c64 / c128 recipe, rendered from its
    config module (libtpu / XLA keys are left out: JAX is already initialized)."""
    import importlib

    root = str(Path(__file__).resolve().parents[4])
    if root not in sys.path:
        sys.path.insert(0, root)
    module = importlib.import_module(
        "benchmark.tpu.recipe.configs.deepseek_v41_flash_agx."
        f"deepseek_v41_flash_v14_{name}"
    )
    env = module.CONFIG["runtime_env"]
    return {k: str(v) for k, v in env.items() if k.startswith("SGLANG_")}


def _records(rows, seed):
    """A draft commit layout: rows // WIDTH requests, each owning two SWA pages past
    the null page, writes its first commit_len (0..WIDTH) rows at consecutive
    records from a random (odd or even) start; uncommitted rows are -1. One null
    page record and one out-of-range record are dropped by the publish."""
    rng = np.random.default_rng(seed)
    requests = rows // WIDTH
    pages = 2 * requests + 2
    records = np.full(rows, -1, np.int64)
    for r in range(requests):
        start = (1 + 2 * r) * PAGE + int(rng.integers(0, 2 * PAGE - WIDTH))
        commit = int(rng.integers(0, WIDTH + 1)) if r else WIDTH
        records[r * WIDTH : r * WIDTH + commit] = start + np.arange(commit)
    free = np.flatnonzero(records < 0)
    if free.size < 2:  # too few free rows: free the last two
        records[-2:] = -1
        free = np.flatnonzero(records < 0)
    records[free[0]] = 3  # null page
    records[free[-1]] = pages * PAGE + 5  # out of range
    return records, pages


def _bf16_bits(shape, seed):
    bits = np.random.default_rng(seed).integers(-(1 << 15), 1 << 15, shape, np.int16)
    return bits


def _to_jax(t):
    if t.dtype == torch.bfloat16:
        bits = jnp.asarray(t.contiguous().view(torch.int16).numpy())
        return jax.lax.bitcast_convert_type(bits, jnp.bfloat16)
    return jnp.asarray(t.contiguous().numpy())


def _to_torch(a):
    if a.dtype == jnp.bfloat16:
        bits = np.array(jax.lax.bitcast_convert_type(a, jnp.int16))
        return torch.from_numpy(bits).view(torch.bfloat16)
    return torch.from_numpy(np.array(a))


def _publish(rows, kv_bits, page_bits, records, *, plan, calls):
    """Every stage's SWA pages (int16 bits) after one dspark.write_target_hidden_kv
    with DRAFT_KV_SWA_PLAN = ``plan``; ``calls`` collects the csa2 ops called."""
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41 import dspark
    from sglang_tpu.models.deepseek_v41.ops import csa2

    jitted = {name: jax.jit(defn[0]) for name, defn in csa2._DEFINITIONS.items()}

    def op(name):
        def run(*args):
            calls.append(name)
            return jax.tree.map(_to_torch, jitted[name](*map(_to_jax, args)))

        return run

    stages = []
    for i, layer in enumerate(STAGES):
        kv = torch.from_numpy(kv_bits[i].copy()).view(torch.bfloat16)
        attn = SimpleNamespace(
            layer_id=layer,
            wkv=lambda x, kv=kv: (kv, None),
            kv_norm=lambda kv: kv,
            freqs_cis=None,
        )
        stages.append(SimpleNamespace(self_attn=attn))
    model = SimpleNamespace(stages=stages, project_target_hidden=lambda h: h)
    store = {
        layer: torch.from_numpy(page_bits[i].copy()).view(torch.bfloat16)
        for i, layer in enumerate(STAGES)
    }
    pool = SimpleNamespace(get_swa_pages=lambda layer: store[layer])
    # Trace-time flags (the SC pack row limit, rolled body, buckets) are read when
    # write_swa_pages traces: drop traces made under another env.
    jax.clear_caches()
    dspark._DRAFT_KV_PLAN_LOGGED.clear()
    with (
        tpu_envs.SGLANG_TPU_DSV41_DRAFT_KV_SWA_PLAN.override(plan),
        mock.patch.object(csa2, "_op", side_effect=op),
        mock.patch.object(dspark, "apply_rope", side_effect=lambda kv, p, f: kv),
    ):
        dspark.write_target_hidden_kv(
            model,
            main_hidden=torch.zeros(rows, 16),
            swa_loc=torch.from_numpy(records),
            positions=torch.zeros(rows, dtype=torch.int64),
            pool=pool,
        )
    return [store[layer].view(torch.int16).numpy().copy() for layer in STAGES]


def _normal_bits(shape, seed):
    """Random normal finite BF16 values as int16 bits (exponent 1..254): values
    every transport keeps bit for bit, so an independent scatter oracle applies."""
    rng = np.random.default_rng(seed)
    sign = rng.integers(0, 2, shape, np.int32) << 15
    exponent = rng.integers(1, 255, shape, np.int32) << 7
    mantissa = rng.integers(0, 1 << 7, shape, np.int32)
    return (sign | exponent | mantissa).astype(np.uint16).view(np.int16)


def _scatter(page_bits, kv_bits, records, valid):
    """The independent oracle: each valid record's word row holds its KV row;
    every other word (untouched rows, packed-word neighbours, invalid records)
    keeps its initial bits."""
    out = page_bits.reshape(-1, page_bits.shape[-1]).copy()
    out[records[valid]] = kv_bits[valid]
    return out.reshape(page_bits.shape)


def _setup(recipe, rows, monkeypatch):
    from jax.experimental.pallas import tpu as pltpu

    from sglang_tpu.models.deepseek_v41.kernels import paged_swa

    if pltpu.get_tpu_info().sparse_core is None:
        pytest.skip("requires a TPU with a SparseCore")
    for key, value in _v14_recipe_env(recipe).items():
        monkeypatch.setenv(key, value)
    assert paged_swa.SC_PACK_MAX_ROWS == DRAFT_SC_ROWS
    return paged_swa


def _publish_both(paged_swa, rows, kv_bits, page_bits, records):
    off_calls, on_calls = [], []
    off = _publish(rows, kv_bits, page_bits, records, plan=False, calls=off_calls)
    paged_swa._SC_PACK_LOGGED.clear()
    on = _publish(rows, kv_bits, page_bits, records, plan=True, calls=on_calls)
    assert off_calls == ["publish_swa"] * len(STAGES), off_calls
    if rows <= DRAFT_SC_ROWS:
        assert on_calls == ["swa_plan"] + ["publish_swa_planned"] * len(STAGES)
        assert (rows, True) in set(paged_swa._SC_PACK_LOGGED)
    else:
        assert on_calls == ["publish_swa"] * len(STAGES), on_calls
    return off, on


@tpu_only
@pytest.mark.parametrize("rows", [6, 12, 24, 48, 96, 192])
@pytest.mark.parametrize("recipe", ["c64", "c128"])
def test_draft_kv_swa_plan_publishes_the_same_pages(recipe, rows, monkeypatch):
    """Compared: all three draft stages' SWA pages [P, 64, 512] BF16, as raw int16
    bits, after one draft-KV write of ``rows`` rows (bs x 6 verify rows at the
    per-rank decode buckets bs 1..32 of the c64 / c128 recipes), with
    DRAFT_KV_SWA_PLAN off and on, against an independent scatter oracle. KV and
    initial pages are random normal finite BF16 values (special values are
    checked separately), so each published word must equal the oracle exactly:
    written records hold their rows; untouched words, packed-word neighbours and
    dropped records (a null-page and an out-of-range record) keep their bits.

    The plan engages at <= 128 rows (6..96; 96 is a fused sort + pack bucket that
    SWA_SC_PACK_BUCKETS releases to the SC pack) and declines at 192, where both
    arms run the native publish. Engagement: the csa2 ops called and the SC pack
    trace log. Mutation witness: one flipped KV bit at a committed row of stage 1
    must move exactly that word of stage 1 and nothing in stages 0 and 2."""
    paged_swa = _setup(recipe, rows, monkeypatch)
    records, pages = _records(rows, seed=rows)
    valid = (records >= PAGE) & (records < pages * PAGE)
    assert valid.sum() > 0 and (~valid).sum() > 0
    kv_bits = _normal_bits((len(STAGES), rows, 512), seed=7 + rows)
    page_bits = _normal_bits((len(STAGES), pages, PAGE, 512), seed=11 + rows)
    off, on = _publish_both(paged_swa, rows, kv_bits, page_bits, records)

    problems = []  # every stage is compared before anything fails
    for i in range(len(STAGES)):
        want = _scatter(page_bits[i], kv_bits[i], records, valid)
        for name, got in (("off", off[i]), ("on", on[i])):
            bad = np.argwhere(got.reshape(-1, 512) != want.reshape(-1, 512))
            if bad.size:
                problems.append(
                    f"stage {i} {name}: {len(bad)} words differ, first {bad[:3].tolist()}"
                )
    assert not problems, problems

    # Mutation witness.
    row = int(np.flatnonzero(valid)[0])
    flipped = kv_bits.copy()
    flipped[1, row, 9] ^= 1 << 4
    again = _publish(rows, flipped, page_bits, records, plan=True, calls=[])
    for i in range(len(STAGES)):
        want = _scatter(page_bits[i], flipped[i], records, valid)
        np.testing.assert_array_equal(again[i], want, err_msg=f"witness stage {i}")
    moved = np.argwhere(again[1].reshape(-1, 512) != on[1].reshape(-1, 512))
    assert moved.tolist() == [[int(records[row]), 9]], moved.tolist()


@tpu_only
@pytest.mark.parametrize("rows", [6, 96, 192])
@pytest.mark.parametrize("recipe", ["c64", "c128"])
def test_draft_kv_swa_plan_special_values_transport_alike(recipe, rows, monkeypatch):
    """Special BF16 values (NaN payloads, subnormals, -0, +-inf) at committed rows:
    DRAFT_KV_SWA_PLAN on and off publish all three stages' pages bit for bit
    alike, and every word that is not a special-value write equals the scatter
    oracle (special values may be canonicalized by the transport, identically
    in both arms)."""
    paged_swa = _setup(recipe, rows, monkeypatch)
    records, pages = _records(rows, seed=rows + 1)
    valid = (records >= PAGE) & (records < pages * PAGE)
    kv_bits = _normal_bits((len(STAGES), rows, 512), seed=17 + rows)
    special = (0x7FC1, -0x5D, 0x0001, -0x7FFF, -0x8000, 0x7F80, -0x80)
    committed = np.flatnonzero(valid)
    for k, row in enumerate(committed[:4]):
        kv_bits[:, row, k : k + len(special)] = special
    page_bits = _normal_bits((len(STAGES), pages, PAGE, 512), seed=19 + rows)
    off, on = _publish_both(paged_swa, rows, kv_bits, page_bits, records)

    mask = np.zeros((pages * PAGE, 512), bool)  # words holding a special-value write
    for k, row in enumerate(committed[:4]):
        mask[records[row], k : k + len(special)] = True
    problems = []
    for i in range(len(STAGES)):
        if not np.array_equal(on[i], off[i]):
            problems.append(f"stage {i}: on != off")
        want = _scatter(page_bits[i], kv_bits[i], records, valid).reshape(-1, 512)
        got = off[i].reshape(-1, 512)
        if not np.array_equal(got[~mask], want[~mask]):
            problems.append(f"stage {i}: non-special words differ from the oracle")
    assert not problems, problems


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
