# SPDX-License-Identifier: Apache-2.0
"""Device contract behind SGLANG_TPU_DSV41_INDEXER_SC_OUTSIDE_COND.

With the switch, the indexer select runs its scored path (dense scorer and
SparseCore top-k) outside the short-batch lax.cond, on zero visible keys for
short or ungrouped batches. The selected and published ids must be bitwise
today's, for every rank kind, through the real kernels; and the compiled program
must keep a SparseCore top-k outside its conditionals.
"""

import os
import re
import sys

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(
    est_time=180,
    suite="stage-a-test-tpu-unit",
    disabled="not yet run on a TPU; enable once it passes on anvil",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy", "compile"],
)

os.environ.setdefault("JAX_PLATFORMS", "tpu")

import jax
import jax.numpy as jnp
import numpy as np
import pytest

PAGE, TOPK, BLOCK = 128, 512, 8


def _pool(pages, rng):
    from sglang_tpu.kernels.deepseek_v41.index_selection.fp8.cache import (
        PAGE_ROWS,
        PackedFP8Layout,
        quantize_index_rows,
    )

    layout = PackedFP8Layout(pages, page_size=PAGE)
    keys = jnp.asarray(rng.normal(size=(pages * PAGE, 128)), jnp.bfloat16)
    values, scales, _ = quantize_index_rows(keys)
    bits = np.asarray(jax.lax.bitcast_convert_type(values, jnp.uint8))
    bits = bits.astype(np.uint32).reshape(-1, 32, 4)
    words = bits[..., 0] | bits[..., 1] << 8 | bits[..., 2] << 16 | bits[..., 3] << 24
    fields = np.concatenate(
        (words.view(np.int32), np.asarray(scales).view(np.int32)[:, None]), axis=1
    )
    records = np.arange(len(keys))
    at = (records // PAGE * layout.page_stride * 128)[:, None]
    at = at + np.arange(PAGE_ROWS)[None, :] * PAGE + (records % PAGE)[:, None]
    flat = np.zeros(layout.pages * layout.page_stride * 128, np.int32)
    flat[at] = fields
    return jnp.asarray(flat.reshape(-1, 128)), layout


def _inputs(case, publish, *, tokens=96, groups=16, width=65536):
    """Verify-shaped rows (6 per request), a heavy-rank length mix."""
    rng = np.random.default_rng(11)
    pool, layout = _pool(1024, rng)
    table = rng.integers(0, layout.pages, (groups, width // PAGE)).astype(np.int32)
    per = tokens // groups
    requests = np.repeat(np.arange(groups), per).astype(np.int32)
    base = np.resize([60_000, 30_000, 9_000, 2_000, 700], groups)
    lengths = np.concatenate([b - per + 1 + np.arange(per) for b in base])
    requests[-per:], lengths[-per:] = -1, 0  # a padding request
    if case == "short":
        lengths = np.minimum(lengths, rng.integers(0, TOPK + 1, tokens))
    elif case == "idle":
        requests[:], lengths[:] = -1, 0
    elif case == "ungrouped":
        requests[:per], requests[per : 2 * per] = 1, 0
    count = 2048 if publish else 1
    arrays = (
        jnp.asarray(rng.normal(size=(tokens, 32, 128)), jnp.bfloat16),
        jnp.asarray(rng.uniform(0.01, 0.1, (tokens, 32)), jnp.float32),
        pool,
        jnp.asarray(table),
        jnp.asarray(requests),
        jnp.asarray(np.clip(lengths, 0, width).astype(np.int32)),
        jnp.full((tokens, count), -1, jnp.int32),
    )
    static = (
        layout.pages,
        layout.page_stride,
        layout.page_offset,
        PAGE,
        TOPK,
        BLOCK,
        publish,
        False,
    )
    return arrays, static


def _compiled(on, static, arrays):
    from sglang_tpu.envs import envs as tpu_envs
    from sglang_tpu.models.deepseek_v41.ops import indexer

    with tpu_envs.SGLANG_TPU_DSV41_INDEXER_SC_OUTSIDE_COND.override(on):
        # A fresh function per setting: the switch is read at trace time.
        return jax.jit(lambda *a: indexer._select(*a, *static)).lower(*arrays).compile()


@pytest.mark.parametrize("publish", [False, True], ids=["plain", "publish"])
@pytest.mark.parametrize("case", ["long", "short", "idle", "ungrouped"])
def test_selection_bitwise_identical(case, publish):
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore selection requires TPU")
    arrays, static = _inputs(case, publish)
    want = _compiled(False, static, arrays)(*arrays)
    got = _compiled(True, static, arrays)(*arrays)
    for name, w, g in zip(("selected", "published"), want, got):
        np.testing.assert_array_equal(np.asarray(g), np.asarray(w), err_msg=name)


_COMPUTATION = re.compile(
    r"^(?:ENTRY\s+)?%?([\w.\-]+)\s[^\n]*\{\n(.*?)^\}", re.M | re.S
)
_CALLED = re.compile(
    r"(?:calls|to_apply|branch_computations|true_computation|false_computation|"
    r"called_computations|body|condition)=\{?([^}\n]*)"
)
_TOP_K_START = re.compile(r"-start\b.*(?:topk|top_k)", re.I)


def _top_k_starts(hlo: str) -> tuple[int, int]:
    """(inside, outside) any conditional's branches: async starts of a top-k."""
    bodies = {m.group(1): m.group(2) for m in _COMPUTATION.finditer(hlo)}

    def callees(body: str) -> set[str]:
        names = set()
        for group in _CALLED.findall(body):
            names.update(n.strip().lstrip("%") for n in group.split(",") if n.strip())
        return names & bodies.keys()

    branched, stack = set(), []
    for body in bodies.values():
        for line in body.splitlines():
            if " conditional(" in line:
                stack.extend(callees(line))
    while stack:
        name = stack.pop()
        if name not in branched:
            branched.add(name)
            stack.extend(callees(bodies[name]))
    inside = outside = 0
    for name, body in bodies.items():
        starts = sum(1 for line in body.splitlines() if _TOP_K_START.search(line))
        if name in branched:
            inside += starts
        else:
            outside += starts
    return inside, outside


def test_sparsecore_top_k_leaves_the_conditional():
    if jax.default_backend() != "tpu":
        pytest.skip("SparseCore selection requires TPU")
    arrays, static = _inputs("long", True)
    off = _top_k_starts(_compiled(False, static, arrays).as_text())
    on = _top_k_starts(_compiled(True, static, arrays).as_text())
    assert off[0] > 0 and off[1] == 0, off  # today: every top-k inside a cond
    assert on[1] > 0, on  # the lifted top-k runs outside any conditional


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
