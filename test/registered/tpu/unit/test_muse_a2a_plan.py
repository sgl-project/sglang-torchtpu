# Copyright 2026 Google LLC
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""The EP prefill all-to-all plan (muse_megakernel_v2/common/a2a.py plan).

Each receiver splits its local experts into chunks of about equal rows. The split is
derived on every rank from the all-gathered counts, so senders and receivers must agree
on it: a chunk's dispatch arrivals at a rank must be what every sender's dispatch table
sends that rank in the same chunk, and the chunks together must cover every segment
exactly once. The arrays run on CPU.
"""

import sys

from sglang.test.ci.ci_register import register_tpu_ci

register_tpu_ci(est_time=60, suite="stage-a-test-tpu-unit", chips=1)

if __name__ == "__main__":
    import pytest

    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))

import numpy as np  # noqa: E402
import pytest  # noqa: E402

jax = pytest.importorskip("jax")
jnp = jax.numpy

from sglang_tpu.muse_megakernel_v2.common import a2a  # noqa: E402

TP, EL = 8, 32


@pytest.fixture(autouse=True)
def _cpu_backend():
    """Keep every array in this file off the accelerator."""
    with jax.default_device(jax.devices("cpu")[0]):
        yield


def _counts(rows: int, alpha: float, seed: int) -> np.ndarray:
    """[TP, TP * EL] pairs per (source, global expert); small alpha: a few hot experts."""
    rng = np.random.default_rng(seed)
    p = rng.dirichlet(np.full(TP * EL, alpha))
    return np.stack([rng.multinomial(rows * 8 // TP, p) for _ in range(TP)]).astype(
        np.int32
    )


CASES = [
    pytest.param(8192, 0.2, 4, id="t8192_skewed_4chunks"),
    pytest.param(8192, 5.0, 4, id="t8192_flat_4chunks"),
    pytest.param(1024, 1.0, 4, id="t1024_4chunks"),
    pytest.param(128, 1.0, 1, id="t128_1chunk"),
]


@pytest.mark.parametrize("rows,alpha,n_chunks", CASES)
def test_plan_chunks_agree_across_ranks(rows, alpha, n_chunks):
    cnt = jnp.asarray(_counts(rows, alpha, seed=rows + n_chunks))
    plans = [a2a.plan(cnt, me, TP, EL, n_chunks) for me in range(TP)]
    pc = np.asarray(a2a._pad(cnt)).reshape(TP, TP, EL)  # [s, d, e]
    for me, pln in enumerate(plans):
        disp, comb = np.asarray(pln.dispatch), np.asarray(pln.combine)
        chunk_of = np.asarray(pln.chunk_of)
        rows_ = np.asarray(pln.chunk_rows)
        gs = np.asarray(pln.group_sizes)
        # chunks are runs of consecutive experts covering the receive buffer
        assert (np.diff(chunk_of) >= 0).all()
        assert rows_[0] == 0 and rows_[-1] == gs.sum()
        # every (receiver, expert) / (source, expert) segment sent in exactly one chunk
        np.testing.assert_array_equal(
            disp[..., 2].sum(0).reshape(TP, EL), pc[me] // a2a.SEG
        )
        np.testing.assert_array_equal(
            comb[..., 2].sum(0).reshape(TP, EL), pc[:, me, :] // a2a.SEG
        )
        for j in range(n_chunks):
            assert rows_[j + 1] - rows_[j] == gs[chunk_of == j].sum()
            # what I send back in chunk j is what arrived in chunk j
            assert comb[j, :, 2].sum() == np.asarray(pln.dispatch_counts)[j, 0]
            sizes = np.asarray(a2a.chunk_group_sizes(pln, j))
            assert sizes[0] == rows_[j] and sizes[1:].sum() == rows_[j + 1] - rows_[j]
    for j in range(n_chunks):
        for d in range(TP):
            sent = sum(
                int(p.dispatch[j, :, 2][np.asarray(p.dispatch[j, :, 3]) == d].sum())
                for p in plans
            )
            assert sent == int(plans[d].dispatch_counts[j, 0]), (j, d)
            back = sum(
                int(p.combine[j, :, 2][np.asarray(p.combine[j, :, 3]) == d].sum())
                for p in plans
            )
            assert back == int(plans[d].combine_counts[j, 0]), (j, d)
