# SPDX-License-Identifier: Apache-2.0
"""SGLANG_TPU_DSV41_SWA_PAGE_COPY_VMEM on TPU at the served page shapes (bf16
[P, 64, 512] view and donated [P // 4, 256, 512] root, 288 move slots): eight
chained copies in one program are bitwise the reference, for 0 / 12 / 40 / 100 /
288 live moves. A DMA semaphore left nonzero at kernel exit halts the core on
hardware, so running these programs is the semaphore-balance regression check
the interpreted CPU test cannot give."""

import os
import sys

os.environ.setdefault("JAX_PLATFORMS", "tpu")

import jax  # noqa: E402
import jax.numpy as jnp  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402

from sglang.test.ci.ci_register import register_tpu_ci  # noqa: E402

register_tpu_ci(
    est_time=180,
    suite="stage-a-test-tpu-unit",
    chips=1,
    labels=["singlehost", "deepseek-v4.1-flash", "accuracy"],
)

PAGES, SLOTS, CHAIN = 2400, 288, 8


def _moves(rng, valid):
    perm = rng.permutation(PAGES)
    src = np.full(SLOTS, -1, np.int32)
    dst = np.full(SLOTS, -1, np.int32)
    at = rng.choice(SLOTS, valid, replace=False)
    src[at] = perm[:valid]
    dst[at] = perm[valid : 2 * valid]
    return jnp.asarray(src), jnp.asarray(dst)


def _bits(array):
    return np.asarray(array.view(jnp.uint16))


@pytest.mark.parametrize(
    "shape,valid",
    [
        ((PAGES, 64, 512), 0),
        ((PAGES, 64, 512), 12),
        ((PAGES, 64, 512), 40),
        ((PAGES, 64, 512), 100),
        ((PAGES, 64, 512), SLOTS),
        ((PAGES // 4, 256, 512), 0),
        ((PAGES // 4, 256, 512), 40),
        ((PAGES // 4, 256, 512), SLOTS),
    ],
)
def test_served_shape_chain_is_bitwise(shape, valid):
    if jax.default_backend() != "tpu":
        pytest.skip("requires TPU JAX backend")
    from sglang_tpu.models.deepseek_v41.kernels import swa_page_copy as kernel

    rng = np.random.default_rng(valid + shape[1] + 7)
    pages = jnp.asarray(rng.standard_normal(shape), jnp.bfloat16)
    moves = [_moves(rng, min(valid, PAGES // 2)) for _ in range(CHAIN)]

    def chain(fn, p):
        for src, dst in moves:
            p = fn(p, src, dst)
        return p

    want = jax.jit(lambda p: chain(kernel.reference_copy_swa_pages, p))(pages)
    got = jax.jit(lambda p: chain(kernel.copy_swa_pages_vmem, p))(pages)
    got = jax.block_until_ready(got)
    assert got.shape == shape
    np.testing.assert_array_equal(_bits(got), _bits(want))
    assert valid == 0 or (_bits(want) != _bits(pages)).any()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-p", "no:cacheprovider"]))
